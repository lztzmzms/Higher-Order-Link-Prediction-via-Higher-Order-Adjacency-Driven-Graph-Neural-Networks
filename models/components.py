"""Historical features and joint prediction layers shared by both structural models."""

from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import hashlib
from importlib import import_module
from itertools import combinations, groupby
import json
import math
from pathlib import Path
import random
import tempfile
import time
from typing import Any, Mapping, Sequence

import networkx as nx
import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as F

from data.prepare import ROOT, config as dataset_config, events as read_events
from pipelines.inputs import unpack


DATASETS = (
    'email-Enron',
    'email-Eu',
    'contact-high-school',
    'contact-primary-school',
    'tags-ask-ubuntu',
    'tags-math-sx',
)
SEEDS = (41, 42, 43)


SIGNALS = (
    'temporal/edge_ratio_logprod',
    'calendar/clock_overlap_min',
    'temporal/edge_temporal_overlap_w0.01_logsum',
    'temporal/edge_temporal_overlap_w0.005_mean',
)


TAUS = (0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.4)


@dataclass
class ComponentBatch:
    q: np.ndarray
    values: np.ndarray
    names: Sequence[str]
    mask_indices: Sequence[int] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.q = np.asarray(self.q, dtype=np.int64)
        self.values = np.asarray(self.values)
        self.names = tuple(map(str, self.names))
        self.mask_indices = tuple(map(int, self.mask_indices))
        if self.q.ndim != 2 or self.q.shape[1] != 3:
            raise ValueError('Components require explicit sorted three-node candidate IDs')
        if len({tuple(row) for row in self.q}) != len(self.q):
            raise ValueError('Duplicate component candidate IDs')
        if np.any(np.sort(self.q, axis=1) != self.q):
            raise ValueError('Candidate IDs must be sorted triples')
        if self.values.shape != (len(self.q), len(self.names)) or not np.isfinite(self.values).all():
            raise ValueError('Invalid component matrix, names, or nonfinite component output')
        if len(set(self.names)) != len(self.names):
            raise ValueError('Component names must be unique')
        if any(i < 0 or i >= len(self.names) for i in self.mask_indices):
            raise ValueError('Invalid component mask index')
        if self.mask_indices and not np.isin(self.values[:, self.mask_indices], [0, 1]).all():
            raise ValueError('Activity masks must be binary and are not prediction strengths')


@dataclass
class CandidateContext:

    dataset: str
    prefix_events: Sequence
    candidates: np.ndarray
    prediction_cut: int
    completed_windows: Sequence[Mapping[str, Any]] = ()
    recipe: Mapping[str, Any] = field(default_factory=dict)
    role: str = 'target'

    def __post_init__(self):
        if len(self.prefix_events) != self.prediction_cut:
            raise ValueError('CandidateContext must contain exactly the permitted prefix')
        for window in self.completed_windows:
            if int(window['label_end']) > self.prediction_cut:
                raise ValueError('Historical labels exceed prediction time')


class ComponentGenerator(ABC):
    def generate_for_context(self, context: CandidateContext):
        return self.generate(context=context)

    @abstractmethod
    def generate(self, output_dir: Path | None = None, context: CandidateContext | None = None):
        raise NotImplementedError


class ComponentPreprocessor:

    def __init__(self, names):
        self.names = [str(name) for name in names]
        if not self.names or len(set(self.names)) != len(self.names):
            raise ValueError("Component names must be nonempty and unique")
        self.mask_indices = [j for j, name in enumerate(self.names) if 'mask' in name.lower()]
        if len(self.mask_indices) > 1 and any('if_active' in name for name in self.names):
            raise ValueError(
                'The preserved if_active preprocessing uses one shared rule mask; provide an explicit schema for multiple rules'
            )
        self.scaler = None

    def rank_normalize(self, raw):
        values = np.asarray(raw, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != len(self.names):
            raise ValueError("Component matrix and ordered names do not align")
        if not len(values) or not np.isfinite(values).all():
            raise ValueError("Component cohort must be nonempty and finite")
        encoded = values.copy()
        for j, name in enumerate(self.names):
            if j not in self.mask_indices:
                encoded[:, j] = (rankdata(values[:, j], method='average') - 0.5) / len(values)
                if 'if_active' in name and self.mask_indices:
                    encoded[:, j] *= values[:, self.mask_indices[0]]
        return encoded

    def fit(self, raw, ids=None):
        encoded = self.rank_normalize(raw)
        index = np.arange(len(encoded)) if ids is None else np.asarray(ids, dtype=np.int64)
        if index.ndim != 1 or not len(index) or np.any(index < 0) or np.any(index >= len(encoded)):
            raise ValueError("Invalid permitted training IDs for component scaler")
        self.scaler = StandardScaler().fit(encoded[index].astype(np.float64))
        return self

    def transform(self, raw):
        if self.scaler is None:
            raise RuntimeError("Fit component scaler on permitted historical training IDs first")
        return np.clip(self.scaler.transform(self.rank_normalize(raw)), -8.0, 8.0).astype(np.float64)

    def fit_transform(self, raw, ids=None):
        return self.fit(raw, ids).transform(raw)

    def state_dict(self):
        if self.scaler is None:
            raise RuntimeError("Component scaler has not been fitted")
        return dict(
            names=self.names,
            mask_indices=self.mask_indices,
            mean=self.scaler.mean_.tolist(),
            scale=self.scaler.scale_.tolist(),
            var=self.scaler.var_.tolist(),
            n_features_in=int(self.scaler.n_features_in_),
            n_samples_seen=np.asarray(self.scaler.n_samples_seen_).tolist(),
            clip=[-8.0, 8.0],
            rank_formula='(average_rank-.5)/N',
            rank_scope='full fixed prediction-origin candidate cohort',
        )

    @classmethod
    def from_state_dict(cls, state):
        obj = cls(state['names'])
        obj.scaler = StandardScaler()
        obj.scaler.mean_ = np.asarray(state['mean'], dtype=np.float64)
        obj.scaler.scale_ = np.asarray(state['scale'], dtype=np.float64)
        obj.scaler.var_ = np.asarray(state['var'], dtype=np.float64)
        obj.scaler.n_features_in_ = int(state['n_features_in'])
        obj.scaler.n_samples_seen_ = np.asarray(state['n_samples_seen'])
        return obj


def inverse_softplus(value):
    return float(np.log(np.expm1(value)))


class PositiveLinear(nn.Module):
    def __init__(self, in_features, out_features, init_weight):
        super().__init__()
        self.raw_weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.normal_(self.raw_weight, mean=inverse_softplus(init_weight), std=0.15)
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x):
        return F.linear(x, F.softplus(self.raw_weight) + 1e-12, self.bias)


class PositiveComponentEncoder(nn.Module):
    def __init__(self, dim, masks=(), hidden=32):
        super().__init__()
        self.masks = list(masks)
        if len(set(self.masks)) != len(self.masks) or any(i < 0 or i >= dim for i in self.masks):
            raise ValueError("Component mask indices must be unique and within the input width")
        self.scores = [j for j in range(dim) if j not in self.masks]
        if not self.scores:
            raise ValueError("At least one predictive score component is required")
        self.first = PositiveLinear(len(self.scores), hidden, 0.1)
        self.second = PositiveLinear(hidden, hidden, 0.035)
        self.context = nn.Linear(len(self.masks), hidden, bias=False) if self.masks else None
        if self.context is not None:
            nn.init.normal_(self.context.weight, std=0.02)

    def forward(self, x):
        hidden = self.first(x[:, self.scores])
        if self.context is not None:
            hidden = hidden + self.context(x[:, self.masks])
        return F.softplus(self.second(F.softplus(hidden)))


class JointHead(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.h = PositiveLinear(hidden, hidden, 0.035)
        self.s = nn.Linear(hidden, hidden, bias=False)
        nn.init.zeros_(self.s.weight)
        self.mix = PositiveLinear(hidden, hidden, 0.035)
        self.out = PositiveLinear(hidden, 1, 0.04)

    def forward(self, h, s):
        hidden = F.softplus(self.h(h) + self.s(s))
        return self.out(F.softplus(self.mix(hidden))).flatten()


def create_generator(name, config=None):
    if name in DATASETS:
        return DatasetSpecificComponentGenerator(name, config)
    if name in ('NDC-substances', 'threads-math-sx'):
        return HistoryNetTransferGenerator(name, config)
    if ':' not in str(name):
        raise ValueError(
            f'No original component recipe for {name!r}; configure a module:ComponentGeneratorClass explicitly.'
        )
    module, class_name = str(name).split(':', 1)
    cls = getattr(import_module(module), class_name)
    generator = cls(config=config or {})
    if not isinstance(generator, ComponentGenerator):
        raise TypeError('Custom component generators must implement ComponentGenerator')
    return generator


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def arrays(path, keys=None):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in (keys if keys is not None else z.files)}


def recipe(name):
    return read_json(ROOT / 'configs' / 'recipes' / (name + '.json'))


def member_names():
    return [f'supervised_preensemble_seed_{s}' for s in SEEDS]


def cutoff(events, fraction):
    n = min(len(events), max(1, int(len(events) * fraction)))
    if n == len(events):
        return n
    timestamp = events[n][0]
    while n and events[n - 1][0] == timestamp:
        n -= 1
    if not n:
        raise ValueError('Insufficient timestamp blocks')
    assert events[n - 1][0] < events[n][0]
    return n


def uniform_open_candidates(context, cap=25000):
    adjacency = defaultdict(set)
    closed = set()
    for _, _, vertices in context:
        for a, b in combinations(vertices, 2):
            adjacency[a].add(b)
            adjacency[b].add(a)
        closed.update(combinations(vertices, 3))
    rng = random.Random(62026)
    candidates = []
    count = 0
    for a in sorted(adjacency):
        for b in sorted((n for n in adjacency[a] if n > a)):
            for c in sorted((n for n in adjacency[a] & adjacency[b] if n > b)):
                tri = (a, b, c)
                if tri in closed:
                    continue
                count += 1
                if len(candidates) < cap:
                    candidates.append(tri)
                else:
                    replacement = rng.randrange(count)
                    if replacement < cap:
                        candidates[replacement] = tri
    candidates.sort()
    assert all(
        (q not in closed and all((b in adjacency[a] for a, b in combinations(q, 2))) for q in candidates)
    )
    return (candidates, count, adjacency)


def attach_labels(future, candidates):
    lookup = {q: i for i, q in enumerate(candidates)}
    y = np.zeros(len(candidates), dtype=np.int8)
    for _, _, vertices in future:
        for q in combinations(vertices, 3):
            i = lookup.get(q)
            if i is not None:
                y[i] = 1
    return y


def aggregate(values, prefix, result):
    a = np.asarray(values, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError('Expected candidate-by-member feature matrix')
    pos = np.maximum(a, 0.0)
    result[f'{prefix}_min'] = a.min(axis=1)
    result[f'{prefix}_mean'] = a.mean(axis=1)
    result[f'{prefix}_max'] = a.max(axis=1)
    result[f'{prefix}_sum'] = a.sum(axis=1)
    result[f'{prefix}_std'] = a.std(axis=1)
    result[f'{prefix}_logsum'] = np.log1p(pos).sum(axis=1)
    result[f'{prefix}_geomean'] = np.exp(np.log1p(pos).mean(axis=1)) - 1.0
    result[f'{prefix}_harmonic'] = a.shape[1] / np.maximum(1e-12, (1.0 / (pos + 1e-12)).sum(axis=1))
    result[f'{prefix}_nonzero'] = (pos > 0).sum(axis=1)


def finite_matrix(features, names):
    x = np.column_stack([features[name] for name in names]).astype(np.float64, copy=False)
    x = np.nan_to_num(x, nan=0.0, posinf=1000000000000.0, neginf=-1000000000000.0)
    return np.sign(x) * np.log1p(np.minimum(np.abs(x), 1000000000000.0))


def top_features(x, y, names, count):
    if len(np.unique(y)) < 2:
        return list(range(x.shape[1]))
    values = []
    for j in range(x.shape[1]):
        plus = average_precision_score(y, x[:, j])
        minus = average_precision_score(y, -x[:, j])
        values.append((max(plus, minus), names[j], j))
    return [j for _, _, j in sorted(values, reverse=True)[: min(count, len(values))]]


class EventHistory:

    def __init__(self):
        self.adj = defaultdict(set)
        self.closed = set()
        self.nodes = Counter()
        self.edges = Counter()
        self.node_groups = Counter()
        self.edge_groups = Counter()
        self.node_closures = Counter()
        self.edge_closures = Counter()
        self.node_times = defaultdict(list)
        self.edge_times = defaultdict(list)
        self.group_times = defaultdict(list)
        self.first = None
        self.last = None
        self.rows = 0

    def update(self, block, eligible):
        for timestamp, _, vs in block:
            if self.first is None:
                self.first = timestamp
            self.last = timestamp
            self.rows += 1
            self.nodes.update(vs)
            for v in vs:
                self.node_times[v].append(timestamp)
            for a, b in combinations(vs, 2):
                edge = (a, b)
                self.edges[edge] += 1
                self.edge_times[edge].append(timestamp)
                self.adj[a].add(b)
                self.adj[b].add(a)
                if len(vs) >= 3:
                    self.edge_groups[edge] += 1
                    self.group_times[edge].append(timestamp)
            if len(vs) >= 3:
                self.node_groups.update(vs)
            self.closed.update(combinations(vs, 3))
        for tri in eligible:
            self.node_closures.update(tri)
            self.edge_closures.update(combinations(tri, 2))

    def features(self, queries):
        out = {}
        span = max(1, self.last - self.first)
        pairs = [tuple(combinations(q, 2)) for q in queries]
        for label, qs, values in (
            ('node_count', queries, self.nodes),
            ('edge_count', pairs, self.edges),
            ('node_group', queries, self.node_groups),
            ('edge_group', pairs, self.edge_groups),
            ('node_closures', queries, self.node_closures),
            ('edge_closures', pairs, self.edge_closures),
            ('node_degree', queries, {v: len(a) for v, a in self.adj.items()}),
        ):
            a = np.asarray([[values.get(v, 0) for v in q] for q in qs], dtype=float)
            aggregate(a, 'event_' + label, out)
            aggregate(a / max(1, self.rows), 'event_rate_' + label, out)
        for label, qs, counts, groups, closures in (
            ('node', queries, self.nodes, self.node_groups, self.node_closures),
            ('edge', pairs, self.edges, self.edge_groups, self.edge_closures),
        ):
            for suffix, source in (('group_fraction', groups), ('closure_fraction', closures)):
                a = np.asarray([[source[v] / max(1, counts[v]) for v in q] for q in qs])
                aggregate(a, f'event_{label}_{suffix}', out)
        for label, qs, mapping in (
            ('node', queries, self.node_times),
            ('edge', pairs, self.edge_times),
            ('edge_group', pairs, self.group_times),
        ):
            requested = {v for q in qs for v in q}
            ages = {
                v: np.asarray([(self.last - t) / span for t in mapping[v]], dtype=float) for v in requested
            }
            for tau in (0.005, 0.02, 0.05, 0.2, 1.0):
                weights = {v: float(np.exp(-a / tau).sum()) for v, a in ages.items()}
                aggregate(
                    np.asarray([[weights[v] for v in q] for q in qs]), f'event_decay_{label}_{tau}', out
                )
            age = {v: a[-1] if len(a) else 1.0 for v, a in ages.items()}
            tenure = {v: a[0] if len(a) else 0.0 for v, a in ages.items()}
            aggregate(np.asarray([[age[v] for v in q] for q in qs]), f'event_age_{label}', out)
            aggregate(np.asarray([[tenure[v] for v in q] for q in qs]), f'event_tenure_{label}', out)
        common = []
        jaccard = []
        coactivity = []
        for es in pairs:
            common.append([len(self.adj[a] & self.adj[b]) for a, b in es])
            jaccard.append(
                [len(self.adj[a] & self.adj[b]) / max(1, len(self.adj[a] | self.adj[b])) for a, b in es]
            )
            coactivity.append(
                [self.edges[a, b] / math.sqrt(max(1, self.nodes[a] * self.nodes[b])) for a, b in es]
            )
        for label, values in (('common', common), ('jaccard', jaccard), ('coactivity', coactivity)):
            aggregate(np.asarray(values), f'event_{label}', out)
        out['event_same_day_recent_edges'] = np.asarray(
            [sum((self.last - self.edge_times[edge][-1] < 86400 for edge in es)) for es in pairs], dtype=float
        )
        return out


def prefix_state(prefix):
    state = EventHistory()
    for timestamp, iterator in groupby(prefix, key=lambda row: row[0]):
        block = list(iterator)
        new = {q for _, _, vs in block for q in combinations(vs, 3)} - state.closed
        eligible = [q for q in new if all((b in state.adj.get(a, set()) for a, b in combinations(q, 2)))]
        state.update(block, eligible)
    return state


def novel_features(context, candidates):
    last = context[-1][0]
    start = context[0][0]
    span = max(1, last - start)
    edges = sorted({edge for q in candidates for edge in combinations(q, 2)})
    ix = {edge: i for i, edge in enumerate(edges)}
    qix = np.asarray([[ix[edge] for edge in combinations(q, 2)] for q in candidates])
    decay = np.zeros((2, len(edges), len(TAUS)))
    hist = {bins: np.zeros((2, len(edges), bins)) for bins in (20, 64, 256)}
    node_events = Counter()
    edge_events = Counter()
    closure_node = Counter()
    closure_edge = Counter()
    novel_node = Counter()
    novel_edge = Counter()
    closure_decay_node = Counter()
    closure_decay_edge = Counter()
    known_edges = set()
    closed = set()
    for timestamp, block in groupby(context, key=lambda row: row[0]):
        new_edges = set()
        new_triples = set()
        for _, _, vs in block:
            node_events.update(vs)
            weight = np.exp(-max(0, last - timestamp) / np.maximum(1, np.asarray(TAUS) * span))
            for edge in combinations(vs, 2):
                edge_events[edge] += 1
                new_edges.add(edge)
                ei = ix.get(edge)
                if ei is not None:
                    decay[0, ei] += weight
                    if len(vs) >= 3:
                        decay[1, ei] += weight
                    for bins, values in hist.items():
                        bi = min(bins - 1, int(bins * (timestamp - start) / span))
                        values[0, ei, bi] += 1
                        if len(vs) >= 3:
                            values[1, ei, bi] += 1
            new_triples.update(combinations(vs, 3))
        for tri in new_triples - closed:
            es = list(combinations(tri, 2))
            novel_node.update(tri)
            novel_edge.update(es)
            if all((edge in known_edges for edge in es)):
                closure_node.update(tri)
                closure_edge.update(es)
                w = math.exp(-max(0, last - timestamp) / max(1, 0.1 * span))
                for v in tri:
                    closure_decay_node[v] += w
                for edge in es:
                    closure_decay_edge[edge] += w
        closed.update(new_triples)
        known_edges.update(new_edges)
    out = {}
    for mode, label in enumerate(('all', 'group')):
        for ti, tau in enumerate(TAUS):
            tag = str(tau).replace('.', 'p')
            aggregate(decay[mode, :, ti][qix], f'continue_decay_{label}_{tag}', out)
        for bins, values in hist.items():
            a = values[mode][qix]
            p = a / np.maximum(1e-12, a.sum(axis=2, keepdims=True))
            cos = []
            overlap = []
            for i, j in ((0, 1), (0, 2), (1, 2)):
                cos.append(
                    np.sum(p[:, i] * p[:, j], axis=1)
                    / np.maximum(1e-12, np.linalg.norm(p[:, i], axis=1) * np.linalg.norm(p[:, j], axis=1))
                )
                overlap.append(np.minimum(p[:, i], p[:, j]).sum(axis=1))
            aggregate(np.column_stack(cos), f'continue_edge_sync_cos_{label}_{bins}', out)
            aggregate(np.column_stack(overlap), f'continue_edge_sync_overlap_{label}_{bins}', out)
            out[f'continue_edge_sync_triple_{label}_{bins}'] = p.min(axis=1).sum(axis=1)
            smoothed = (
                a
                + np.concatenate([np.zeros_like(a[:, :, :1]), a[:, :, :-1]], axis=2)
                + np.concatenate([a[:, :, 1:], np.zeros_like(a[:, :, :1])], axis=2)
            )
            out[f'continue_edge_sync_smooth_{label}_{bins}'] = smoothed.min(axis=1).sum(axis=1)
    for kind, queries, counts, novel, eligible, decayed in (
        ('node', candidates, node_events, novel_node, closure_node, closure_decay_node),
        (
            'edge',
            [[edge for edge in combinations(q, 2)] for q in candidates],
            edge_events,
            novel_edge,
            closure_edge,
            closure_decay_edge,
        ),
    ):
        for label, values in (
            ('novel', novel),
            ('eligible_closures', eligible),
            ('closure_decay', decayed),
            ('novel_per_event', {v: novel[v] / max(1, counts[v]) for v in counts}),
            ('closure_per_event', {v: eligible[v] / max(1, counts[v]) for v in counts}),
            ('eligible_fraction', {v: eligible[v] / max(1, novel[v]) for v in counts}),
        ):
            aggregate(
                np.asarray([[values.get(v, 0) for v in q] for q in queries]), f'continue_{kind}_{label}', out
            )
    return out


def clock_features(prefix, queries, units_per_second, hours):
    last = prefix[-1][0]
    edges = defaultdict(list)
    nodes = defaultdict(list)
    groups = defaultdict(list)
    for timestamp, _, vs in prefix:
        for v in vs:
            nodes[v].append(timestamp)
        for edge in combinations(vs, 2):
            edges[edge].append(timestamp)
            if len(vs) >= 3:
                groups[edge].append(timestamp)
    pairs = [list(combinations(q, 2)) for q in queries]
    out = {
        'event_same_day_recent_edges': np.asarray(
            [sum(((last - edges[e][-1]) / units_per_second < 86400 for e in es)) for es in pairs]
        )
    }
    for label, entities, mapping in (
        ('node', queries, nodes),
        ('edge', pairs, edges),
        ('group', pairs, groups),
    ):
        requested = {v for q in entities for v in q}
        ages = {v: (last - np.asarray(mapping[v], dtype=np.float64)) / units_per_second for v in requested}
        for h in hours:
            decay = {v: np.exp(-age / (h * 3600)).sum() for v, age in ages.items()}
            recent = {v: float((age < h * 3600).sum()) for v, age in ages.items()}
            aggregate(
                np.asarray([[decay[v] for v in q] for q in entities]), f'clock_{label}_decay_{h:g}h', out
            )
            aggregate(
                np.asarray([[recent[v] for v in q] for q in entities]), f'clock_{label}_recent_{h:g}h', out
            )
        bins = {}
        for v in requested:
            phase = (
                (np.asarray(mapping[v], dtype=np.float64) - prefix[0][0]) / units_per_second % 86400 / 3600
            ).astype(int)
            counts = np.bincount(phase, minlength=24).astype(float)
            bins[v] = counts / max(1.0, counts.sum())
        phase = np.asarray([[bins[v] for v in q] for q in entities])
        out[f'clock_{label}_daily_phase_triple_overlap'] = phase.min(axis=1).sum(axis=1)
    return out


def community_features(prefix, queries):
    counts, group_counts = (Counter(), Counter())
    adj = defaultdict(set)
    for _, _, vs in prefix:
        for u, v in combinations(vs, 2):
            counts[u, v] += 1
            adj[u].add(v)
            adj[v].add(u)
            if len(vs) >= 3:
                group_counts[u, v] += 1
    graph = nx.Graph()
    graph.add_nodes_from(sorted(adj))
    graph.add_weighted_edges_from(((u, v, np.log1p(w)) for (u, v), w in sorted(counts.items())))
    communities = nx.community.louvain_communities(graph, seed=41, resolution=1.0)
    membership = {v: i for i, c in enumerate(communities) for v in c}
    sizes = {v: len(c) for c in communities for v in c}
    same, witness, group_witness = ([], [], [])
    for q in queries:
        same.append(sum((membership[u] == membership[v] for u, v in combinations(q, 2))))
        shared = set.intersection(*(adj[v] for v in q)) - set(q)
        witness.append(len(shared))
        group_witness.append(sum((min((group_counts[tuple(sorted((v, w)))] for v in q)) for w in shared)))
    out = {
        'community_same_pairs': np.asarray(same),
        'community_common_witness': np.asarray(witness),
        'community_group_witness_mass': np.asarray(group_witness),
    }
    aggregate(np.asarray([[sizes[v] for v in q] for q in queries]), 'community_size', out)
    return out


def feature_matrix(dataset, prefix, q):
    query = [tuple(map(int, row)) for row in q]
    raw = prefix_state(prefix).features(query)
    base_names = sorted(raw)
    base_x = finite_matrix(raw, base_names).astype(np.float32)
    extra = novel_features(prefix, query)
    if dataset in ('email-Eu', 'tags-ask-ubuntu'):
        raw.update(extra)
        units = 1.0 if dataset == 'email-Eu' else 1000.0
        raw.update(clock_features(prefix, query, units, (1.0, 6.0, 24.0, 168.0, 720.0, 2160.0)))
        raw.update(community_features(prefix, query))
        names = sorted(raw)
        x = finite_matrix(raw, names).astype(np.float32)
        return x, np.asarray(names), x.copy(), base_x, np.asarray(base_names)
    extra_names = sorted(extra)
    old_x = np.column_stack([base_x, finite_matrix(extra, extra_names)]).astype(np.float32)
    names = base_names + extra_names
    units = 1000.0 if dataset == 'email-Enron' else 1.0
    hours = (24.0, 168.0, 720.0, 2160.0) if dataset == 'email-Enron' else (0.25, 1.0, 3.0, 6.0, 24.0)
    new = clock_features(prefix, query, units, hours)
    corrected = old_x.copy()
    corrected[:, names.index('event_same_day_recent_edges')] = np.log1p(
        new.pop('event_same_day_recent_edges')
    )
    new.update(community_features(prefix, query))
    new_names = sorted(new)
    x = np.column_stack([corrected, finite_matrix(new, new_names)]).astype(np.float32)
    return x, np.asarray(names + new_names), old_x, base_x, np.asarray(base_names)


def feature_indices(names, cfg):
    if cfg['view'] == 'base':
        return [i for i, n in enumerate(names) if n.startswith('event_')]
    if cfg['view'] == 'temporal':
        return [
            i
            for i, n in enumerate(names)
            if n.startswith(
                (
                    'event_decay_',
                    'event_age_',
                    'continue_decay_',
                    'continue_edge_sync_',
                    'clock_',
                    'community_',
                )
            )
        ]
    return list(range(len(names)))


def ranking_data(snapshots, target, cfg):
    allowed = [
        v
        for f, v in snapshots.items()
        if f >= 0.2 and v['label_end'] is not None and (int(v['label_end']) <= int(target['cut']))
    ]
    if cfg.get('origin_policy') == 'nonoverlap':
        allowed = [v for v in allowed if v['fraction'] in (0.2, 0.4, 0.6)]
    if not allowed:
        raise ValueError('No completed historical horizon')
    names = target['names'].tolist()
    indices = feature_indices(names, cfg)
    x = np.concatenate([v['x'][:, indices] for v in allowed])
    xv = target['x'][:, indices].copy()
    if cfg['units'] == 'legacy':
        j = names.index('event_same_day_recent_edges')
        if j in indices:
            x[:, indices.index(j)] = np.concatenate([v['old_x'][:, j] for v in allowed])
            xv[:, indices.index(j)] = target['old_x'][:, j]
    y = np.concatenate([v['y'] for v in allowed])
    if len(np.unique(y)) < 2:
        raise ValueError('Historical training needs both classes')
    q = np.concatenate([v['q'] for v in allowed])
    origins = np.concatenate([np.full(len(v['y']), i) for i, v in enumerate(allowed)])
    ends = np.concatenate([np.full(len(v['y']), int(v['label_end'])) for v in allowed])
    weights = np.exp(cfg['recent_weight'] * (ends / int(target['cut']) - 1.0))
    if cfg.get('duration_match'):
        differences = np.concatenate(
            [
                np.full(
                    len(v['y']),
                    np.log(
                        max(1.0, v['completed_label_duration_seconds']) / target['duration_proxy_seconds']
                    ),
                )
                for v in allowed
            ]
        )
        weights *= np.exp(-0.5 * differences**2)
    if cfg['deduplicate']:
        _, inv, counts = np.unique(np.column_stack([q, y]), axis=0, return_inverse=True, return_counts=True)
        weights /= counts[inv]
    weights /= weights.mean()
    if cfg.get('balanced'):
        prevalence = np.average(y, weights=weights)
        weights *= np.where(y == 1, 0.5 / prevalence, 0.5 / (1 - prevalence))
    return (
        x,
        y,
        weights,
        origins,
        xv,
        {
            'max_training_label_end': int(ends.max()),
            'prediction_cut': int(target['cut']),
            'train_rows': len(y),
            'train_positives': int(y.sum()),
            'distinct_positive_triangles': len(np.unique(q[y == 1], axis=0)),
            'feature_count': len(indices),
            'units': cfg['units'],
            'overlap_weights': cfg['deduplicate'],
            'duration_match': cfg.get('duration_match', False),
            'origin_policy': cfg.get('origin_policy', 'dense'),
        },
    )


def pair_indices(y, origins, hardness, sampler, seed):
    rng = np.random.default_rng(seed)
    left, right = ([], [])
    for origin in np.unique(origins):
        positive = np.flatnonzero((origins == origin) & (y == 1))
        negative = np.flatnonzero((origins == origin) & (y == 0))
        if not len(positive) or not len(negative):
            continue
        for p in positive:
            random = rng.choice(negative, 32, replace=True)
            if sampler == 'hard':
                hard = negative[np.argsort(hardness[negative], kind='stable')[-max(1, len(negative) // 4) :]]
                random[16:] = rng.choice(hard, 16, replace=True)
            left.extend([p] * len(random))
            right.extend(random.tolist())
    if not left:
        raise ValueError('No within-origin ranking pairs')
    ids = rng.choice(len(left), min(12000, len(left)), replace=False)
    return (np.asarray(left)[ids], np.asarray(right)[ids])


def predict_members(snapshots, target, cfg, seeds):
    if cfg['family'] == 'OOF_STACK':
        raise ValueError('OOF_STACK requires an explicitly recovered component schema')
    x, y, weights, origins, xv, gate = ranking_data(snapshots, target, cfg)
    if cfg.get('input_rank'):
        sorted_x = np.sort(x, axis=0)
        x, xv = [
            np.column_stack(
                [
                    np.searchsorted(sorted_x[:, j], matrix[:, j], side='right') / len(sorted_x)
                    for j in range(matrix.shape[1])
                ]
            ).astype(np.float32)
            for matrix in (x, xv)
        ]
    if cfg['family'] in ('PAIR_LR', 'PAIR_MLP', 'PAIR_AP'):
        ids = top_features(x, y, [str(i) for i in range(x.shape[1])], min(80, x.shape[1]))
        scaler = StandardScaler().fit(x[:, ids])
        xt = np.clip(scaler.transform(x[:, ids]), -8, 8).astype(np.float32)
        xtest = np.clip(scaler.transform(xv[:, ids]), -8, 8).astype(np.float32)
    values = []
    names = target['names'].tolist()
    hardness = np.concatenate(
        [
            v['x'][:, names.index('event_edge_count_harmonic')]
            for f, v in snapshots.items()
            if f >= 0.2
            and v['label_end'] is not None
            and (int(v['label_end']) <= int(target['cut']))
            and (cfg.get('origin_policy') != 'nonoverlap' or f in (0.2, 0.4, 0.6))
        ]
    )
    for seed in seeds:
        if cfg['family'].startswith('PAIR_'):
            pos, neg = pair_indices(y, origins, hardness, cfg['sampler'], seed)
            pw = weights[pos]
            if cfg['family'] == 'PAIR_LR':
                diff = xt[pos] - xt[neg]
                model = LogisticRegression(C=cfg['C'], fit_intercept=False, max_iter=400, random_state=seed)
                model.fit(
                    np.r_[diff, -diff],
                    np.r_[np.ones(len(diff)), np.zeros(len(diff))],
                    sample_weight=np.r_[pw, pw],
                )
                prediction = model.decision_function(xtest)
            else:
                torch.set_num_threads(1)
                torch.manual_seed(seed)
                torch.use_deterministic_algorithms(True)
                model = torch.nn.Sequential(
                    torch.nn.Linear(xt.shape[1], 32), torch.nn.Tanh(), torch.nn.Linear(32, 1)
                )
                optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=0.001 / cfg['C'])
                tx, tw = (torch.from_numpy(xt), torch.from_numpy(pw.astype(np.float32)))
                pp, neg_ids = (torch.from_numpy(pos), torch.from_numpy(neg))
                rng = np.random.default_rng(seed)
                for _ in range(cfg['epochs']):
                    if cfg['family'] == 'PAIR_AP':
                        for origin in rng.permutation(np.unique(origins)):
                            positive = np.flatnonzero((origins == origin) & (y == 1))
                            negative = np.flatnonzero((origins == origin) & (y == 0))
                            if not len(positive) or not len(negative):
                                continue
                            negative_sample = rng.choice(negative, min(768, len(negative)), replace=False)
                            ps = model(tx[positive]).ravel()
                            ns = model(tx[negative_sample]).ravel()
                            rank_pos = 1.0 + (torch.sigmoid((ps[None, :] - ps[:, None]) / 0.5).sum(1) - 0.5)
                            rank_neg = torch.sigmoid((ns[None, :] - ps[:, None]) / 0.5).sum(1) * (
                                len(negative) / len(negative_sample)
                            )
                            pw_origin = torch.from_numpy(weights[positive].astype(np.float32))
                            loss = (
                                1.0 - (rank_pos / (rank_pos + rank_neg) * pw_origin).sum() / pw_origin.sum()
                            )
                            optimizer.zero_grad()
                            loss.backward()
                            optimizer.step()
                    else:
                        order = rng.permutation(len(pos))
                        for start in range(0, len(order), 1024):
                            ix = torch.from_numpy(order[start : start + 1024])
                            loss = (
                                torch.nn.functional.softplus(
                                    -(model(tx[pp[ix]]) - model(tx[neg_ids[ix]])).ravel()
                                )
                                * tw[ix]
                            ).mean()
                            optimizer.zero_grad()
                            loss.backward()
                            optimizer.step()
                with torch.no_grad():
                    prediction = model(torch.from_numpy(xtest)).ravel().numpy()
            gate['ranking_pairs_per_seed'] = len(pos) if cfg['family'] != 'PAIR_AP' else 0
            if cfg['family'] == 'PAIR_AP':
                gate['objective'] = 'historical within-origin differentiable average precision'
        else:
            chosen = []
            rng = np.random.default_rng(seed)
            for origin in np.unique(origins):
                pos = np.flatnonzero((origins == origin) & (y == 1))
                neg = np.flatnonzero((origins == origin) & (y == 0))
                budget = min(len(neg), max(256, 32 * len(pos)))
                if cfg['sampler'] == 'full':
                    sampled = neg
                elif cfg['sampler'] == 'hard':
                    hard = neg[np.argsort(hardness[neg], kind='stable')[-budget // 2 :]]
                    rest = np.setdiff1d(neg, hard)
                    sampled = np.r_[hard, rng.choice(rest, budget - len(hard), replace=False)]
                else:
                    sampled = rng.choice(neg, budget, replace=False)
                chosen.extend(np.r_[pos, sampled].tolist())
            chosen = np.asarray(chosen)
            if cfg['family'] in ('ET', 'ET_FULL'):
                model = ExtraTreesClassifier(
                    n_estimators=100 if cfg['family'] == 'ET_FULL' else 80,
                    max_depth=8,
                    max_features=0.3,
                    min_samples_leaf=cfg['leaf'],
                    n_jobs=1,
                    random_state=seed,
                )
            else:
                full = cfg['family'] == 'HG_FULL'
                model = HistGradientBoostingClassifier(
                    max_iter=150 if full else 120,
                    learning_rate=0.02 if full else 0.04,
                    max_leaf_nodes=43 if full else 23,
                    min_samples_leaf=cfg['leaf'],
                    l2_regularization=0.0 if full else 1 / cfg['C'],
                    random_state=seed,
                )
            model.fit(x[chosen], y[chosen], sample_weight=weights[chosen])
            prediction = model.predict_proba(xv)[:, 1]
            gate['sampled_train_rows'] = len(chosen)
        # The joint head consumes each predictor before rank averaging or rule fusion.
        values.append(np.asarray(prediction).copy())
    return np.column_stack(values), gate


def enron_backbone(snapshots, target, seed):
    """Fit the fixed decay-feature model using only completed label windows."""
    allowed = [
        row for row in snapshots if row['fraction'] < 0.8 and int(row['label_end']) <= int(target['cut'])
    ]
    if not allowed:
        raise ValueError('No completed historical label windows')
    x = np.concatenate([row['x'] for row in allowed])
    y = np.concatenate([row['y'] for row in allowed])
    if len(np.unique(y)) < 2:
        raise ValueError('Too few historical training classes')
    prevalence = float(y.mean())
    weights = np.where(y == 1, 0.5 / prevalence, 0.5 / (1 - prevalence))
    prefixes = ('event_decay_', 'event_age_', 'event_tenure_')
    indices = [i for i, name in enumerate(target['names']) if name.startswith(prefixes)]
    train = x[:, indices]
    ordered = np.sort(train, axis=0)

    def percentile(matrix):
        columns = [
            np.searchsorted(ordered[:, j], matrix[:, j], side='right') / len(train)
            for j in range(train.shape[1])
        ]
        return np.column_stack(columns).astype(np.float32)

    model = HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.02,
        max_leaf_nodes=43,
        min_samples_leaf=40,
        l2_regularization=0.0,
        random_state=seed,
    )
    model.fit(percentile(train), y, sample_weight=weights)
    scores = model.predict_proba(percentile(target['x'][:, indices]))[:, 1]
    if not np.isfinite(scores).all():
        raise ValueError('Invalid historical backbone prediction')
    return scores, dict(
        max_training_label_end=max(int(row['label_end']) for row in allowed),
        prediction_cut=int(target['cut']),
        train_positives=int(y.sum()),
        train_rows=len(y),
    )


def high_pool(score, count):
    return np.argsort(-score, kind='stable')[: min(len(score), int(count))]


def localized(record, cfg):
    result = {**record, 'x': record['x'].copy()}
    if cfg['feature_mode'] == 'rank':
        result['x'] = np.column_stack(
            [rankdata(record['x'][:, j]) / len(record['x']) for j in range(record['x'].shape[1])]
        )
    order = np.argsort(-record['base'], kind='stable')
    position = np.empty(len(order), dtype=int)
    position[order] = np.arange(len(order))
    result['x'][:, 0] = np.maximum(0.0, 1 - position / min(cfg['pool'], len(order)))
    return result


def eligible(records, target):
    allowed = [r for r in records if r['label_end'] is not None and r['label_end'] <= target['cut']]
    assert all((r['cut'] < target['cut'] for r in allowed))
    return allowed


def enron_local_scores(records, target, cfg, seeds):
    past = eligible(records, target)
    assert past
    pools = [high_pool(r['base'], cfg['pool']) for r in past]
    x = np.concatenate([r['x'][p] for r, p in zip(past, pools)])
    y = np.concatenate([r['y'][p] for r, p in zip(past, pools)])
    q = np.concatenate([r['q'][p] for r, p in zip(past, pools)])
    origin = np.concatenate([np.full(len(p), i) for i, p in enumerate(pools)])
    _, inv, count = np.unique(np.column_stack([q, y]), axis=0, return_inverse=True, return_counts=True)
    weight = 1 / count[inv]
    weight /= weight.mean()
    gate = {
        'max_meta_label_end': max((int(r['label_end']) for r in past)),
        'prediction_cut': target['cut'],
        'origins': [r['fraction'] for r in past],
        'training_rows': len(y),
        'training_positives': int(y.sum()),
        'distinct_positive_triangles': len(np.unique(q[y == 1], axis=0)),
        'training_backbone_scores_are_out_of_time': True,
        'full_cohort_preserved': True,
    }
    if len(np.unique(y)) < 2:
        local = target['base'].copy()
        gate['fallback'] = 'insufficient_classes'
    else:
        selected = top_features(x, y, target['names'], cfg['features'])
        selected = list(dict.fromkeys([0] + list(selected)))
        xt = x[:, selected]
        xv = target['x'][:, selected]
        scaler = StandardScaler()
        xt = scaler.fit_transform(xt)
        xv = scaler.transform(xv)
        values = []
        for seed in seeds:
            if cfg['family'] == 'HG':
                model = HistGradientBoostingClassifier(
                    max_iter=100,
                    max_leaf_nodes=7,
                    min_samples_leaf=15,
                    l2_regularization=cfg['strength'],
                    learning_rate=0.03,
                    early_stopping=False,
                    random_state=seed,
                )
                model.fit(xt, y, sample_weight=weight)
                values.append(model.predict_proba(xv)[:, 1])
            elif cfg['family'] == 'LR':
                model = LogisticRegression(C=cfg['strength'], max_iter=1000, random_state=seed)
                model.fit(xt, y, sample_weight=weight)
                values.append(model.decision_function(xv))
            else:
                rng = np.random.default_rng(seed)
                left = []
                right = []
                pw = []
                for oi in np.unique(origin):
                    pos = np.flatnonzero((origin == oi) & (y == 1))
                    neg = np.flatnonzero((origin == oi) & (y == 0))
                    if not len(pos) or not len(neg):
                        continue
                    for pi in pos:
                        ni = rng.choice(neg, min(32, len(neg)), replace=False)
                        left.extend([pi] * len(ni))
                        right.extend(ni.tolist())
                        pw.extend([weight[pi]] * len(ni))
                if not left:
                    values.append(target['base'])
                    continue
                keep = rng.choice(len(left), min(12000, len(left)), replace=False)
                diff = xt[np.asarray(left)[keep]] - xt[np.asarray(right)[keep]]
                pair_weight = np.asarray(pw)[keep]
                model = LogisticRegression(
                    C=cfg['strength'], fit_intercept=False, max_iter=1000, random_state=seed
                )
                model.fit(
                    np.concatenate([diff, -diff]),
                    np.r_[np.ones(len(diff)), np.zeros(len(diff))],
                    sample_weight=np.r_[pair_weight, pair_weight],
                )
                values.append(model.decision_function(xv))
        local = np.mean(values, axis=0)
        gate['selected_features'] = [target['names'][i] for i in selected]
    assert np.all(np.isfinite(local))
    return local, gate


def signal_values(prefix, q):

    size = len(prefix)
    node_count = Counter()
    edge_count = Counter()
    edge_rows = defaultdict(list)
    hist = defaultdict(lambda: np.zeros(48, dtype=np.float64))
    for index, (timestamp, _, vertices) in enumerate(prefix):
        nodes = tuple(sorted(set(vertices)))
        node_count.update(nodes)
        for edge in combinations(nodes, 2):
            edge_count[edge] += 1
            edge_rows[edge].append(index)
            hist[edge][timestamp % 86400 // 1800] += 1
    rows = {edge: np.asarray(indices, dtype=np.int64) for edge, indices in edge_rows.items()}
    empty = np.empty(0, dtype=np.int64)
    normalized_hist = {edge: values / max(1.0, float(values.sum())) for edge, values in hist.items()}
    zero = np.zeros(48, dtype=np.float64)
    output = {name: np.empty(len(q), dtype=np.float64) for name in SIGNALS}
    radii = {value: max(1, int(round(size * value))) for value in (0.005, 0.01)}

    def close_pairs(left, right, radius):
        if not len(left) or not len(right):
            return 0
        return int(
            np.sum(
                np.searchsorted(right, left + radius, side='right')
                - np.searchsorted(right, left - radius, side='left')
            )
        )

    for index, triangle in enumerate(q):
        edges = tuple(combinations(tuple(map(int, triangle)), 2))
        ratios = np.asarray(
            [edge_count[e] / max(1.0, min(node_count[e[0]], node_count[e[1]])) for e in edges]
        )
        output[SIGNALS[0]][index] = np.log1p(ratios).prod()
        profiles = [normalized_hist.get(edge, zero) for edge in edges]
        output[SIGNALS[1]][index] = min(
            (float(np.minimum(profiles[a], profiles[b]).sum()) for a, b in ((0, 1), (0, 2), (1, 2)))
        )
        for fraction, signal_name in ((0.01, SIGNALS[2]), (0.005, SIGNALS[3])):
            overlaps = np.asarray(
                [
                    close_pairs(rows.get(edges[a], empty), rows.get(edges[b], empty), radii[fraction])
                    for a, b in ((0, 1), (0, 2), (1, 2))
                ],
                dtype=np.float64,
            )
            transformed = np.log1p(overlaps)
            output[signal_name][index] = np.log1p(transformed).sum() if fraction == 0.01 else transformed.mean()
    return output


def direction_selection(values, y, label_end, prediction_cut):
    assert label_end <= prediction_cut
    directions = {}
    evidence = {}
    for name in SIGNALS:
        x = np.nan_to_num(values[name])
        positive = float(average_precision_score(y, x))
        negative = float(average_precision_score(y, -x))
        directions[name] = 1 if positive >= negative else -1
        evidence[name] = dict(sign=directions[name], positive_AP=positive, negative_AP=negative)
    return (
        directions,
        dict(direction_selection_label_end=label_end, prediction_cut=prediction_cut, signals=evidence),
    )


class TagHistory:

    def __init__(self, prefix):
        self.adj = defaultdict(set)
        self.closed = set()
        self.node = Counter()
        self.edge = Counter()
        self.group = Counter()
        self.nc = Counter()
        self.ec = Counter()
        self.last = {}
        self.decay = {t: Counter() for t in (0.01, 0.05, 0.2, 1.0)}
        self.start = prefix[0][0]
        self.end = prefix[-1][0]
        self.span = max(1, self.end - self.start)
        for timestamp, iterator in groupby(prefix, key=lambda v: v[0]):
            block = list(iterator)
            new = {q for _, _, vs in block for q in combinations(vs, 3)} - self.closed
            eligible = [q for q in new if all((b in self.adj[a] for a, b in combinations(q, 2)))]
            for q in eligible:
                self.nc.update(q)
                self.ec.update(combinations(q, 2))
            for _, _, vs in block:
                self.node.update(vs)
                edges = list(combinations(vs, 2))
                self.edge.update(edges)
                if len(vs) >= 3:
                    self.group.update(edges)
                for edge in edges:
                    x, y = edge
                    self.adj[x].add(y)
                    self.adj[y].add(x)
                    self.last[edge] = timestamp
                    for tau, count in self.decay.items():
                        count[edge] += math.exp(-(self.end - timestamp) / (tau * self.span))
            self.closed.update(new)

    def features(self, queries):
        output = defaultdict(list)
        for tri in queries:
            tri = tuple(map(int, tri))
            edges = list(combinations(tri, 2))
            groups = {
                'edge_count': [self.edge[e] for e in edges],
                'edge_group': [self.group[e] for e in edges],
                'node_count': [self.node[v] for v in tri],
                'node_degree': [len(self.adj[v]) for v in tri],
                'node_closure': [self.nc[v] for v in tri],
                'edge_closure': [self.ec[e] for e in edges],
                'edge_age': [(self.end - self.last[e]) / self.span for e in edges],
                'edge_common': [len(self.adj[x] & self.adj[y]) for x, y in edges],
                'edge_jaccard': [
                    len(self.adj[x] & self.adj[y]) / max(1, len(self.adj[x] | self.adj[y])) for x, y in edges
                ],
                'edge_coactivity': [
                    self.edge[x, y] / math.sqrt(max(1, self.node[x] * self.node[y])) for x, y in edges
                ],
            }
            for tau, counts in self.decay.items():
                groups[f'decay_{tau}'] = [counts[e] for e in edges]
            for name, values in groups.items():
                v = np.asarray(values, dtype=float)
                for suffix, val in [
                    ('min', v.min()),
                    ('mean', v.mean()),
                    ('max', v.max()),
                    ('std', v.std()),
                    ('logsum', np.log1p(v).sum()),
                    ('harmonic', 3 / np.sum(1 / (v + 1e-12))),
                ]:
                    output[name + '_' + suffix].append(val)
            output['common_three'].append(len(set.intersection(*(self.adj[v] for v in tri))))
        names = sorted(output)
        x = np.column_stack([output[n] for n in names])
        return (np.log1p(np.maximum(x, 0)).astype(np.float32), names)


def constraint(y, population_y, reference_size, config):
    p, n = int(np.sum(y)), len(y) - int(np.sum(y))
    pp, nn = int(np.sum(population_y)), len(population_y) - int(np.sum(population_y))
    factor = (p / n) / (pp / nn) if n and pp and nn else None
    size_factor = len(y) / reference_size
    return {
        'sample_candidates': len(y),
        'sample_positives': p,
        'sample_negatives': n,
        'population_candidates': len(population_y),
        'population_positives': pp,
        'population_positive_negative_ratio': pp / nn if nn else None,
        'sample_positive_negative_ratio': p / n if n else None,
        'ratio_factor': factor,
        'size_factor': size_factor,
        'ratio_valid': factor is not None and config['ratio_min'] <= factor <= config['ratio_max'],
        'size_valid': config['size_min'] <= size_factor <= config['size_max'],
    }


def quota_sample(y, n, seed):
    rng = np.random.default_rng(seed)
    n = min(n, len(y))
    pos, neg = np.flatnonzero(y), np.flatnonzero(y == 0)
    np_ = int(round(n * len(pos) / len(y)))
    selected = np.r_[
        rng.choice(pos, min(np_, len(pos)), replace=False),
        rng.choice(neg, n - min(np_, len(pos)), replace=False),
    ]
    return np.sort(selected)


def capsnap(snapshots, cut, cap, seed=41, profile='last3'):
    permitted = [v for v in snapshots if v['label_end'] <= cut]
    permitted = permitted[-(1 if profile == 'last1' else 3) :]
    if not permitted:
        raise ValueError('No completed past training window')
    x, y = np.concatenate([v['x'] for v in permitted]), np.concatenate([v['y'] for v in permitted])
    ids = quota_sample(y, cap, seed)
    gate = {
        'max_training_label_end': max(v['label_end'] for v in permitted),
        'prediction_cut': cut,
        'training_rows': len(ids),
        'training_positives': int(y[ids].sum()),
    }
    gate['training_sample_gate'] = constraint(
        y[ids], y, cap, dict(ratio_min=0.5, ratio_max=2.0, size_min=0.8, size_max=1.25)
    )
    gate['warmup_below_frozen_scale'] = not gate['training_sample_gate']['size_valid']
    assert gate['max_training_label_end'] <= cut
    return x[ids], y[ids], gate


def seed_history(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)


class HistoryNet(nn.Module):
    def __init__(self, dim, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, width),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(width, 1),
        )

    def forward(self, x):
        return self.net(x).flatten()


def history_fit(x, y, target, config, seed, epochs, selection_y=None):
    seed_history(seed)
    scaler = StandardScaler().fit(x)
    tx = torch.tensor(scaler.transform(x), dtype=torch.float32, device="cpu")
    ty = torch.tensor(y, dtype=torch.float32, device="cpu")
    vx = torch.tensor(scaler.transform(target), dtype=torch.float32, device="cpu")
    model = HistoryNet(x.shape[1], config['width']).to("cpu")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    weight = ((len(y) - y.sum()) / y.sum()) ** config['weight_power']
    curves = {}
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(tx), device="cpu")
        for ids in order.split(1024):
            optimizer.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(
                model(tx[ids]), ty[ids], pos_weight=torch.tensor([weight], device="cpu", dtype=torch.float32)
            )
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        if selection_y is not None and epoch % 5 == 0:
            model.eval()
            with torch.no_grad():
                sc = torch.sigmoid(model(vx)).cpu().numpy()
            curves[epoch] = sc
    model.eval()
    with torch.no_grad():
        logits = model(vx).cpu().numpy()
    return model, scaler, logits, curves


class DatasetSpecificComponentGenerator(ComponentGenerator):
    def __init__(self, dataset, config=None):
        if dataset not in DATASETS:
            raise ValueError(f'No recovered original recipe for dataset {dataset!r}')
        self.dataset = dataset
        self.config = config or {}

    def generate_for_context(self, context):
        raise ValueError(
            'Built-in recipes bind the original event cohort, historical windows and candidate IDs. '
            'Use an explicit custom ComponentGenerator for a new dataset or cohort.'
        )

    def _cohorts(self):
        rows = read_json(ROOT / 'data' / 'cohorts/INDEX.json')[self.dataset]
        result = {}
        for row in rows:
            data = arrays(ROOT / 'data' / 'cohorts' / self.dataset / row['file'], ('q', 'cut'))
            digest = hashlib.sha256(np.ascontiguousarray(data['q']).tobytes()).hexdigest()
            if digest != row['candidate_sha256'] or int(data['cut']) != row['cut']:
                raise ValueError('Original historical candidate identity/order was changed')
            result[row['file'].removesuffix('.npz')] = {**data, **row}
        return result

    def _snapshots(self, events, cohorts):
        snaps, bases = {}, {}
        max_cut = int(cohorts['80']['cut'])
        for key, record in sorted(cohorts.items(), key=lambda item: item[1]['fraction']):
            f, cut = float(record['fraction']), int(record['cut'])
            if cut > max_cut:
                raise ValueError('Snapshot crosses final prediction time')
            q = record['q']
            x, names, old_x, base_x, base_names = feature_matrix(self.dataset, events[:cut], q)
            end = record['label_end']
            if end is None and f < 0.8:
                end = cutoff(events, round(f + 0.2, 2))
            if end is not None and int(end) > max_cut:
                raise ValueError('Attempt to use final evaluation labels in component generation')
            prior = cutoff(events, round(f - 0.2, 2)) if f > 0.2 else 0
            units = 1000.0 if self.dataset in ('email-Enron', 'tags-ask-ubuntu') else 1.0
            snap = dict(
                q=q,
                cut=np.asarray(cut),
                fraction=f,
                label_end=end,
                x=x,
                names=names,
                old_x=old_x,
                duration_proxy_seconds=max(1.0, (events[cut - 1][0] - events[prior][0]) / units),
                completed_label_duration_seconds=(
                    max(1.0, (events[int(end) - 1][0] - events[cut][0]) / units) if end is not None else None
                ),
            )
            if end is not None:
                snap['y'] = attach_labels(events[cut : int(end)], [tuple(map(int, row)) for row in q])
            base = {**snap, 'x': base_x, 'names': base_names}
            snaps[f], bases[f] = snap, base
        return snaps, bases

    def _align(self, outputs):
        target = arrays(ROOT / 'data' / self.dataset / 'candidates.npz', ('train_q', 'target_q'))
        aligned = {}
        for role, batch in outputs.items():
            wanted = target['train_q' if role == 'fit' else 'target_q']
            lookup = {tuple(row): i for i, row in enumerate(batch.q)}
            try:
                ids = np.asarray([lookup[tuple(row)] for row in wanted], dtype=np.int64)
            except KeyError as exc:
                raise ValueError('Original model candidate absent from generated component cohort') from exc
            if not np.array_equal(batch.q[ids], wanted):
                raise ValueError('Candidate ID alignment failed')
            aligned[role] = ComponentBatch(
                wanted,
                batch.values[ids],
                batch.names,
                batch.mask_indices,
                {
                    **batch.metadata,
                    'component_cohort_rows': len(batch.q),
                    'output_rows': len(wanted),
                    'candidate_alignment': 'exact sorted tuple lookup; output in model candidate order',
                },
            )
        return aligned

    def _transfer(self, snaps):
        outputs = {}
        for f, role in ((0.6, 'fit'), (0.8, 'target')):
            target = snaps[f]
            policy = self.config.get('recipe_policy', 'frozen_fit')
            if policy not in ('frozen_fit', 'original_stage'):
                raise ValueError('Unknown recipe policy')
            recipe_role = 'fit' if policy == 'frozen_fit' else role
            route_lock = recipe(self.dataset + '_' + recipe_role)
            route = route_lock['route']
            if route['kind'] != 'current':
                raise ValueError(
                    'Unsupported changed archived route; provide an explicit recovered generator'
                )
            cfg = route['config']
            members, gate = predict_members(snaps, target, cfg, SEEDS)
            if int(gate['max_training_label_end']) > int(target['cut']):
                raise ValueError('Supervised component training exceeds prediction cutoff')
            active = float(bool(cfg['fusion']))
            group = target['x'][:, target['names'].tolist().index('continue_edge_sync_triple_group_64')]
            values = np.column_stack([members, group * active, np.full(len(group), active)])
            if self.dataset == 'tags-ask-ubuntu':

                values = values.astype(np.float32)
            names = member_names() + ['group_rule_if_active', 'group_rule_active_mask']
            outputs[role] = ComponentBatch(
                target['q'],
                values,
                names,
                (4,),
                dict(
                    dataset=self.dataset,
                    role=role,
                    route=route,
                    parameter_gate=gate,
                    recipe_policy=policy,
                    recipe_origin=recipe_role,
                    archived_stage_route=recipe(self.dataset + "_" + role)["route"],
                    raw_members_before_rank_mean_fusion=True,
                    rule_active=bool(active),
                    route_selection_label_end=route_lock.get(
                        'maximum_hyperparameter_label_end', route_lock.get('max_selection_label_end')
                    ),
                    inherited_node_cohort_bias=True,
                    strict_pipeline_causality_proven=False,
                    final_evaluation_labels_used=False,
                    status='generated',
                ),
            )
        return outputs

    def _primary(self, snaps):
        cfg = recipe('primary')['config']
        outputs = {}
        for f, role in ((0.6, 'fit'), (0.8, 'target')):
            target = snaps[f]
            values, gate = predict_members(snaps, target, cfg, SEEDS)
            if gate['max_training_label_end'] > int(target['cut']):
                raise ValueError('Historical component training exceeds prediction time')
            outputs[role] = ComponentBatch(
                target['q'],
                values,
                [f'PAIR_LR_decision_seed_{s}' for s in SEEDS],
                (),
                dict(
                    dataset=self.dataset,
                    role=role,
                    upstream_config=cfg,
                    parameter_gate=gate,
                    inherited_outcome_stopping_or_selection_bias=True,
                    strict_pipeline_causality_proven=False,
                    final_evaluation_labels_used=False,
                    status='generated',
                ),
            )
        return outputs

    def _enron(self, snaps, bases):
        records, components, gates = [], {}, {}
        for f in (0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.8):
            target = snaps[f]
            scores, per_seed = [], []
            for seed in SEEDS:
                score, gate = enron_backbone(bases.values(), bases[f], seed)
                if gate['max_training_label_end'] > int(target['cut']):
                    raise ValueError('HG component label boundary exceeded')
                scores.append(score)
                per_seed.append(gate)
            names = target['names'].tolist()
            rule = target['x'][:, names.index('continue_edge_sync_triple_group_64')]
            hg = np.mean(scores, axis=0)

            backbone = 0.8 * rankdata(hg) / len(hg) + 0.2 * rankdata(rule) / len(rule)
            columns = [
                i
                for i, n in enumerate(names)
                if n.startswith(('event_', 'clock_', 'community_', 'continue_edge_sync_', 'continue_decay_'))
                and n.endswith(('_min', '_mean', '_harmonic', '_logsum'))
            ]
            forced = [names.index(n) for n in ('community_same_pairs', 'continue_edge_sync_triple_group_64')]
            columns = list(dict.fromkeys(forced + columns))
            record = dict(
                x=np.column_stack([rankdata(backbone) / len(backbone), target['x'][:, columns]]),
                names=['backbone_percentile'] + [names[i] for i in columns],
                base=backbone,
                q=target['q'],
                cut=int(target['cut']),
                label_end=target['label_end'],
                fraction=f,
            )
            if 'y' in target:
                record['y'] = target['y']
            records.append(record)
            components[f] = scores + [rule]
            gates[f] = per_seed
        selected = recipe('enron')['selected']
        outputs = {}
        for f, role in ((0.6, 'fit'), (0.8, 'target')):
            target = next(r for r in records if r['fraction'] == f)
            pool = records if f == 0.6 else [localized(r, selected['config']) for r in records]
            fit_target = target if f == 0.6 else localized(target, selected['config'])
            local, local_gates = [], []
            for seed in SEEDS:
                score, gate = enron_local_scores(pool, fit_target, selected['config'], (seed,))
                if gate['max_meta_label_end'] > target['cut']:
                    raise ValueError('Local PAIR_LR label boundary exceeded')
                if gate.get('fallback'):
                    raise ValueError(
                        'Original predictor fallback cannot be presented as a genuine PAIR_LR component'
                    )
                local.append(score)
                local_gates.append(gate)
            names = (
                [f'HG_probability_seed_{s}' for s in SEEDS]
                + ['group_sync64_rule']
                + [f'PAIR_LR_decision_seed_{s}' for s in SEEDS]
            )
            domain = np.argsort(-target['base'], kind='stable')[
                : min(len(target['base']), selected['config']['pool'])
            ]
            outputs[role] = ComponentBatch(
                target['q'],
                np.column_stack(components[f] + local),
                names,
                (),
                dict(
                    dataset=self.dataset,
                    role=role,
                    hg_parameter_gates=gates[f],
                    local_parameter_gates=local_gates,
                    pair_lr_training_scope='original historical top200',
                    all_candidate_component_prediction=True,
                    pair_lr_score_scope='original fit_score decision_function evaluates all target rows',
                    original_final_H_rerank_scope_ids=domain.tolist(),
                    extrapolation_note='Scores outside original top200 are genuine model extrapolations; their predictive validity is not independently established.',
                    original_final_H_not_generated=True,
                    final_evaluation_labels_used=False,
                    inherited_recipe_selection_max_label_end=8706,
                    strict_pipeline_causality_proven=False,
                    status='generated',
                ),
            )
        return outputs

    def _highschool(self, events, cohorts):
        snapshots = {int(round(r['fraction'] * 100)): r for r in cohorts.values()}
        values = {
            origin: signal_values(events[: int(record['cut'])], record['q'])
            for origin, record in snapshots.items()
        }
        outputs = {}
        for origin, prior, role in ((60, 40, 'fit'), (80, 60, 'target')):
            previous, current = snapshots[prior], snapshots[origin]
            labels = attach_labels(
                events[int(previous['cut']) : int(current['cut'])],
                [tuple(map(int, q)) for q in previous['q']],
            )
            directions, gate = direction_selection(
                values[prior], labels, int(current['cut']), int(current['cut'])
            )

            signed = np.column_stack(
                [directions[name] * np.nan_to_num(values[origin][name]) for name in SIGNALS]
            )
            outputs[role] = ComponentBatch(
                current['q'],
                signed,
                SIGNALS,
                (),
                dict(
                    dataset=self.dataset,
                    role=role,
                    directions=directions,
                    direction_gate=gate,
                    original_recipes=recipe('highschool')[self.dataset]['recipes'],
                    component_scope='union of actual Dual-Mapping/MLSHoL source rule members, before nested rank fusion',
                    final_labels_used_for_original_recipe_selection=False,
                    final_evaluation_labels_used_for_new_component_generation=False,
                    strict_pipeline_causality_proven=False,
                    status='generated',
                ),
            )
        return outputs

    def _tags(self, events, cohorts):
        records = {}
        max_cut = int(cohorts['test']['cut'])
        for key, row in cohorts.items():
            cut = int(row['cut'])
            x, names = TagHistory(events[:cut]).features(row['q'])

            allowed_end = row['label_end'] if key != 'test' else None
            item = dict(q=row['q'], x=x, names=names, cut=cut, label_end=allowed_end)
            if allowed_end is not None:
                end = int(allowed_end)
                if end > max_cut:
                    raise ValueError('Historical tags labels exceed final prediction time')
                item['y'] = attach_labels(events[cut:end], [tuple(map(int, q)) for q in row['q']])
            records[key] = item
        historical = [v for key, v in records.items() if key not in ('train', 'test')]
        historical.sort(key=lambda row: row['cut'])
        cfg = dict(ensemble_seeds=[41, 42], epochs=20, width=128, weight_power=0.5)
        outputs = {}
        for key, role in (('train', 'fit'), ('test', 'target')):
            target = records[key]
            x, y, gate = capsnap(historical, target['cut'], 25000)
            members = []
            for seed in cfg['ensemble_seeds']:
                _, _, prediction, _ = history_fit(x, y, target['x'], cfg, seed, cfg['epochs'])
                members.append(prediction)
            outputs[role] = ComponentBatch(
                target['q'],
                np.column_stack(members),
                [f'HistoryNet_logit_seed_{s}' for s in cfg['ensemble_seeds']],
                (),
                dict(
                    dataset=self.dataset,
                    role=role,
                    upstream_config=cfg,
                    parameter_gate=gate,
                    source_features_rebuilt=True,
                    final_H_sigmoid_mean_not_used=True,
                    final_evaluation_labels_used=False,
                    inherited_cohort_limitations=True,
                    status='generated',
                ),
            )
        return outputs

    def generate(self, output_dir=None, context=None):
        if context is not None:
            return self.generate_for_context(context)
        output = Path(output_dir) if output_dir is not None else None
        if output is not None:
            output.mkdir(parents=True, exist_ok=True)
        events, cohorts = read_events(self.dataset), self._cohorts()
        if self.dataset == 'contact-high-school':
            result = self._highschool(events, cohorts)
        elif self.dataset == 'tags-math-sx':
            result = self._tags(events, cohorts)
        else:
            snaps, bases = self._snapshots(events, cohorts)
            if self.dataset == 'email-Enron':
                result = self._enron(snaps, bases)
            elif self.dataset == 'contact-primary-school':
                result = self._primary(snaps)
            else:
                result = self._transfer(snaps)
        result = self._align(result)
        if output is not None:
            for role, batch in result.items():
                np.savez_compressed(
                    output / (role + '.npz'),
                    q=batch.q,
                    component_x=batch.values,
                    component_names=np.asarray(batch.names),
                    mask_indices=np.asarray(batch.mask_indices, dtype=np.int64),
                )
                (output / (role + '_METADATA.json')).write_text(
                    json.dumps(batch.metadata, ensure_ascii=False, indent=2), encoding='utf-8'
                )
        return result


def write_json(path, data):
    Path(path).write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8'
    )


def generate_transfer_components(ds, prepared, folder, cfg):
    folder.mkdir(parents=True, exist_ok=False)
    source = unpack(ds) / 'protocol'
    raw = source / 'dataset/raw_data' / ds
    times = np.loadtxt(raw / (ds + '-times.txt'), dtype=np.int64)
    counts = np.loadtxt(raw / (ds + '-nverts.txt'), dtype=np.int64)
    vertices = np.loadtxt(raw / (ds + '-simplices.txt'), dtype=np.int64)
    assert len(times) == len(counts) and np.sum(counts) == len(vertices)
    assert np.all(times[1:] >= times[:-1])
    offsets = np.r_[0, np.cumsum(counts)]
    ratios = json.loads((source / 'READY.json').read_text())
    total = len(times)
    native_cuts = {0.6: int(total * ratios['train_ratio']), 0.8: int(total * ratios['test_ratio'])}

    def cut(f):
        f = round(f, 2)
        if f in native_cuts:
            return native_cuts[f]
        n = int(total * f)
        while n and times[n - 1] == times[n]:
            n -= 1
        return n

    for boundary in native_cuts.values():
        if boundary and times[boundary - 1] >= times[boundary]:
            raise ValueError('Native origin splits a timestamp block')
    maximum = native_cuts[0.8]
    events = [
        (int(times[i]), i, tuple(sorted(set(map(int, vertices[offsets[i] : offsets[i + 1]])))))
        for i in range(maximum)
    ]
    windows = []
    for f in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
        c, e = cut(f), cut(round(f + 0.2, 2))
        start = time.monotonic()
        q, _, _ = uniform_open_candidates(events[:c], 25000)
        q = np.asarray(q, dtype=np.int64).reshape(-1, 3)
        if not len(q):
            raise ValueError(f'Empty past candidate cohort at {f}')
        x, names = TagHistory(events[:c]).features(q)
        y = attach_labels(events[c:e], list(map(tuple, q)))
        record = dict(q=q, x=x, y=y, cut=c, label_end=e, names=names)
        windows.append(record)
        np.savez_compressed(
            folder / f'history_{round(f*100)}.npz', q=q, x=x, y=y, cut=c, label_end=e, names=np.asarray(names)
        )
        print(
            json.dumps(
                dict(
                    dataset=ds,
                    stage='historical_snapshot',
                    fraction=f,
                    rows=len(q),
                    positives=int(y.sum()),
                    cut=c,
                    label_end=e,
                    seconds=time.monotonic() - start,
                )
            ),
            flush=True,
        )
    gates = {}
    components = {}
    for role, f in [('fit', 0.6), ('target', 0.8)]:
        c = native_cuts[f]
        with np.load(prepared / f'{role}.npz') as a:
            q = a['q'].copy()
        state = TagHistory(events[:c])
        for tri in map(tuple, q):
            if tri in state.closed or not all(b in state.adj[a] for a, b in combinations(tri, 2)):
                raise ValueError('Native candidates do not match the raw temporal prefix')
        x, names = state.features(q)
        tx, y, gate = capsnap(windows, c, 25000)
        if len(np.unique(y)) != 2:
            raise ValueError('Original HistoryNet sampling has fewer than two past label classes')
        values = []
        for seed in cfg['ensemble_seeds']:
            _, _, prediction, _ = history_fit(tx, y, x, cfg, seed, cfg['epochs'])
            values.append(prediction)
        components[role] = np.column_stack(values)
        gates[role] = gate
        np.savez_compressed(
            folder / f'{role}_raw.npz',
            q=q,
            component_x=components[role],
            names=np.asarray(['HistoryNet_logit_seed_41', 'HistoryNet_logit_seed_42']),
        )
        print(
            json.dumps(dict(dataset=ds, stage='components_generated', role=role, rows=len(q), **gate)),
            flush=True,
        )
    with np.load(prepared / 'training.npz') as a:
        nfit = len(a['fit_y'])
    scaler = ComponentPreprocessor(['HistoryNet_logit_seed_41', 'HistoryNet_logit_seed_42']).fit(
        components['fit'], ids=np.arange(nfit)
    )
    np.savez_compressed(folder / 'scaled.npz', **{r: scaler.transform(x) for r, x in components.items()})
    write_json(folder / 'preprocessing.json', scaler.state_dict())
    write_json(
        folder / 'recipe.json',
        dict(
            recipe='tags-math-sx HistoryNet explicit transfer',
            parameters=cfg,
            historical_origins=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            label_width_fraction=0.2,
            historical_candidates='Original uniform reservoir open-triangle routine, cap=25000, seed=62026',
            completed_window_selection='Original last3 capsnap, proportional quota sampling cap=25000',
            max_label_end_used=maximum,
            native_cuts={str(k): v for k, v in native_cuts.items()},
            parameter_gates=gates,
            final_test_labels_used=False,
            joint_scaler_fits_original_fit_indices_only=True,
            status='new explicitly selected transfer recipe, not original NDC/threads H reconstruction',
        ),
    )


class HistoryNetTransferGenerator(ComponentGenerator):
    def __init__(self, dataset, config=None):
        if dataset not in ('NDC-substances', 'threads-math-sx'):
            raise ValueError('HistoryNet transfer requires a configured NDC or threads cohort')
        self.dataset = dataset
        self.config = dict(dataset_config(dataset)['component_generator_config'])
        self.config.update(config or {})

    def generate_prepared(self, prepared, output_dir):
        torch.set_num_threads(1)
        prepared, output_dir = Path(prepared), Path(output_dir)
        generate_transfer_components(self.dataset, prepared, output_dir, self.config)
        recipe = json.loads((output_dir / 'recipe.json').read_text(encoding='utf-8'))
        batches = {}
        for role in ('fit', 'target'):
            with np.load(output_dir / f'{role}_raw.npz', allow_pickle=False) as raw:
                with np.load(prepared / f'{role}.npz', allow_pickle=False) as cohort:
                    np.testing.assert_array_equal(raw['q'], cohort['q'])
                batches[role] = ComponentBatch(
                    q=raw['q'].copy(),
                    values=raw['component_x'].copy(),
                    names=raw['names'].tolist(),
                    mask_indices=(),
                    metadata=dict(recipe=recipe['recipe'], role=role, **recipe['parameter_gates'][role]),
                )
        return batches

    def generate(self, output_dir=None, context=None):
        if context is not None:
            raise ValueError('HistoryNet transfer is bound to the configured NDC/threads cohorts')
        if output_dir is None:
            with tempfile.TemporaryDirectory() as directory:
                return self.generate(output_dir=Path(directory) / 'components')
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=False)
        prepared = output_dir / 'prepared'
        from pipelines.historynet_joint import prepare

        prepare(self.dataset, prepared)
        return self.generate_prepared(prepared, output_dir / 'components')
