from pathlib import Path
import json
import time
import numpy as np
import networkx as nx
import torch
from sklearn.preprocessing import StandardScaler
from data.prepare import ROOT
from data.complexes import PackedComplexes
from models import dual, network
from train import roles_for, fit_model
from evaluate import evaluate
from pipelines.inputs import unpack, native_check

def write(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')

def triples(path):
    return np.asarray([tuple(sorted(map(int,line.split()))) for line in Path(path).read_text().splitlines() if line.strip()],dtype=np.int64).reshape(-1,3)

def prepare(ds, dest):
    folder = unpack(ds)
    dest.mkdir(parents=True,exist_ok=True)
    proto = folder/'protocol'
    with np.load(proto/'shared_splits'/ds/'fit_val_indices.npz') as a:
        fit, val, y = a['fit_indices'].copy(), a['val_indices'].copy(), a['train_labels'].copy()
    order = np.r_[fit,val]
    for split,role in [('train','fit'),('test','target')]:
        start = time.monotonic()
        q = triples(proto/'dataset'/split/f'{ds}_openTriangles_{split}.txt')
        if role == 'fit':
            q = q[order]
        graph = nx.read_graphml(proto/'dataset'/split/f'{ds}_G_{split}.graphml')
        edges = {tuple(sorted((int(a),int(b)))) for a,b in graph.edges()}
        closed = set(map(tuple,triples(proto/'dataset'/split/f'{ds}_closeTriangles_{split}.txt')))
        dg = dual.build_dual_graph(list(map(tuple,q)))
        features, raw = dual.build_features(list(map(tuple,q)),dict(edges=edges,triangles=closed),dg,return_raw=True)
        rw = dual.build_random_walk_structural_features(dg['edge_index'],len(q),rw_steps=2)
        np.savez_compressed(dest/f'{role}.npz',q=q,
            local=dual.select_feature_block(features,dual.FEATURE_NAMES,dual.local_feature_names()),
            heuristic=dual.build_heuristic_feature_block(raw),rw=rw,edge_index=dg['edge_index'])
        print(json.dumps(dict(stage='structure_prepared',dataset=ds,role=role,N=len(q),edges=dg['edge_index'].shape[1],seconds=time.monotonic()-start)),flush=True)
    np.savez_compressed(dest/'training.npz',order=order,fit_indices=fit,val_indices=val,fit_y=y[fit])

class ReorderedComplexes:
    def __init__(self, packed, order):
        self.packed, self.order = packed, order
    def __getitem__(self, index):
        return self.packed[int(self.order[int(index)])]
    def __len__(self):
        return len(self.order)

def load_roles(ds,model,device,dest,components):
    blocks={}
    for role in ('fit','target'):
        with np.load(dest/f'{role}.npz') as a:
            blocks[role]={k:a[k].copy() for k in a.files}
    with np.load(dest/'training.npz') as a:
        order,y=a['order'].copy(),a['fit_y'].copy()
    q={r:blocks[r].pop('q') for r in blocks}
    rw={}
    for key in ('local','heuristic','rw'):
        scaler=StandardScaler().fit(blocks['fit'][key][:len(y)])
        for role in blocks:
            blocks[role][key]=torch.tensor(scaler.transform(blocks[role][key]),device=device,dtype=torch.float32)
            if key=='rw':rw[role]=blocks[role][key]
    for role in blocks:
        blocks[role]['edge_index']=torch.tensor(blocks[role]['edge_index'],device=device,dtype=torch.long)
    if model=='Dual-Mapping':
        structure=blocks
    else:
        packed={r:PackedComplexes(ROOT/'data'/ds/f'complexes_{r}.npz') for r in q}
        np.testing.assert_array_equal(packed['fit'].arrays['q'][order],q['fit'])
        np.testing.assert_array_equal(packed['target'].arrays['q'],q['target'])
        structure={'fit':ReorderedComplexes(packed['fit'],order),'target':packed['target']}
    return roles_for(model,structure,rw,q,components),y

def run(args, cfg):
    from models.components import create_generator

    torch.set_num_threads(1)
    network.DEVICE = torch.device(args.device)
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output/'config.json', dict(cfg, requested_mode='component_joint'))
    prepared = args.output/'prepared'
    prepare(args.dataset, prepared)
    generator = create_generator(cfg['component_generator'], cfg['component_generator_config'])
    generator.generate_prepared(prepared, args.output/'components')
    with np.load(args.output/'components'/'scaled.npz', allow_pickle=False) as values:
        components = {role: values[role].copy() for role in ('fit', 'target')}
    report = []
    for model in args.models:
        roles, labels = load_roles(args.dataset, model, network.DEVICE, prepared, components)
        for seed in ([args.seed] if args.seed is not None else cfg['models'][model]['seeds']):
            net, score = fit_model(model, roles, labels, cfg['models'][model], seed, device=args.device)
            with np.load(unpack(args.dataset)/'selected_sample.npz', allow_pickle=False) as selected:
                ids, q, y = selected['base_indices'], selected['q'], selected['y']
                np.testing.assert_array_equal(roles['target']['q'][ids], q)
            native_check(args.dataset)
            np.savez_compressed(args.output/f'{model}_{seed}_all.npz', q=roles['target']['q'], logits=score)
            score = score[ids]
            np.savez_compressed(args.output/f'{model}_{seed}.npz', q=q, y=y, logits=score,
                                probabilities=torch.sigmoid(torch.from_numpy(score)).numpy(), predictions=score)
            torch.save(net.state_dict(), args.output/f'{model}_{seed}.pt')
            write(args.output/f'{model}_{seed}_training.json', net.training_history)
            row = dict(dataset=args.dataset, model=model, seed=seed, mode='component_joint', **evaluate(y, score))
            report.append(row)
            print(json.dumps(row), flush=True)
    write(args.output/'metrics.json', report)
