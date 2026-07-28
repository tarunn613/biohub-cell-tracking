#!/usr/bin/env python3
"""
Route B, honest check — train the edge classifier on 70% of GT lineages, then compare
LEARNED-cost motile vs DISTANCE-cost motile on the 30% of lineages the classifier NEVER
saw. Reports fraction of held-out GT links each recovers (no leakage).
    python3 experiments/learned_edge/heldout_eval.py 6bba_12665c0e
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np
import networkx as nx
from scipy.spatial import cKDTree
from sklearn.ensemble import GradientBoostingClassifier
import motile
from motile.costs import EdgeSelection, EdgeDistance, Appear, Disappear, NodeSelection
from motile.constraints import MaxParents, MaxChildren
import baseline as B
import score as S

SCALE = np.array([1.625, 0.40625, 0.40625]); GATE = 15.0
arg = sys.argv[1] if len(sys.argv) > 1 else "6bba_12665c0e"
ds_id, zpath, gpath, split = B.resolve(arg)
cdir = B.cellpose_dir(ds_id)
d = np.load(f"{cdir}/centroids.npz")
t = d["t"].astype(int); zyx = np.stack([d["z"], d["y"], d["x"]], 1); pos = zyx * SCALE
feats = np.load(f"{cdir}/features.npz")["feats"]
N = len(t); T = int(t.max()) + 1
byt = {ti: np.where(t == ti)[0] for ti in range(T)}
gtn, gte = S.load_geff(gpath)
pnodes = [dict(node_id=int(i), t=int(t[i]), z=float(zyx[i, 0]), y=float(zyx[i, 1]), x=float(zyx[i, 2])) for i in range(N)]
p2g = S.match_nodes(pnodes, gtn); g2p = {v: k for k, v in p2g.items()}

def ef(i, j):
    dz, dy, dx = pos[j] - pos[i]; fu, fv = feats[i], feats[j]
    return [np.linalg.norm([dz, dy, dx]), abs(dz), abs(dy), abs(dx),
            abs(fu[0] - fv[0]), fu[0] / (fv[0] + 1), abs(fu[1] - fv[1]), abs(fu[2] - fv[2])]

# split GT lineages 70/30
Ggt = nx.Graph(); Ggt.add_edges_from((int(a), int(b)) for a, b in gte)
lineages = [list(c) for c in nx.connected_components(Ggt)]
rng = np.random.default_rng(0); rng.shuffle(lineages)
k = int(len(lineages) * 0.7)
train_nodes = set().union(*lineages[:k]); test_nodes = set().union(*lineages[k:])
gt_out = {}
for a, b in gte:
    gt_out.setdefault(int(a), []).append(int(b))

# train classifier on TRAIN lineages only
X, yy = [], []
for U, ch in gt_out.items():
    if U not in train_nodes:
        continue
    u = g2p.get(U)
    if u is None:
        continue
    for V in ch:
        v = g2p.get(V)
        if v is None:
            continue
        X.append(ef(u, v)); yy.append(1)
        for w in byt.get(t[u] + 1, []):
            w = int(w)
            if w != v and np.linalg.norm(pos[w] - pos[u]) <= GATE:
                X.append(ef(u, w)); yy.append(0)
clf = GradientBoostingClassifier(random_state=0).fit(np.array(X), np.array(yy))

# candidate edges + learned probabilities
pairs, pf = [], []
for i in range(N):
    for w in byt.get(t[i] + 1, []):
        w = int(w)
        if np.linalg.norm(pos[w] - pos[i]) <= GATE:
            pairs.append((i, w)); pf.append(ef(i, w))
prob = clf.predict_proba(np.array(pf))[:, 1]
learned_cost = {(i, w): -6.0 * np.log(np.clip(pp, 1e-4, 1.0)) for (i, w), pp in zip(pairs, prob)}

def solve(mode):
    G = nx.DiGraph()
    for i in range(N):
        G.add_node(int(i), t=int(t[i]), pos=[float(v) for v in pos[i]])
    for (i, w) in pairs:
        G.add_edge(int(i), int(w), cost=float(learned_cost[(i, w)]))
    s = motile.Solver(motile.TrackGraph(G, frame_attribute="t"))
    s.add_cost(NodeSelection(constant=-8))
    s.add_cost(EdgeSelection(weight=1.0, attribute="cost") if mode == "learned"
               else EdgeDistance(position_attribute="pos", weight=1.0))
    s.add_cost(Appear(constant=15)); s.add_cost(Disappear(constant=15))
    s.add_constraint(MaxParents(1)); s.add_constraint(MaxChildren(1))
    s.solve()
    return set(tuple(e) for e in s.get_selected_subgraph().edges)

def heldout_recall(pred):
    tp = tot = 0
    for U, ch in gt_out.items():
        if U not in test_nodes:
            continue
        u = g2p.get(U)
        for V in ch:
            v = g2p.get(V); tot += 1
            if u is not None and v is not None and (u, v) in pred:
                tp += 1
    return tp, tot

for mode in ("distance", "learned"):
    pred = solve(mode); tp, tot = heldout_recall(pred)
    print(f"  {mode:9s} motile: held-out GT links recovered = {tp}/{tot} = {tp/tot*100:.1f}%", flush=True)
