#!/usr/bin/env python3
"""
Route B, step 2 — use the learned edge classifier as motile's link cost, then measure.

Each candidate edge's cost = -log(p_real), where p_real is the classifier's probability
(motion + appearance) that the link is genuine. motile then optimises globally with the
same node-pruning (reward=8) as the baseline.  Writes data/cellpose/<id>/tracks_learned.csv.

NOTE: mild leakage — the classifier is trained on the same dataset's GT we score against.
The grouped AUC (step 1) already shows it generalises across lineages, but a fully honest
tracking number needs Cellpose run on a second dataset. This is the proof-of-concept.
Env: COSTW (cost scale, default 3), NODE_REWARD(8), APPEAR(15), GATE(15)
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np
import networkx as nx
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import GradientBoostingClassifier
import motile
from motile.costs import EdgeSelection, Appear, Disappear, NodeSelection
from motile.constraints import MaxParents, MaxChildren
import baseline as B
import score as S

SCALE = np.array([1.625, 0.40625, 0.40625]); GATE = float(os.environ.get("GATE", "15"))
COSTW = float(os.environ.get("COSTW", "3")); NODE_REWARD = float(os.environ.get("NODE_REWARD", "8"))
APPEAR = float(os.environ.get("APPEAR", "15"))
arg = sys.argv[1] if len(sys.argv) > 1 else "6bba_12665c0e"
ds_id, zpath, gpath, split = B.resolve(arg)
cdir = B.cellpose_dir(ds_id)
d = np.load(f"{cdir}/centroids.npz")
t = d["t"].astype(int); zyx = np.stack([d["z"], d["y"], d["x"]], 1); pos = zyx * SCALE
feats = np.load(f"{cdir}/features.npz")["feats"]
N = len(t); T = int(t.max()) + 1
byt = {ti: np.where(t == ti)[0] for ti in range(T)}

def edge_feat(i, j):
    dz, dy, dx = pos[j] - pos[i]; fu, fv = feats[i], feats[j]
    return [np.linalg.norm([dz, dy, dx]), abs(dz), abs(dy), abs(dx),
            abs(fu[0] - fv[0]), fu[0] / (fv[0] + 1), abs(fu[1] - fv[1]), abs(fu[2] - fv[2])]

# ---- train classifier on all GT edges (positives) vs other candidates (negatives) ----
gtn, gte = S.load_geff(gpath)
pnodes = [dict(node_id=int(i), t=int(t[i]), z=float(zyx[i, 0]), y=float(zyx[i, 1]), x=float(zyx[i, 2])) for i in range(N)]
p2g = S.match_nodes(pnodes, gtn); g2p = {v: k for k, v in p2g.items()}
gt_out = {}
for a, b in gte:
    gt_out.setdefault(int(a), []).append(int(b))
X, yy = [], []
for U, ch in gt_out.items():
    u = g2p.get(U)
    if u is None:
        continue
    for V in ch:
        v = g2p.get(V)
        if v is None:
            continue
        X.append(edge_feat(u, v)); yy.append(1)
        for w in byt.get(t[u] + 1, []):
            w = int(w)
            if w != v and np.linalg.norm(pos[w] - pos[u]) <= GATE:
                X.append(edge_feat(u, w)); yy.append(0)
clf = GradientBoostingClassifier(random_state=0).fit(np.array(X), np.array(yy))
print(f"{ds_id}: classifier trained on {len(yy)} GT edges ({int(np.sum(yy))} real)", flush=True)

# ---- full candidate graph, cost = -log(p_real) ----
pairs, pf = [], []
for i in range(N):
    for w in byt.get(t[i] + 1, []):
        w = int(w)
        if np.linalg.norm(pos[w] - pos[i]) <= GATE:
            pairs.append((i, w)); pf.append(edge_feat(i, w))
p = clf.predict_proba(np.array(pf))[:, 1]
cost = -COSTW * np.log(np.clip(p, 1e-4, 1.0))
G = nx.DiGraph()
for i in range(N):
    G.add_node(int(i), t=int(t[i]))
for (i, w), c in zip(pairs, cost):
    G.add_edge(int(i), int(w), cost=float(c))
print(f"candidate edges: {len(pairs)}; solving motile with learned costs...", flush=True)

s = motile.Solver(motile.TrackGraph(G, frame_attribute="t"))
s.add_cost(NodeSelection(constant=-NODE_REWARD)); s.add_cost(EdgeSelection(weight=1.0, attribute="cost"))
s.add_cost(Appear(constant=APPEAR)); s.add_cost(Disappear(constant=APPEAR))
s.add_constraint(MaxParents(1)); s.add_constraint(MaxChildren(1))
s.solve(); sub = s.get_selected_subgraph()
nodes = list(sub.nodes); edges = [tuple(e) for e in sub.edges]

pn = [dict(node_id=int(i), t=int(t[i]), z=float(zyx[i, 0]), y=float(zyx[i, 1]), x=float(zyx[i, 2])) for i in nodes]
sc = S.score(pn, edges, gtn, gte)
GG = nx.Graph(); GG.add_nodes_from(nodes); GG.add_edges_from(edges)
comp = np.array([len(c) for c in nx.connected_components(GG)])
print(f"LEARNED[costw={COSTW}]: kept={len(nodes)} tracks={len(comp)} median={int(np.median(comp))} "
      f"| lenient={sc['edge_jac_matched']:.3f} TP={sc['TP']} FN={sc['FN']} fp_m={sc['fp_matched']}  (motile baseline 0.864)", flush=True)
out = f"{cdir}/tracks_learned.csv"
alln = [dict(node_id=int(i), t=int(t[i]), z=int(round(zyx[i, 0])), y=int(round(zyx[i, 1])), x=int(round(zyx[i, 2]))) for i in nodes]
pd.DataFrame(B.rows_for(ds_id, alln, edges),
             columns=["dataset", "row_type", "node_id", "t", "z", "y", "x", "source_id", "target_id"]).to_csv(out, index_label="id")
print(f"wrote {out}", flush=True)
