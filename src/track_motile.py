#!/usr/bin/env python3
"""
Global tracking with motile (ILP): link cached Cellpose detections into a lineage with
gap-closing (t->t+1 AND t->t+2 candidate edges) and divisions (MaxChildren=2), solved
globally, then write a submission CSV and score vs GT.

Reads  data/cellpose/<id>/centroids.npz
Writes data/cellpose/<id>/tracks_motile.csv
Env:   GATE1 (15), GATE2 (18) µm ; APPEAR (15) ; NODE_REWARD (1000, ~forces all dets kept) ;
       NFRAMES (0=all, else first N frames for a quick test)
Usage: python3 src/track_motile.py 6bba_12665c0e
"""
import os, sys
import numpy as np
import networkx as nx
import pandas as pd
from scipy.spatial import cKDTree
import motile
from motile.costs import EdgeDistance, Appear, Disappear, NodeSelection, Split
from motile.constraints import MaxParents, MaxChildren
import baseline as B
import score as S

SCALE = np.array([1.625, 0.40625, 0.40625])
GATE1 = float(os.environ.get("GATE1", "15")); GATE2 = float(os.environ.get("GATE2", "0"))  # gap edges off (naive gap-closing swaps IDs)
APPEAR = float(os.environ.get("APPEAR", "15"))
NODE_REWARD = float(os.environ.get("NODE_REWARD", "8"))    # low reward => motile PRUNES over-detection (doublets/noise)
DIVCOST = float(os.environ.get("DIVCOST", "25")); MAXCHILD = int(os.environ.get("MAXCHILD", "1"))  # 1 = clean continuity (no divisions)
NF = int(os.environ.get("NFRAMES", "0"))

arg = sys.argv[1] if len(sys.argv) > 1 else "6bba_12665c0e"
ds_id, zpath, gpath, split = B.resolve(arg)
cdir = B.cellpose_dir(ds_id)
d = np.load(os.path.join(cdir, "centroids.npz"))
t, z, y, x = d["t"].astype(int), d["z"], d["y"], d["x"]
if NF:
    keep = t < NF; t, z, y, x = t[keep], z[keep], y[keep], x[keep]
pos = np.stack([z, y, x], 1) * SCALE                      # microns for distances
N = len(t); T = int(t.max()) + 1
byt = {ti: np.where(t == ti)[0] for ti in range(T)}

# candidate graph
G = nx.DiGraph()
for i in range(N):
    G.add_node(int(i), t=int(t[i]), pos=[float(v) for v in pos[i]])
ne = 0
for ti in range(T):
    cur = byt.get(ti, [])
    if len(cur) == 0:
        continue
    for dt, gate in ([(1, GATE1)] + ([(2, GATE2)] if GATE2 > 0 else [])):   # dt=2 => optional gap-closing
        nb = byt.get(ti + dt, [])
        if len(nb) == 0:
            continue
        tree = cKDTree(pos[nb])
        for i in cur:
            for k in tree.query_ball_point(pos[i], gate):
                G.add_edge(int(i), int(nb[k])); ne += 1
print(f"{ds_id}: {N} nodes, {ne} candidate edges, {T} frames -> solving ILP...", flush=True)

tg = motile.TrackGraph(G, frame_attribute="t")
solver = motile.Solver(tg)
solver.add_cost(NodeSelection(constant=-NODE_REWARD))     # strong reward => keep ~all detections
solver.add_cost(EdgeDistance(position_attribute="pos", weight=1.0))   # cheaper = shorter links
solver.add_cost(Appear(constant=APPEAR))
solver.add_cost(Disappear(constant=APPEAR))
if MAXCHILD >= 2:
    solver.add_cost(Split(constant=DIVCOST))              # penalize divisions (GT has very few)
solver.add_constraint(MaxParents(1))
solver.add_constraint(MaxChildren(MAXCHILD))              # 2 => divisions allowed, 1 => none
solver.solve()

sub = solver.get_selected_subgraph()
sel_nodes = list(sub.nodes)
sel_edges = [tuple(e) for e in sub.edges]
print(f"solved: {len(sel_nodes)} nodes, {len(sel_edges)} edges selected", flush=True)

rows = []
for i in sel_nodes:
    rows.append(dict(dataset=ds_id, row_type="node", node_id=int(i), t=int(t[i]),
                     z=int(round(z[i])), y=int(round(y[i])), x=int(round(x[i])), source_id=-1, target_id=-1))
for u, v in sel_edges:
    rows.append(dict(dataset=ds_id, row_type="edge", node_id=-1, t=-1, z=-1, y=-1, x=-1,
                     source_id=int(u), target_id=int(v)))
df = pd.DataFrame(rows, columns=["dataset", "row_type", "node_id", "t", "z", "y", "x", "source_id", "target_id"])
out = os.path.join(cdir, "tracks_motile.csv")
df.to_csv(out, index_label="id")

# score vs GT — only train sets have a .geff; test/submission sets don't
from collections import Counter
_src = Counter(u for u, v in sel_edges)
ndiv = sum(1 for c in _src.values() if c >= 2)
if os.path.exists(gpath):
    gt_nodes, gt_edges = S.load_geff(gpath)
    if NF:
        gt_nodes = [n for n in gt_nodes if n["t"] < NF]
        ids = {n["node_id"] for n in gt_nodes}
        gt_edges = [(a, b) for a, b in gt_edges if a in ids and b in ids]
    pn = [dict(node_id=int(i), t=int(t[i]), z=float(z[i]), y=float(y[i]), x=float(x[i])) for i in sel_nodes]
    pe = [(int(u), int(v)) for u, v in sel_edges]
    s = S.score(pn, pe, gt_nodes, gt_edges)
    print(f"MOTILE[child={MAXCHILD} divcost={DIVCOST:g} appear={APPEAR:g} gate={GATE1:g}/{GATE2:g}]  "
          f"lenient={s['edge_jac_matched']:.3f}  harsh={s['edge_jac_all']:.3f}  "
          f"TP={s['TP']} FN={s['FN']} fp_matched={s['fp_matched']}  "
          f"div pred={ndiv} (GT {s['gt_div']}, TP={s['div_TP']})  -> {out}", flush=True)
else:
    print(f"MOTILE[child={MAXCHILD} appear={APPEAR:g} gate={GATE1:g}/{GATE2:g}]  no GT (test set)  "
          f"nodes={len(sel_nodes)} edges={len(sel_edges)} div_pred={ndiv}  -> {out}", flush=True)
