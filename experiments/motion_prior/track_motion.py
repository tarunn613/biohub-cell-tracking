#!/usr/bin/env python3
"""
Motion-aware global tracking — fixes the dense-region ID-swaps / fragmentation that
distance-only linking (LAP, plain motile) can't: a cell being "stolen" by a nearer
stationary neighbour.

Iterative:
  pass 0  links by plain distance (vel = 0)
  pass k  re-links by distance to each cell's MOTION-PREDICTED next position
          (parent_pos + parent_velocity), solved globally with motile.
So a moving cell follows its own trajectory instead of snapping to the nearest blob.

Reads  data/cellpose/<id>/centroids.npz
Writes data/cellpose/<id>/tracks_motion.csv   (+ per-iteration score & fragmentation)
Env:   GATE (15 µm), APPEAR (15), ITERS (4)
"""
import os, sys
import numpy as np
import networkx as nx
import pandas as pd
from scipy.spatial import cKDTree
import motile
from motile.costs import EdgeSelection, Appear, Disappear, NodeSelection
from motile.constraints import MaxParents, MaxChildren
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
sys.path.insert(0, os.path.join(ROOT, "src"))

import baseline as B
import score as S

SCALE = np.array([1.625, 0.40625, 0.40625])
GATE = float(os.environ.get("GATE", "15")); APPEAR = float(os.environ.get("APPEAR", "15"))
ITERS = int(os.environ.get("ITERS", "4")); NODE_REWARD = 1000.0

arg = sys.argv[1] if len(sys.argv) > 1 else "6bba_12665c0e"
ds_id, zpath, gpath, split = B.resolve(arg)
cdir = B.cellpose_dir(ds_id)
d = np.load(f"{cdir}/centroids.npz")
t = d["t"].astype(int)
zyx = np.stack([d["z"], d["y"], d["x"]], 1)          # voxels (for output)
pos = zyx * SCALE                                    # microns (for distances)
N = len(t); T = int(t.max()) + 1
byt = {ti: np.where(t == ti)[0] for ti in range(T)}
gt_nodes, gt_edges = S.load_geff(gpath)


def solve(vel):
    """Global link with edge cost = ||child - (parent + parent_velocity)|| (motion prediction)."""
    G = nx.DiGraph()
    for i in range(N):
        G.add_node(int(i), t=int(t[i]))
    for ti in range(T - 1):
        cur, nb = byt.get(ti, []), byt.get(ti + 1, [])
        if len(cur) == 0 or len(nb) == 0:
            continue
        tree = cKDTree(pos[nb])
        for i in cur:
            pred = pos[i] + vel[i]                    # where this cell "should" go next
            for k in tree.query_ball_point(pos[i], GATE):
                j = int(nb[k])
                G.add_edge(int(i), j, cost=float(np.linalg.norm(pos[j] - pred)))
    s = motile.Solver(motile.TrackGraph(G, frame_attribute="t"))
    s.add_cost(NodeSelection(constant=-NODE_REWARD))
    s.add_cost(EdgeSelection(weight=1.0, attribute="cost"))
    s.add_cost(Appear(constant=APPEAR)); s.add_cost(Disappear(constant=APPEAR))
    s.add_constraint(MaxParents(1)); s.add_constraint(MaxChildren(1))
    s.solve()
    return [tuple(e) for e in s.get_selected_subgraph().edges]


def report(edges, tag):
    pn = [dict(node_id=int(i), t=int(t[i]), z=float(zyx[i, 0]), y=float(zyx[i, 1]), x=float(zyx[i, 2])) for i in range(N)]
    sc = S.score(pn, edges, gt_nodes, gt_edges)
    G = nx.DiGraph(); G.add_nodes_from(range(N)); G.add_edges_from(edges)
    comp = np.array([len(c) for c in nx.weakly_connected_components(G)])
    print(f"  {tag}: lenient={sc['edge_jac_matched']:.3f} TP={sc['TP']} FN={sc['FN']} "
          f"fp_matched={sc['fp_matched']} | tracks={len(comp)} median_len={int(np.median(comp))} "
          f"mean={comp.mean():.1f} max={comp.max()}", flush=True)


print(f"{ds_id}: {N} detections, {T} frames, GATE={GATE} APPEAR={APPEAR} ITERS={ITERS}", flush=True)
vel = np.zeros((N, 3)); edges = None
for it in range(ITERS):
    edges = solve(vel)
    report(edges, f"iter{it}{' (distance-only)' if it == 0 else ' (motion-aware)'}")
    parent = {v: u for u, v in edges}
    vel = np.zeros((N, 3))
    for v, u in parent.items():
        vel[v] = pos[v] - pos[u]                     # each cell's velocity = displacement from its parent

nodes = [dict(node_id=int(i), t=int(t[i]), z=int(round(zyx[i, 0])), y=int(round(zyx[i, 1])), x=int(round(zyx[i, 2]))) for i in range(N)]
rows = B.rows_for(ds_id, nodes, edges)
out = f"{cdir}/tracks_motion.csv"
pd.DataFrame(rows, columns=["dataset", "row_type", "node_id", "t", "z", "y", "x", "source_id", "target_id"]).to_csv(out, index_label="id")
print(f"wrote {out}", flush=True)
