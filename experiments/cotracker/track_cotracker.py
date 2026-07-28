#!/usr/bin/env python3
"""
EXPERIMENTAL — 3D point-tracking with CoTracker (isolated from the main pipeline).

Idea (the user's): track cells by their MOTION in the video, like the eye following a dot.
  - CoTracker (Meta point tracker) predicts each Cellpose detection's NEXT-frame (x,y)
    from the video's motion (run on the XY max-projection).
  - That prediction becomes the LINK COST in motile: edge i->j is cheap if detection j
    sits where CoTracker says cell i is going.  z comes from the real 3D detections.
  - motile solves globally with node-pruning (reward=8) — the fix that made tracking genuine.

Nothing here touches the main pipeline. Output is a SEPARATE csv.
    reads  data/cellpose/<id>/centroids.npz  + image zarr
    writes data/cellpose/<id>/tracks_pointtrack.csv
Env: NFRAMES(0=all) CHUNK(1500) GATE(15 µm) NODE_REWARD(8) APPEAR(15)
Run:  python3 experiments/cotracker/track_cotracker.py 6bba_12665c0e
"""
import os, sys, time
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))                 # repo root
sys.path.insert(0, os.path.join(ROOT, "src"))                 # import project's baseline/score
import numpy as np
import torch
import zarr
import networkx as nx
import pandas as pd
from scipy.spatial import cKDTree
import motile
from motile.costs import EdgeSelection, Appear, Disappear, NodeSelection
from motile.constraints import MaxParents, MaxChildren
import baseline as B
import score as S
from cotracker.predictor import CoTrackerPredictor

SCALE = np.array([1.625, 0.40625, 0.40625])
CHUNK = int(os.environ.get("CHUNK", "1500")); GATE = float(os.environ.get("GATE", "15"))
NODE_REWARD = float(os.environ.get("NODE_REWARD", "8")); APPEAR = float(os.environ.get("APPEAR", "15"))
NF = int(os.environ.get("NFRAMES", "0")); DEV = "mps"

arg = sys.argv[1] if len(sys.argv) > 1 else "6bba_12665c0e"
ds_id, zpath, gpath, split = B.resolve(arg)
d = np.load(os.path.join(B.cellpose_dir(ds_id), "centroids.npz"))
t = d["t"].astype(int); zyx = np.stack([d["z"], d["y"], d["x"]], 1)
if NF:
    keep = t < NF; t, zyx = t[keep], zyx[keep]
N = len(t); T = int(t.max()) + 1
pos_um = zyx * SCALE
byt = {ti: np.where(t == ti)[0] for ti in range(T)}

# ---- build the XY max-projection video (1, T, 3, H, W), normalized to 0..255 ----
img = zarr.open(zpath, mode="r")["0"]
mip = np.stack([np.asarray(img[ti]).max(0) for ti in range(T)]).astype(np.float32)   # (T,H,W)
lo, hi = np.percentile(mip, [1, 99.7]); mip = np.clip((mip - lo) / (hi - lo + 1e-6), 0, 1) * 255.0
video = torch.from_numpy(mip.astype(np.float32)).to(DEV)[None, :, None].repeat(1, 1, 3, 1, 1)   # (1,T,3,H,W)
print(f"{ds_id}: {N} detections, {T} frames, video {tuple(video.shape)}", flush=True)

model = CoTrackerPredictor(checkpoint=os.environ.get("COTRACKER_CKPT", os.path.join(HERE, "checkpoints", "scaled_offline.pth")),
                           offline=True, window_len=60).to(DEV).eval()

# ---- CoTracker next-frame prediction per detection (chunked over query points) ----
pred = np.full((N, 2), np.nan, float)                     # predicted (x,y) at frame t_i+1
t0 = time.time()
for s in range(0, N, CHUNK):
    idx = np.arange(s, min(s + CHUNK, N))
    Q = torch.tensor(np.stack([t[idx], zyx[idx, 2], zyx[idx, 1]], 1)[None],   # (1,n,3) = (t, x, y)
                     dtype=torch.float32, device=DEV)
    with torch.no_grad():
        tr, vis = model(video, queries=Q)                 # tr: (1,T,n,2) in (x,y)
    tr = tr[0].cpu().numpy()
    for k, i in enumerate(idx):
        if t[i] + 1 < T:
            pred[i] = tr[t[i] + 1, k]
    print(f"  cotracker {min(s+CHUNK,N)}/{N}  ({time.time()-t0:.0f}s)", flush=True)

# ---- candidate graph: edge i->j if j (at t_i+1) is near CoTracker's prediction; cost = 3D dist ----
G = nx.DiGraph()
for i in range(N):
    G.add_node(int(i), t=int(t[i]))
for i in range(N):
    if np.isnan(pred[i, 0]):
        continue
    nb = byt.get(t[i] + 1, [])
    if len(nb) == 0:
        continue
    ppt_um = np.array([zyx[i, 0], pred[i, 1], pred[i, 0]]) * SCALE   # predicted (z stays, y, x) -> microns
    tree = cKDTree(pos_um[nb])
    for kk in tree.query_ball_point(ppt_um, GATE):
        j = int(nb[kk])
        G.add_edge(int(i), j, cost=float(np.linalg.norm(pos_um[j] - ppt_um)))
print(f"candidate edges: {G.number_of_edges()}; solving motile...", flush=True)

solver = motile.Solver(motile.TrackGraph(G, frame_attribute="t"))
solver.add_cost(NodeSelection(constant=-NODE_REWARD))
solver.add_cost(EdgeSelection(weight=1.0, attribute="cost"))      # CoTracker-predicted link cost
solver.add_cost(Appear(constant=APPEAR)); solver.add_cost(Disappear(constant=APPEAR))
solver.add_constraint(MaxParents(1)); solver.add_constraint(MaxChildren(1))
solver.solve()
sub = solver.get_selected_subgraph()
nodes = list(sub.nodes); edges = [tuple(e) for e in sub.edges]

# ---- score vs GT (restrict GT to run frames if subset) ----
gtn, gte = S.load_geff(gpath)
if NF:
    gtn = [n for n in gtn if n["t"] < NF]
    keep_ids = {n["node_id"] for n in gtn}
    gte = [(a, b) for a, b in gte if a in keep_ids and b in keep_ids]
pn = [dict(node_id=int(i), t=int(t[i]), z=float(zyx[i, 0]), y=float(zyx[i, 1]), x=float(zyx[i, 2])) for i in nodes]
sc = S.score(pn, edges, gtn, gte)
GG = nx.Graph(); GG.add_nodes_from(nodes); GG.add_edges_from(edges)
comp = np.array([len(c) for c in nx.connected_components(GG)]) if nodes else np.array([0])
print(f"POINTTRACK: kept={len(nodes)} tracks={len(comp)} median_len={int(np.median(comp))} "
      f"| lenient={sc['edge_jac_matched']:.3f} TP={sc['TP']} FN={sc['FN']} fp_m={sc['fp_matched']}", flush=True)

out = os.path.join(B.cellpose_dir(ds_id), "tracks_pointtrack.csv")
allnodes = [dict(node_id=int(i), t=int(t[i]), z=int(round(zyx[i, 0])), y=int(round(zyx[i, 1])), x=int(round(zyx[i, 2]))) for i in nodes]
pd.DataFrame(B.rows_for(ds_id, allnodes, edges),
             columns=["dataset", "row_type", "node_id", "t", "z", "y", "x", "source_id", "target_id"]).to_csv(out, index_label="id")
print(f"wrote {out}", flush=True)
