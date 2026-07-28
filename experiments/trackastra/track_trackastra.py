#!/usr/bin/env python3
"""
Link cached Cellpose detections into a lineage graph with Trackastra (learned, MPS),
and write a submission-format CSV.

Reads   data/cellpose/<id>/masks.npy   (+ the image zarr, downsampled to match)
Writes  data/cellpose/<id>/tracks_submission.csv
        columns: id,dataset,row_type,node_id,t,z,y,x,source_id,target_id  (full-res voxels)

Usage:  python3 experiments/trackastra/track_trackastra.py 6bba_12665c0e
Env:    MODEL (default general_2d), MODE (greedy|greedy_nodiv|ilp, default greedy),
        NFRAMES (limit #frames for a quick test), DEVICE (default mps)
"""
import os, sys, json
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
sys.path.insert(0, os.path.join(ROOT, "src"))                                        # baseline / score

import numpy as np
import zarr
import pandas as pd
import networkx as nx
from trackastra.model import Trackastra
import baseline as B

MODEL  = os.environ.get("MODEL", "general_2d")
MODE   = os.environ.get("MODE", "greedy")
DEVICE = os.environ.get("DEVICE", "mps")
NF     = int(os.environ.get("NFRAMES", "0"))

arg = sys.argv[1] if len(sys.argv) > 1 else "6bba_12665c0e"
ds_id, zpath, gpath, split = B.resolve(arg)
cdir = B.cellpose_dir(ds_id)
masks = np.load(os.path.join(cdir, "masks.npy"))                 # (T, Z, Y//DS, X//DS)
DS = json.load(open(os.path.join(cdir, "meta.json")))["ds"]
img = zarr.open(zpath, mode="r")["0"]
T = masks.shape[0]
if NF:
    T = min(T, NF); masks = masks[:T]
imgs = np.stack([np.asarray(img[t])[:, ::DS, ::DS] for t in range(T)])   # (T, Z, Y//DS, X//DS)
print(f"{ds_id}: imgs {imgs.shape}  masks {masks.shape}  DS={DS}  model={MODEL} mode={MODE} device={DEVICE}", flush=True)

from pathlib import Path
if os.path.isdir(MODEL):
    model = Trackastra.from_folder(Path(MODEL), device=DEVICE)
else:
    model = Trackastra.from_pretrained(MODEL, device=DEVICE)
# Max distance is important! Otherwise ILP connects identical-looking cells across the image
# max_distance=15 in downsampled space corresponds to 30 pixels in full-res space.
graph, tracked = model.track(imgs, masks, mode=MODE, max_distance=15)
print(f"graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges", flush=True)
if graph.number_of_nodes() > 0:
    n0 = next(iter(graph.nodes))
    print("sample node attrs:", {k: graph.nodes[n0][k] for k in graph.nodes[n0]}, flush=True)
else:
    print("graph has no nodes, exiting cleanly", flush=True)

# --- graph -> submission rows (coords back to FULL-RES voxels) ---
rows = []
for nid, att in graph.nodes(data=True):
    t = int(att.get("time"))
    c = np.asarray(att.get("coords"), float)           # (z, y, x) in downsampled space
    z, y, x = c[0], c[1] * DS, c[2] * DS
    rows.append(dict(dataset=ds_id, row_type="node", node_id=int(nid), t=t,
                     z=int(round(z)), y=int(round(y)), x=int(round(x)), source_id=-1, target_id=-1))
for u, v in graph.edges():
    rows.append(dict(dataset=ds_id, row_type="edge", node_id=-1, t=-1, z=-1, y=-1, x=-1,
                     source_id=int(u), target_id=int(v)))
df = pd.DataFrame(rows, columns=["dataset", "row_type", "node_id", "t", "z", "y", "x", "source_id", "target_id"])
out = os.path.join(cdir, "tracks_submission.csv")
df.to_csv(out, index_label="id")

comp = [len(c) for c in nx.weakly_connected_components(graph)]
ndiv = sum(1 for n in graph.nodes if graph.out_degree(n) >= 2)
print(f"tracks={len(comp)}  mean_len={np.mean(comp):.1f}  max={max(comp)}  divisions={ndiv}", flush=True)
print(f"wrote {len(df)} rows -> {out}", flush=True)
