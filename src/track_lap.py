#!/usr/bin/env python3
"""
Link cached Cellpose 3D detections into tracks with the LAP (Hungarian) linker in
physical microns, and write a submission-format CSV.  Fully 3D — no projection.

Reads   data/cellpose/<id>/centroids.npz   (t,z,y,x full-res voxels)
Writes  data/cellpose/<id>/tracks_submission.csv
Usage:  python3 src/track_lap.py 6bba_12665c0e
"""
import os, sys
import numpy as np
import pandas as pd
import networkx as nx
import baseline as B

arg = sys.argv[1] if len(sys.argv) > 1 else "6bba_12665c0e"
ds_id, zpath, gpath, split = B.resolve(arg)
cdir = B.cellpose_dir(ds_id)
d = np.load(os.path.join(cdir, "centroids.npz"))
t, z, y, x = d["t"], d["z"], d["y"], d["x"]
T = int(t.max()) + 1
frames = [np.stack([z[t == i], y[t == i], x[t == i]], 1) if (t == i).any() else np.zeros((0, 3))
          for i in range(T)]

nodes, edges = B.track(frames)                       # Hungarian per consecutive frame, gated in µm
rows = B.rows_for(ds_id, nodes, edges)
df = pd.DataFrame(rows, columns=["dataset", "row_type", "node_id", "t", "z", "y", "x", "source_id", "target_id"])
out = os.path.join(cdir, "tracks_submission.csv")
df.to_csv(out, index_label="id")

G = nx.DiGraph(); G.add_nodes_from(n["node_id"] for n in nodes); G.add_edges_from(edges)
comp = np.array([len(c) for c in nx.weakly_connected_components(G)])
print(f"{ds_id}: {len(nodes)} nodes, {len(edges)} edges, {len(comp)} tracks "
      f"(mean len {comp.mean():.1f}, max {comp.max()}, {(comp>=10).sum()} tracks >=10 frames)")
print("wrote", out)
