#!/usr/bin/env python3
"""
Overlaid 3D comparison of two tracking results in ONE napari window:
  motile (RED) vs CoTracker (GREEN) lineages, over the nuclei volume, GT in yellow.
With additive blending: where the two AGREE the red+green paths overlap (yellow-ish);
where they DIFFER you see a red trajectory peel away from a green one.

RUN IN YOUR OWN TERMINAL (napari needs a GUI):
    python3 tools/view_compare_napari.py 6bba_12665c0e
Env: LEFT / RIGHT (csv paths, default motile vs cotracker), SPLIT
"""
import os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root
sys.path.insert(0, os.path.join(ROOT, "src"))                        # project modules
import numpy as np

try:
    import napari
except ImportError:
    sys.exit('napari not installed in this Python. Install: pip install "napari[all]"')
import zarr
import pandas as pd
import networkx as nx

SPLIT = os.environ.get("SPLIT", "train")
arg = sys.argv[1] if len(sys.argv) > 1 else "6bba_12665c0e"
if os.sep in arg or arg.endswith(".zarr"):
    zpath = os.path.abspath(arg.rstrip(os.sep))
    if not zpath.endswith(".zarr"):
        zpath += ".zarr"
    DS = os.path.basename(zpath)[:-len(".zarr")]; gpath = zpath[:-len(".zarr")] + ".geff"
    SPLIT = os.path.basename(os.path.dirname(zpath)) or SPLIT
else:
    DS = arg; zpath = os.path.join(ROOT, "data", SPLIT, f"{DS}.zarr"); gpath = os.path.join(ROOT, "data", SPLIT, f"{DS}.geff")
if not os.path.isdir(zpath):
    sys.exit(f"Zarr store not found: {zpath}")

cdir = os.path.join(ROOT, "data", "cellpose", DS)
LEFT = os.environ.get("LEFT", os.path.join(cdir, "tracks_motile.csv"))
RIGHT = os.environ.get("RIGHT", os.path.join(cdir, "tracks_pointtrack.csv"))
SCALE = (1.0, 1.625, 0.40625, 0.40625)


def tracks_from_csv(csv):
    df = pd.read_csv(csv); nd = df[df.row_type == "node"]; ed = df[df.row_type == "edge"]
    pos = {int(r.node_id): (int(r.t), float(r.z), float(r.y), float(r.x)) for r in nd.itertuples()}
    G = nx.Graph(); G.add_nodes_from(pos)
    G.add_edges_from((int(r.source_id), int(r.target_id)) for r in ed.itertuples())
    tid = {}
    for k, comp in enumerate(nx.connected_components(G), start=1):
        for n in comp:
            tid[n] = k
    data = np.array([[tid[i], *pos[i]] for i in pos], float)     # [track_id, t, z, y, x]
    return data[np.lexsort((data[:, 1], data[:, 0]))], len(set(tid.values()))


img = zarr.open(zpath, mode="r")["0"]
viewer = napari.Viewer(ndisplay=3)
viewer.add_image(img, name=f"{DS} nuclei", scale=SCALE, contrast_limits=[15, 1500], colormap="gray", rendering="mip")

for csv, name, cmap in [(LEFT, "motile (red)", "red"), (RIGHT, "CoTracker (green)", "green")]:
    data, ntr = tracks_from_csv(csv)
    viewer.add_tracks(data, name=name, scale=SCALE, colormap=cmap, tail_length=25, tail_width=2, blending="additive")
    print(f"{name}: {len(data)} nodes, {ntr} tracks  <- {os.path.basename(csv)}")

if os.path.isdir(gpath):
    g = lambda p: np.asarray(zarr.open(os.path.join(gpath, p), mode="r"))
    gt = np.stack([g("nodes/props/t/values"), g("nodes/props/z/values"),
                   g("nodes/props/y/values"), g("nodes/props/x/values")], axis=1).astype(float)
    viewer.add_points(gt, name="GT nodes", size=8, face_color="yellow", border_color="yellow", opacity=0.9, scale=SCALE)

napari.run()
