#!/usr/bin/env python3
"""
Open OUR predicted 3D tracking result in napari: the (T,Z,Y,X) nuclei volume plus the
Cellpose+motile lineages as a **Tracks layer** (rotatable 3D, coloured per track),
the detections as points, and the ground-truth nodes (yellow) for comparison — all
scaled to physical microns so the Z anisotropy is correct.

RUN IN YOUR OWN TERMINAL (napari needs a desktop GUI):
    python3 tools/view_tracks_napari.py 6bba_12665c0e
    CSV=data/cellpose/6bba_12665c0e/tracks_motile.csv python3 tools/view_tracks_napari.py 6bba_12665c0e

Controls: the 3D/2D toggle is the little cube icon (bottom-left); drag to rotate,
scroll the time slider to play. Needs: napari, zarr>=3, numpy, pandas, networkx.
"""
import os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root
sys.path.insert(0, os.path.join(ROOT, "src"))                        # project modules
import numpy as np

try:
    import napari
except ImportError:
    sys.exit("napari is not installed in THIS Python (" + sys.executable + ").\n"
             'Install it here with:  python3 -m pip install "napari[all]"')
import zarr
import pandas as pd
import networkx as nx

SPLIT = os.environ.get("SPLIT", "train")
arg = sys.argv[1] if len(sys.argv) > 1 else "6bba_12665c0e"
if os.sep in arg or arg.endswith(".zarr"):
    zpath = os.path.abspath(arg.rstrip(os.sep))
    if not zpath.endswith(".zarr"):
        zpath += ".zarr"
    DS = os.path.basename(zpath)[:-len(".zarr")]
    gpath = zpath[:-len(".zarr")] + ".geff"
    SPLIT = os.path.basename(os.path.dirname(zpath)) or SPLIT
else:
    DS = arg
    zpath = os.path.join(ROOT, "data", SPLIT, f"{DS}.zarr")
    gpath = os.path.join(ROOT, "data", SPLIT, f"{DS}.geff")
if not os.path.isdir(zpath):
    sys.exit(f"Zarr store not found: {zpath}")

CSV = os.environ.get("CSV", os.path.join(ROOT, "data", "cellpose", DS, "tracks_motile.csv"))
if not os.path.isfile(CSV):
    sys.exit(f"tracks CSV not found: {CSV}\nRun track_motile.py first.")
SCALE = (1.0, 1.625, 0.40625, 0.40625)                 # T, Z, Y, X microns (fixes Z anisotropy)

img = zarr.open(zpath, mode="r")["0"]                  # lazy (T,Z,Y,X)
print(f"{DS}: image {img.shape}; tracks from {CSV}")

viewer = napari.Viewer(ndisplay=3)                     # start in 3D
viewer.add_image(img, name=f"{DS} nuclei", scale=SCALE,
                 contrast_limits=[15, 1500], colormap="gray", rendering="mip")

# ---- our predicted lineages -> napari Tracks ----
df = pd.read_csv(CSV)
nd = df[df.row_type == "node"]; ed = df[df.row_type == "edge"]
pos = {int(r.node_id): (int(r.t), float(r.z), float(r.y), float(r.x)) for r in nd.itertuples()}
G = nx.Graph(); G.add_nodes_from(pos)
G.add_edges_from((int(r.source_id), int(r.target_id)) for r in ed.itertuples())
tid = {}
for k, comp in enumerate(nx.connected_components(G), start=1):   # each chain = one track (no divisions)
    for n in comp:
        tid[n] = k
tracks = np.array([[tid[i], *pos[i]] for i in pos], float)       # [track_id, t, z, y, x]
tracks = tracks[np.lexsort((tracks[:, 1], tracks[:, 0]))]        # sort by track, then time
viewer.add_tracks(tracks, name=f"{DS} predicted lineages", scale=SCALE, tail_length=25, head_length=5)
viewer.add_points(np.array([pos[i] for i in pos], float), name="detections",
                  size=4, face_color="cyan", opacity=0.5, scale=SCALE)
print(f"{DS}: {len(pos)} detections, {G.number_of_edges()} links, {len(set(tid.values()))} tracks")

# ---- WHOLE-CELL SHAPES: relabel Cellpose masks by track id (tracked 3D segmentation) ----
import json
cdir = os.path.join(ROOT, "data", "cellpose", DS)
mpath = os.path.join(cdir, "masks.npy")
if os.path.isfile(mpath):
    from collections import defaultdict
    masks = np.load(mpath)                                   # (T,Z,Yds,Xds) per-frame Cellpose labels
    dd = int(json.load(open(os.path.join(cdir, "meta.json")))["ds"])
    tarr = np.load(os.path.join(cdir, "centroids.npz"))["t"].astype(int)
    frame_nodes = defaultdict(list)
    for gi in range(len(tarr)):                              # detections were appended in Cellpose-label order
        frame_nodes[int(tarr[gi])].append(gi)
    relabeled = np.zeros_like(masks)
    for tt, idxs in frame_nodes.items():
        lut = np.zeros(len(idxs) + 1, np.int32)             # cellpose label -> track id (0 = pruned)
        for lab0, gi in enumerate(idxs):
            lut[lab0 + 1] = tid.get(gi, 0)
        mm = masks[tt]
        if int(mm.max()) < len(lut):
            relabeled[tt] = lut[mm]
    mask_scale = (1.0, 1.625, 0.40625 * dd, 0.40625 * dd)   # masks are XY/DS -> larger voxels
    # napari's `contour` is 2D-only; precompute per-frame boundary voxels so outlines show in 3D too
    outline = np.zeros_like(relabeled)
    for tt in range(relabeled.shape[0]):
        vol = relabeled[tt]
        b = np.zeros(vol.shape, bool)
        for ax in range(3):                                 # a voxel is boundary if a neighbour has a different label
            ch = np.diff(vol, axis=ax) != 0
            lo = [slice(None)] * 3; hi = [slice(None)] * 3
            lo[ax] = slice(0, -1); hi[ax] = slice(1, None)
            b[tuple(lo)] |= ch; b[tuple(hi)] |= ch
        outline[tt] = np.where(b & (vol > 0), vol, 0)       # keep only labelled rim voxels
    viewer.add_labels(outline, name="tracked cell outlines", scale=mask_scale, opacity=0.9)
    print(f"{DS}: added tracked cell OUTLINES (3D boundary shells); centroids are the cyan points")

# ---- ground truth nodes for comparison ----
if os.path.isdir(gpath):
    g = lambda p: np.asarray(zarr.open(os.path.join(gpath, p), mode="r"))
    gt = np.stack([g("nodes/props/t/values"), g("nodes/props/z/values"),
                   g("nodes/props/y/values"), g("nodes/props/x/values")], axis=1).astype(float)
    viewer.add_points(gt, name="GT nodes", size=8, face_color="yellow",
                      border_color="yellow", opacity=0.9, scale=SCALE)

napari.run()
