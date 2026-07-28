#!/usr/bin/env python3
"""
Open one (T,Z,Y,X) OME-Zarr volume in napari, with the ground-truth GEFF
cells as a Points layer AND the lineages as a Tracks layer (cells coloured by
track, with division branches), all scaled to physical microns.

Run this in your OWN terminal (napari needs a desktop GUI), using whichever
Python has napari installed:
    python3 tools/view_napari.py                         # default dataset, train split
    python3 tools/view_napari.py 44b6_551a5dba
    python3 tools/view_napari.py data/train/44b6_0113de3b.zarr
    SPLIT=test python3 tools/view_napari.py 44b6_0113de3b   # test volume (no GT)

Needs: napari, zarr>=3, numpy   (pip install "napari[all]" "zarr>=3" numpy)
"""
import os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root
sys.path.insert(0, os.path.join(ROOT, "src"))                        # project modules
from collections import defaultdict
import numpy as np

try:
    import napari
except ImportError:
    sys.exit("napari is not installed in THIS Python (" + sys.executable + ").\n"
             'Install it here with:  python3 -m pip install "napari[all]"\n'
             "or run this script with the Python that has napari.")
import zarr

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

SCALE = (1.0, 1.625, 0.40625, 0.40625)            # T, Z, Y, X  (microns; fixes Z anisotropy)
img = zarr.open(zpath, mode="r")["0"]             # lazy (T,Z,Y,X) — napari reads slices on demand
print(f"{DS}: image {img.shape} {img.dtype}")

viewer = napari.Viewer()
viewer.add_image(img, name=f"{DS} (nuclei)", scale=SCALE,
                 contrast_limits=[15, 1500], colormap="gray")

if os.path.isdir(gpath):
    g = lambda p: np.asarray(zarr.open(os.path.join(gpath, p), mode="r"))
    ids = g("nodes/ids").astype(np.int64)
    t, z, y, x = (g(f"nodes/props/{k}/values") for k in ("t", "z", "y", "x"))
    pts = np.stack([t, z, y, x], axis=1).astype(float)
    viewer.add_points(pts, name="GT nodes", size=6, face_color="yellow",
                      border_color="yellow", opacity=0.9, scale=SCALE)

    # ---- build napari Tracks (split lineages into non-branching tracklets) ----
    try:
        edges = g("edges/ids").astype(np.int64)            # (E, 2): parent -> child
        pos = {int(i): (int(tt), float(zz), float(yy), float(xx))
               for i, tt, zz, yy, xx in zip(ids, t, z, y, x)}
        children, parents = defaultdict(list), defaultdict(list)
        for s, d in edges:
            children[int(s)].append(int(d)); parents[int(d)].append(int(s))

        track_of, tid = {}, 0
        for nid in (int(i) for i in ids):
            starts = (len(parents[nid]) != 1) or (len(children[parents[nid][0]]) != 1)
            if starts and nid not in track_of:
                cur, tid = nid, tid + 1
                while True:
                    track_of[cur] = tid
                    ch = children[cur]
                    if len(ch) == 1 and len(parents[ch[0]]) == 1:
                        cur = ch[0]
                    else:
                        break

        graph = {}
        for nid in (int(i) for i in ids):
            for c in children[nid]:
                if track_of[c] != track_of[nid]:
                    graph.setdefault(track_of[c], [])
                    if track_of[nid] not in graph[track_of[c]]:
                        graph[track_of[c]].append(track_of[nid])

        tracks = np.array([[track_of[int(i)], tt, zz, yy, xx]
                           for i, (tt, zz, yy, xx) in ((i, pos[int(i)]) for i in ids)], float)
        order = np.lexsort((tracks[:, 1], tracks[:, 0]))   # sort by track, then time
        viewer.add_tracks(tracks[order], graph=graph, name="GT lineages",
                          scale=SCALE, tail_length=15, head_length=3)
        print(f"{DS}: {len(ids)} nodes, {len(edges)} edges, "
              f"{tid} tracklets, {len(graph)} division branches")
    except Exception as e:
        print("(tracks layer skipped:", e, ")")

napari.run()
