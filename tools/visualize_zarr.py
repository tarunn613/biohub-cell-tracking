#!/usr/bin/env python3
"""
Visualize one (T,Z,Y,X) OME-Zarr volume from the biohub cell-tracking competition,
with optional ground-truth GEFF nodes overlaid.

Usage (accepts either a bare dataset id OR a path to a .zarr store):
    python3 tools/visualize_zarr.py                              # default dataset, train split
    python3 tools/visualize_zarr.py 44b6_551a5dba                # by dataset id (-> data/train/<id>.zarr)
    python3 tools/visualize_zarr.py data/train/44b6_551a5dba.zarr   # by explicit path
    SPLIT=test python3 tools/visualize_zarr.py 44b6_0113de3b     # test split (no GT overlay)

Saves a PNG to outputs/<id>_<split>_viz.png
Requires: zarr>=3, numpy, matplotlib  (pip install "zarr>=3" numpy matplotlib)
"""
import os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root
sys.path.insert(0, os.path.join(ROOT, "src"))                        # project modules
os.makedirs(os.path.join(ROOT, "outputs"), exist_ok=True)              # renders land here
import numpy as np
import zarr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SPLIT = os.environ.get("SPLIT", "train")
arg = sys.argv[1] if len(sys.argv) > 1 else "6bba_12665c0e"

# Accept either a bare dataset id ("6bba_12665c0e") or a path ("data/train/6bba_12665c0e.zarr")
if os.sep in arg or arg.endswith(".zarr"):
    zpath = os.path.abspath(arg.rstrip(os.sep))
    if not zpath.endswith(".zarr"):
        zpath += ".zarr"
    DS = os.path.basename(zpath)[:-len(".zarr")]
    gpath = zpath[:-len(".zarr")] + ".geff"
    SPLIT = os.path.basename(os.path.dirname(zpath)) or SPLIT   # infer split from parent folder
else:
    DS = arg
    zpath = os.path.join(ROOT, "data", SPLIT, f"{DS}.zarr")
    gpath = os.path.join(ROOT, "data", SPLIT, f"{DS}.geff")

if not os.path.isdir(zpath):
    sys.exit(f"Zarr store not found: {zpath}\n"
             f"Pass a dataset id (e.g. 6bba_12665c0e) or a path to a .zarr directory.")
img = zarr.open(zpath, mode="r")["0"]            # (T, Z, Y, X)
T, Z, Y, X = img.shape
print(f"{DS}: image {img.shape} {img.dtype}")

# ---- ground-truth nodes (if present) ----
nodes = None
if os.path.isdir(gpath):
    g = lambda p: np.asarray(zarr.open(os.path.join(gpath, p), mode="r"))
    nt, nz, ny, nx = (g(f"nodes/props/{k}/values") for k in ("t", "z", "y", "x"))
    nodes = dict(t=nt, z=nz, y=ny, x=nx)
    print(f"{DS}: {len(nt)} GT nodes, t range {int(nt.min())}-{int(nt.max())}")

def contrast(a):
    lo, hi = np.percentile(a, [1, 99.7])
    return dict(vmin=lo, vmax=max(hi, lo + 1), cmap="gray")

tps = [0, T // 3, 2 * T // 3, T - 1]              # four timepoints across the movie
fig, ax = plt.subplots(2, 4, figsize=(16, 8))

# Row 1: XY max-intensity projection (over Z) at four timepoints, GT nodes overlaid
for j, t in enumerate(tps):
    vol = np.asarray(img[t])                      # (Z, Y, X)
    mip = vol.max(0)                              # (Y, X)
    a = ax[0, j]
    a.imshow(mip, **contrast(mip))
    n_here = 0
    if nodes is not None:
        m = nodes["t"] == t
        n_here = int(m.sum())
        a.scatter(nodes["x"][m], nodes["y"][m], s=14, facecolors="none",
                  edgecolors="yellow", linewidths=0.8)
    a.set_title(f"t={t}   (Z-MIP)" + (f"  ·  {n_here} GT nodes" if nodes is not None else ""))
    a.set_xticks([]); a.set_yticks([])

# Row 2: three orthogonal projections at t=0 + #nodes-over-time
vol0 = np.asarray(img[0])
asp = 1.625 / 0.40625                              # Z:XY voxel anisotropy (~4x)
ax[1, 0].imshow(vol0.max(0), **contrast(vol0.max(0)));        ax[1, 0].set_title("XY (max over Z), t=0")
ax[1, 1].imshow(vol0.max(1), aspect=asp, **contrast(vol0.max(1))); ax[1, 1].set_title("XZ (max over Y) — depth")
ax[1, 2].imshow(vol0.max(2), aspect=asp, **contrast(vol0.max(2))); ax[1, 2].set_title("YZ (max over X) — depth")
for k in range(3):
    ax[1, k].set_xticks([]); ax[1, k].set_yticks([])

a = ax[1, 3]
if nodes is not None:
    counts = np.bincount(nodes["t"].astype(int), minlength=T)
    a.plot(range(T), counts, lw=1.6)
    a.set_xlabel("timepoint"); a.set_ylabel("# GT nodes"); a.set_title("GT nodes over time")
    a.grid(alpha=0.3)
else:
    a.axis("off")

fig.suptitle(f"{SPLIT}/{DS}  —  (T,Z,Y,X) = {img.shape}", fontsize=13)
fig.tight_layout()
out = os.path.join(ROOT, "outputs", f"{DS}_{SPLIT}_viz.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=110, bbox_inches="tight")
print("saved:", out)
