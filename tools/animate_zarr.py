#!/usr/bin/env python3
"""
Render one (T,Z,Y,X) OME-Zarr volume as an animated GIF that scrubs through all
timepoints (XY max-intensity projection), with ground-truth GEFF nodes overlaid.

Usage (accepts a bare dataset id OR a path to a .zarr store):
    python3 tools/animate_zarr.py                              # default dataset, train split
    python3 tools/animate_zarr.py 44b6_551a5dba
    python3 tools/animate_zarr.py data/train/44b6_551a5dba.zarr
    SPLIT=test python3 tools/animate_zarr.py 44b6_0113de3b     # test split (no GT overlay)

Env knobs:  FPS (default 12), SCALE (upscale factor, default 2)
Saves to outputs/<id>_<split>.gif
Requires: zarr>=3, numpy, pillow
"""
import os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root
sys.path.insert(0, os.path.join(ROOT, "src"))                        # project modules
os.makedirs(os.path.join(ROOT, "outputs"), exist_ok=True)              # renders land here
import numpy as np
import zarr
from PIL import Image, ImageDraw

SPLIT = os.environ.get("SPLIT", "train")
FPS = float(os.environ.get("FPS", "12"))
SCALE = int(os.environ.get("SCALE", "2"))
arg = sys.argv[1] if len(sys.argv) > 1 else "6bba_12665c0e"

# Accept a bare id or a path to the .zarr store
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

img = zarr.open(zpath, mode="r")["0"]            # (T, Z, Y, X)
T, Z, Y, X = img.shape
print(f"{DS}: image {img.shape} {img.dtype} -> {T} frames", flush=True)

# ground-truth nodes grouped by timepoint
nodes_by_t = {}
if os.path.isdir(gpath):
    g = lambda p: np.asarray(zarr.open(os.path.join(gpath, p), mode="r"))
    nt, ny, nx = g("nodes/props/t/values"), g("nodes/props/y/values"), g("nodes/props/x/values")
    for t, yy, xx in zip(nt.astype(int), ny, nx):
        nodes_by_t.setdefault(t, []).append((float(xx), float(yy)))
    print(f"{DS}: {len(nt)} GT nodes overlaid", flush=True)

# Pass 1: build all MIPs, then pick a global contrast so brightness doesn't flicker
mips = np.stack([np.asarray(img[t]).max(0) for t in range(T)])      # (T, Y, X)
lo, hi = np.percentile(mips, [1, 99.7])
hi = max(hi, lo + 1)

frames = []
r = 4 * SCALE                                     # circle radius in output pixels
for t in range(T):
    g8 = np.clip((mips[t].astype(np.float32) - lo) / (hi - lo), 0, 1)
    g8 = (g8 * 255).astype(np.uint8)
    im = Image.fromarray(g8, "L").convert("RGB")
    if SCALE != 1:
        im = im.resize((X * SCALE, Y * SCALE), Image.BILINEAR)
    d = ImageDraw.Draw(im)
    for (xx, yy) in nodes_by_t.get(t, []):
        cx, cy = xx * SCALE, yy * SCALE
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(255, 235, 0), width=2)
    d.text((6, 6), f"t={t:>3}/{T-1}", fill=(0, 255, 120))
    frames.append(im)

out = os.path.join(ROOT, "outputs", f"{DS}_{SPLIT}.gif")
os.makedirs(os.path.dirname(out), exist_ok=True)
frames[0].save(out, save_all=True, append_images=frames[1:],
               duration=int(1000 / FPS), loop=0, optimize=True)
print(f"saved: {out}  ({len(frames)} frames, {FPS:.0f} fps, {os.path.getsize(out)/1e6:.1f} MB)", flush=True)
