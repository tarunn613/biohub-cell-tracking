#!/usr/bin/env python3
"""
Animated GIF of the baseline ANISOTROPIC PEAK DETECTION scrubbing through all
timepoints: XY max-intensity projection with OUR detections drawn as red ×,
and (when a .geff is present) ground-truth nodes as yellow ○ for comparison.

Usage (bare dataset id OR a .zarr path):
    python3 tools/animate_detections.py 6bba_12665c0e
    SPLIT=test python3 tools/animate_detections.py 44b6_0113de3b
Env knobs:  FPS (default 10), SCALE (upscale, default 2),
            plus the detector knobs from baseline.py (SIGMA, MIN_DIST, PEAK_PCTILE).
Saves to outputs/<id>_<split>_detect.gif
"""
import os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root
sys.path.insert(0, os.path.join(ROOT, "src"))                        # project modules
os.makedirs(os.path.join(ROOT, "outputs"), exist_ok=True)              # renders land here
os.environ.setdefault("DETECTOR", "peaks")
import numpy as np
import zarr
from PIL import Image, ImageDraw
import baseline as B

SPLIT = os.environ.get("SPLIT", "train")
FPS = float(os.environ.get("FPS", "10"))
SCALE = int(os.environ.get("SCALE", "2"))
arg = sys.argv[1] if len(sys.argv) > 1 else "6bba_12665c0e"

ds, zpath, gpath, SPLIT = B.resolve(arg, split=SPLIT)
if not os.path.isdir(zpath):
    sys.exit(f"Zarr store not found: {zpath}")
img = zarr.open(zpath, mode="r")["0"]            # (T, Z, Y, X)
T, Z, Y, X = img.shape
print(f"{ds}: {img.shape} -> {T} frames; detecting...", flush=True)

# ground-truth nodes grouped by timepoint (optional, for comparison)
gt_by_t = {}
if os.path.isdir(gpath):
    g = lambda p: np.asarray(zarr.open(os.path.join(gpath, p), mode="r"))
    nt, ny, nx = g("nodes/props/t/values"), g("nodes/props/y/values"), g("nodes/props/x/values")
    for t, yy, xx in zip(nt.astype(int), ny, nx):
        gt_by_t.setdefault(t, []).append((float(xx), float(yy)))

# detect every frame + collect MIPs (one volume load per frame)
mips, det_by_t = [], {}
for t in range(T):
    vol = np.asarray(img[t])
    mips.append(vol.max(0))
    pk = B.detect_peaks(vol)                              # (N,3) z,y,x
    det_by_t[t] = [(float(c[2]), float(c[1])) for c in pk]  # keep (x,y) for the XY view
    if t % 20 == 0 or t == T - 1:
        print(f"  t={t+1}/{T}  ({len(pk)} detections)", flush=True)
mips = np.stack(mips)
lo, hi = np.percentile(mips, [1, 99.7]); hi = max(hi, lo + 1)   # global contrast (no flicker)


def cross(draw, x, y, r, color, w=1):
    draw.line([x - r, y - r, x + r, y + r], fill=color, width=w)
    draw.line([x - r, y + r, x + r, y - r], fill=color, width=w)


frames = []
r = 3 * SCALE
for t in range(T):
    g8 = np.clip((mips[t].astype(np.float32) - lo) / (hi - lo), 0, 1)
    im = Image.fromarray((g8 * 255).astype(np.uint8), "L").convert("RGB")
    if SCALE != 1:
        im = im.resize((X * SCALE, Y * SCALE), Image.BILINEAR)
    d = ImageDraw.Draw(im)
    for (xx, yy) in det_by_t[t]:                         # red × = detections
        cross(d, xx * SCALE, yy * SCALE, r, (255, 60, 60), 1)
    for (xx, yy) in gt_by_t.get(t, []):                  # yellow ○ = ground truth
        cx, cy = xx * SCALE, yy * SCALE
        d.ellipse([cx - r - 2, cy - r - 2, cx + r + 2, cy + r + 2], outline=(255, 235, 0), width=2)
    label = f"t={t:>3}/{T-1}   det={len(det_by_t[t])}"
    if gt_by_t:
        label += f"   GT={len(gt_by_t.get(t, []))}"
    d.text((6, 6), label, fill=(0, 255, 120))
    frames.append(im)

out = os.path.join(ROOT, "outputs", f"{ds}_{SPLIT}_detect.gif")
os.makedirs(os.path.dirname(out), exist_ok=True)
frames[0].save(out, save_all=True, append_images=frames[1:],
               duration=int(1000 / FPS), loop=0, optimize=True)
print(f"saved: {out}  ({len(frames)} frames, {FPS:.0f} fps, {os.path.getsize(out)/1e6:.1f} MB)", flush=True)
