#!/usr/bin/env python3
"""
Animated GIF of the Cellpose -> Trackastra TRACKING result: every cell track gets a
consistent color and a motion trail, drawn over the MIP movie. Divisions are ringed
white; ground-truth cells shown as yellow ○ for reference (if a .geff is present).

Reads  data/cellpose/<id>/tracks_submission.csv  (from track_trackastra.py) + image zarr.
Saves  outputs/<id>_tracks.gif
Env:   FPS (10), SCALE (2), TAIL (trail length in frames, default 6)
"""
import os, sys, colorsys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root
sys.path.insert(0, os.path.join(ROOT, "src"))                        # project modules
os.makedirs(os.path.join(ROOT, "outputs"), exist_ok=True)              # renders land here
import numpy as np
import zarr
import pandas as pd
from PIL import Image, ImageDraw
import baseline as B

FPS = float(os.environ.get("FPS", "10")); SCALE = int(os.environ.get("SCALE", "2")); TAIL = int(os.environ.get("TAIL", "6"))
arg = sys.argv[1] if len(sys.argv) > 1 else "6bba_12665c0e"
ds_id, zpath, gpath, split = B.resolve(arg)

csv = os.environ.get("CSV", os.path.join("data", "cellpose", ds_id, "tracks_submission.csv"))
df = pd.read_csv(csv)
nodes = df[df.row_type == "node"]; edges = df[df.row_type == "edge"]
img = zarr.open(zpath, mode="r")["0"]; T = img.shape[0]

pos = {int(r.node_id): (int(r.t), float(r.x), float(r.y)) for r in nodes.itertuples()}
parent, children = {}, {}
for r in edges.itertuples():
    s, t = int(r.source_id), int(r.target_id)
    parent[t] = s; children.setdefault(s, []).append(t)

# union-find -> a stable track id per node (weakly-connected lineage)
uf = {n: n for n in pos}
def find(a):
    while uf[a] != a: uf[a] = uf[uf[a]]; a = uf[a]
    return a
for t, s in parent.items():
    uf[find(t)] = find(s)
def color(tid):
    h = (tid * 2654435761 % 997) / 997.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.85, 1.0); return (int(r * 255), int(g * 255), int(b * 255))
tcol = {n: color(find(n)) for n in pos}
divset = {s for s, ch in children.items() if len(ch) >= 2}

by_t = {}
for n, (t, x, y) in pos.items():
    by_t.setdefault(t, []).append(n)

gt_by_t = {}
if os.path.isdir(gpath):
    g = lambda p: np.asarray(zarr.open(os.path.join(gpath, p), mode="r"))
    nt, ny, nx = g("nodes/props/t/values"), g("nodes/props/y/values"), g("nodes/props/x/values")
    for tt, yy, xx in zip(nt.astype(int), ny, nx):
        gt_by_t.setdefault(tt, []).append((float(xx), float(yy)))

mips = np.stack([np.asarray(img[t]).max(0) for t in range(T)])
lo, hi = np.percentile(mips, [1, 99.7]); hi = max(hi, lo + 1)
_, Yc, Xc = mips.shape
ALPHA = int(os.environ.get("TRAIL_ALPHA", "110"))       # 0-255; lower = more transparent trails

def catmull_rom(P, seg=12):
    """Smooth curve through points P=[(x,y),...] via Catmull-Rom; returns a dense (x,y) list."""
    P = np.asarray(P, float)
    if len(P) < 3:
        return [(float(a), float(b)) for a, b in P]
    Q = np.vstack([P[0], P, P[-1]])                     # duplicate endpoints
    out = []
    for i in range(1, len(Q) - 2):
        p0, p1, p2, p3 = Q[i - 1], Q[i], Q[i + 1], Q[i + 2]
        for s in np.linspace(0, 1, seg, endpoint=False):
            s2, s3 = s * s, s * s * s
            v = 0.5 * ((2 * p1) + (-p0 + p2) * s
                       + (2 * p0 - 5 * p1 + 4 * p2 - p3) * s2
                       + (-p0 + 3 * p1 - 3 * p2 + p3) * s3)
            out.append((float(v[0]), float(v[1])))
    out.append((float(P[-1][0]), float(P[-1][1])))
    return out

frames = []; rr = 2 * SCALE
for t in range(T):
    g8 = np.clip((mips[t].astype(np.float32) - lo) / (hi - lo), 0, 1)
    base = Image.fromarray((g8 * 255).astype(np.uint8), "L").convert("RGB")
    base = base.resize((Xc * SCALE, Yc * SCALE), Image.BILINEAR)    # align background w/ SCALE'd coords
    trails = Image.new("RGBA", base.size, (0, 0, 0, 0))             # translucent trail layer
    td = ImageDraw.Draw(trails)
    for n in by_t.get(t, []):
        _, x, y = pos[n]; col = tcol[n]
        pts, cur = [(x, y)], n                                      # walk parent chain back TAIL frames
        for _ in range(TAIL):
            p = parent.get(cur)
            if p is None or p not in pos: break
            _, x2, y2 = pos[p]; pts.append((x2, y2)); cur = p
        if len(pts) >= 2:
            curve = catmull_rom([(px * SCALE, py * SCALE) for px, py in pts])
            td.line(curve, fill=(*col, ALPHA), width=2, joint="curve")
    im = Image.alpha_composite(base.convert("RGBA"), trails).convert("RGB")
    d = ImageDraw.Draw(im)
    for (xx, yy) in gt_by_t.get(t, []):                             # GT rings
        cx, cy = xx * SCALE, yy * SCALE
        d.ellipse([cx - rr - 3, cy - rr - 3, cx + rr + 3, cy + rr + 3], outline=(255, 235, 0), width=1)
    for n in by_t.get(t, []):                                       # solid dots on top (full opacity)
        _, x, y = pos[n]; col = tcol[n]
        d.ellipse([x * SCALE - rr, y * SCALE - rr, x * SCALE + rr, y * SCALE + rr], fill=col)
        if n in divset:
            d.ellipse([x * SCALE - rr - 2, y * SCALE - rr - 2, x * SCALE + rr + 2, y * SCALE + rr + 2], outline=(255, 255, 255), width=1)
    d.text((6, 6), f"t={t:>3}/{T-1}   tracked_here={len(by_t.get(t, []))}", fill=(0, 255, 120))
    frames.append(im)

out = os.environ.get("OUT", os.path.join(ROOT, "outputs", f"{ds_id}_tracks.gif"))
frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(1000 / FPS), loop=0, optimize=True)
print(f"saved {out}  ({len(frames)} frames, {os.path.getsize(out)/1e6:.1f} MB)")
