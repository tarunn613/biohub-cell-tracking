#!/usr/bin/env python3
"""
Side-by-side tracks comparison: two track CSVs rendered at the SAME frame, resolution,
and fps in one GIF, for a direct visual comparison (default: motile vs CoTracker).

Usage: python3 tools/animate_compare.py 6bba_12665c0e
Env: LEFT / RIGHT (csv paths), LEFT_LABEL / RIGHT_LABEL, SCALE(2), FPS(10), TAIL(6), TRAIL_ALPHA(110)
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

SCALE = int(os.environ.get("SCALE", "2")); FPS = float(os.environ.get("FPS", "10"))
TAIL = int(os.environ.get("TAIL", "6")); ALPHA = int(os.environ.get("TRAIL_ALPHA", "110"))
arg = sys.argv[1] if len(sys.argv) > 1 else "6bba_12665c0e"
ds_id, zpath, gpath, split = B.resolve(arg)
cdir = os.path.join(ROOT, "data", "cellpose", ds_id)
LEFT = os.environ.get("LEFT", os.path.join(cdir, "tracks_motile.csv"))
RIGHT = os.environ.get("RIGHT", os.path.join(cdir, "tracks_pointtrack.csv"))
LLAB = os.environ.get("LEFT_LABEL", "motile 0.864")
RLAB = os.environ.get("RIGHT_LABEL", "CoTracker 0.892")


def catmull_rom(P, seg=12):
    P = np.asarray(P, float)
    if len(P) < 3:
        return [(float(a), float(b)) for a, b in P]
    Q = np.vstack([P[0], P, P[-1]]); out = []
    for i in range(1, len(Q) - 2):
        p0, p1, p2, p3 = Q[i - 1], Q[i], Q[i + 1], Q[i + 2]
        for s in np.linspace(0, 1, seg, endpoint=False):
            s2, s3 = s * s, s * s * s
            v = 0.5 * ((2 * p1) + (-p0 + p2) * s + (2 * p0 - 5 * p1 + 4 * p2 - p3) * s2 + (-p0 + 3 * p1 - 3 * p2 + p3) * s3)
            out.append((float(v[0]), float(v[1])))
    out.append((float(P[-1][0]), float(P[-1][1])))
    return out


def load_tracks(csv):
    df = pd.read_csv(csv); nd = df[df.row_type == "node"]; ed = df[df.row_type == "edge"]
    pos = {int(r.node_id): (int(r.t), float(r.x), float(r.y)) for r in nd.itertuples()}
    parent = {}
    uf = {n: n for n in pos}
    def find(a):
        while uf[a] != a: uf[a] = uf[uf[a]]; a = uf[a]
        return a
    for r in ed.itertuples():
        s, t = int(r.source_id), int(r.target_id); parent[t] = s
        if s in uf and t in uf: uf[find(t)] = find(s)
    def color(k): r, g, b = colorsys.hsv_to_rgb((k * 2654435761 % 997) / 997.0, 0.85, 1.0); return (int(r*255), int(g*255), int(b*255))
    tcol = {n: color(find(n)) for n in pos}
    by_t = {}
    for n, (t, x, y) in pos.items(): by_t.setdefault(t, []).append(n)
    return pos, parent, tcol, by_t


img = zarr.open(zpath, mode="r")["0"]; T = img.shape[0]
mips = np.stack([np.asarray(img[t]).max(0) for t in range(T)])
lo, hi = np.percentile(mips, [1, 99.7]); hi = max(hi, lo + 1)
Yc, Xc = mips.shape[1], mips.shape[2]
gt_by_t = {}
if os.path.isdir(gpath):
    g = lambda p: np.asarray(zarr.open(os.path.join(gpath, p), mode="r"))
    nt, ny, nx = g("nodes/props/t/values"), g("nodes/props/y/values"), g("nodes/props/x/values")
    for tt, yy, xx in zip(nt.astype(int), ny, nx): gt_by_t.setdefault(tt, []).append((float(xx), float(yy)))
L = load_tracks(LEFT); R = load_tracks(RIGHT); rr = 2 * SCALE


def panel(t, pos, parent, tcol, by_t, label):
    g8 = np.clip((mips[t].astype(np.float32) - lo) / (hi - lo), 0, 1)
    base = Image.fromarray((g8 * 255).astype(np.uint8), "L").convert("RGB").resize((Xc * SCALE, Yc * SCALE), Image.BILINEAR)
    trails = Image.new("RGBA", base.size, (0, 0, 0, 0)); td = ImageDraw.Draw(trails)
    for n in by_t.get(t, []):
        pts, cur = [(pos[n][1], pos[n][2])], n
        for _ in range(TAIL):
            p = parent.get(cur)
            if p is None or p not in pos: break
            pts.append((pos[p][1], pos[p][2])); cur = p
        if len(pts) >= 2:
            td.line(catmull_rom([(x * SCALE, y * SCALE) for x, y in pts]), fill=(*tcol[n], ALPHA), width=2, joint="curve")
    im = Image.alpha_composite(base.convert("RGBA"), trails).convert("RGB"); d = ImageDraw.Draw(im)
    for (xx, yy) in gt_by_t.get(t, []):
        cx, cy = xx * SCALE, yy * SCALE
        d.ellipse([cx - rr - 3, cy - rr - 3, cx + rr + 3, cy + rr + 3], outline=(255, 235, 0), width=1)
    for n in by_t.get(t, []):
        _, x, y = pos[n]; d.ellipse([x * SCALE - rr, y * SCALE - rr, x * SCALE + rr, y * SCALE + rr], fill=tcol[n])
    d.rectangle([0, 0, im.width, 16], fill=(0, 0, 0)); d.text((5, 3), f"{label}  t={t:>3}/{T-1}", fill=(0, 255, 120))
    return im


frames = []
for t in range(T):
    lft, rgt = panel(t, *L, LLAB), panel(t, *R, RLAB)
    comb = Image.new("RGB", (lft.width + rgt.width + 4, lft.height), (40, 40, 40))
    comb.paste(lft, (0, 0)); comb.paste(rgt, (lft.width + 4, 0))
    frames.append(comb)
out = os.path.join(ROOT, "outputs", f"{ds_id}_compare.gif")
frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(1000 / FPS), loop=0, optimize=True)
print(f"saved {out}  ({len(frames)} frames, {frames[0].size}, {os.path.getsize(out)/1e6:.1f} MB)")
