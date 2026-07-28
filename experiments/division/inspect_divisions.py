#!/usr/bin/env python3
"""
Route 0 — LOOK at the ground-truth divisions before building any division model.

For each GT division in a dataset (a node with >=2 outgoing edges) render, from the
RAW full-res image + GT coordinates (no Cellpose dependency):
  - a montage of the parent nucleus crop over the frames leading into the split,
    then frozen on the split site so both daughters are visible;
  - appearance trajectories (peak intensity, bright-core size, # bright cores) for
    the dividing cell vs a matched non-dividing control track.

Goal: confirm the mitosis appearance signature (brighten -> condense -> two lobes ->
split into symmetric daughters) is actually visible in THIS data, and is separable
from a normal nucleus. Writes PNGs to experiments/division/figs/ and prints a numeric verdict.

Usage:  python3 experiments/division/inspect_divisions.py [dataset_id]   (default 6bba_12665c0e)
"""
import os, sys, numpy as np, zarr
os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle
from collections import defaultdict
from skimage.measure import label

DS_ID = sys.argv[1] if len(sys.argv) > 1 else "6bba_12665c0e"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figs"); os.makedirs(OUT, exist_ok=True)
ROOT = os.path.dirname(os.path.dirname(HERE))            # repo root
sys.path.insert(0, os.path.join(ROOT, "src"))
import baseline as B                                      # shared path config (BIOHUB_DATA)

# ---- load GT graph ----
base = os.path.join(B.DATA, "train", f"{DS_ID}.geff")
g = lambda p: np.asarray(zarr.open(f"{base}/{p}"))
ids = g("nodes/ids")
T = g("nodes/props/t/values").astype(int)
Z = g("nodes/props/z/values").astype(int)
Y = g("nodes/props/y/values").astype(int)
X = g("nodes/props/x/values").astype(int)
E = g("edges/ids")
i_of = {int(v): k for k, v in enumerate(ids)}
children = defaultdict(list); parent = {}
for s, d in E:
    s, d = int(s), int(d); children[s].append(d); parent[d] = s
divs = sorted([n for n in children if len(children[n]) >= 2], key=lambda n: T[i_of[n]])
print(f"[{DS_ID}] nodes={len(ids)} edges={len(E)} divisions={len(divs)} at t="
      f"{[int(T[i_of[n]]) for n in divs]}")

img = zarr.open(os.path.join(B.DATA, "train", f"{DS_ID}.zarr"), mode="r")["0"]
Tn, Zn, Yn, Xn = img.shape
pos_of = lambda n: (int(Z[i_of[n]]), int(Y[i_of[n]]), int(X[i_of[n]]))
SCALE = np.array([1.625, 0.40625, 0.40625])  # z,y,x micron/voxel

# ---- chain helpers ----
def back_chain(node, k):
    ch = [node]
    while ch[-1] in parent and len(ch) < k:
        ch.append(parent[ch[-1]])
    return ch[::-1]

def fwd_single(node, k):
    ch = [node]
    while ch[-1] in children and len(children[ch[-1]]) == 1 and len(ch) < k:
        ch.append(children[ch[-1]][0])
    return ch

founders = [int(v) for v in ids if int(v) not in parent]
def founder_chain(f):
    ch = [f]
    while ch[-1] in children and len(children[ch[-1]]) == 1:
        ch.append(children[ch[-1]][0])
    return ch
ctrl_chains = sorted((founder_chain(f) for f in founders), key=len, reverse=True)

# ---- crop / metric extraction from raw image ----
ZW, YW, XW = 7, 30, 30          # montage crop half-windows (z is MIP'd)
H, W = 2 * YW + 1, 2 * XW + 1
zc, yc, xc = 5, 16, 16          # metric cube half-windows

def montage_crop(t, z, y, x):
    out = np.zeros((H, W), np.float32)
    z0, z1 = max(0, z - ZW), min(Zn, z + ZW + 1)
    y0, y1 = max(0, y - YW), min(Yn, y + YW + 1)
    x0, x1 = max(0, x - XW), min(Xn, x + XW + 1)
    sub = np.asarray(img[t, z0:z1, y0:y1, x0:x1]).max(0)
    out[y0 - (y - YW):y0 - (y - YW) + sub.shape[0],
        x0 - (x - XW):x0 - (x - XW) + sub.shape[1]] = sub
    return out

def cube(t, z, y, x):
    return np.asarray(img[t, max(0, z - zc):z + zc + 1,
                          max(0, y - yc):y + yc + 1,
                          max(0, x - xc):x + xc + 1]).astype(np.float32)

def metrics(cb, thr):
    m = cb > thr
    return dict(peak=float(cb.max()), inten=float(cb[m].sum()) if m.any() else 0.0,
                size=int(m.sum()), ncc=int(label(m).max()))

# ---- per-division rendering ----
verdicts = []
for di, D in enumerate(divs, 1):
    tstar = int(T[i_of[D]])
    pchain = back_chain(D, 7)                        # t*-6 .. t*
    pos_pre = {int(T[i_of[n]]): n for n in pchain}
    dau = children[D]
    dpos = [{int(T[i_of[n]]): n for n in fwd_single(d, 4)} for d in dau]
    frames_pre = sorted(pos_pre)
    frames_post = sorted({t for dp in dpos for t in dp if t > tstar})[:3]
    window = frames_pre + frames_post
    zD, yD, xD = pos_of(D)

    # cubes + global threshold (0.5 * brightest core across the event)
    cubes = {}
    for t in frames_pre:
        cubes[("p", t)] = cube(t, *pos_of(pos_pre[t]))
    for j, dp in enumerate(dpos):
        for t in frames_post:
            if t in dp:
                cubes[("d%d" % j, t)] = cube(t, *pos_of(dp[t]))
    thr = 0.5 * max(c.max() for c in cubes.values())

    # dividing-cell series
    peak_s, size_s, ncc_s = [], [], []
    for t in frames_pre:
        mm = metrics(cubes[("p", t)], thr)
        peak_s.append(mm["peak"]); size_s.append(mm["size"]); ncc_s.append(mm["ncc"])
    for t in frames_post:
        pk = sz = nc = 0
        for j in range(len(dpos)):
            if ("d%d" % j, t) in cubes:
                mm = metrics(cubes[("d%d" % j, t)], thr)
                pk = max(pk, mm["peak"]); sz += mm["size"]; nc += mm["ncc"]
        peak_s.append(pk); size_s.append(sz); ncc_s.append(nc)

    # control: longest non-dividing chain covering the window, farthest from D
    ctrl = None; best = -1
    for ch in ctrl_chains:
        cp = {int(T[i_of[n]]): n for n in ch}
        if all(t in cp for t in window):
            zc0, yc0, xc0 = pos_of(cp[tstar])
            dist = np.linalg.norm((np.array([zc0, yc0, xc0]) - [zD, yD, xD]) * SCALE)
            if dist > best:
                best, ctrl = dist, cp
    cpeak = csize = cncc = None
    if ctrl is not None:
        cthr = 0.5 * max(cube(t, *pos_of(ctrl[t])).max() for t in window)
        cpeak, csize, cncc = [], [], []
        for t in window:
            mm = metrics(cube(t, *pos_of(ctrl[t])), cthr)
            cpeak.append(mm["peak"]); csize.append(mm["size"]); cncc.append(mm["ncc"])

    # montage crops (track parent, then freeze on split site)
    crops = [montage_crop(t, *pos_of(pos_pre[t])) for t in frames_pre]
    crops += [montage_crop(t, zD, yD, xD) for t in frames_post]
    vmin, vmax = np.percentile(np.stack(crops), [2, 99.6])

    # ---- figure ----
    n = len(window)
    fig = plt.figure(figsize=(max(11, 1.15 * n), 6.2))
    gs = GridSpec(2, 3, height_ratios=[1.05, 1.25], hspace=0.42, wspace=0.28)
    strip = fig.add_subplot(gs[0, :])
    sep = 4
    canvas = np.full((H, n * W + (n - 1) * sep), vmax, np.float32)
    for k, cr in enumerate(crops):
        canvas[:, k * (W + sep):k * (W + sep) + W] = cr
    strip.imshow(canvas, cmap="magma", vmin=vmin, vmax=vmax, aspect="auto")
    strip.set_yticks([])
    strip.set_xticks([k * (W + sep) + W / 2 for k in range(n)])
    strip.set_xticklabels([f"t{t}" for t in window], fontsize=8)
    ki = window.index(tstar)
    strip.add_patch(Rectangle((ki * (W + sep) - 1, 0), W + 1, H - 1, fill=False,
                              edgecolor="cyan", lw=2))
    if frames_post:
        kp = window.index(frames_post[0])
        strip.add_patch(Rectangle((kp * (W + sep) - 1, 0), W + 1, H - 1, fill=False,
                                  edgecolor="lime", lw=2))
    strip.set_title(f"{DS_ID}  division {di}/{len(divs)}  parent id={D}  t*={tstar}  "
                    f"(cyan = last parent frame, green = first split frame)", fontsize=9)

    for ax, ser, cser, lab in [
        (fig.add_subplot(gs[1, 0]), peak_s, cpeak, "peak intensity (a.u.)"),
        (fig.add_subplot(gs[1, 1]), size_s, csize, "bright-core size (vox)"),
        (fig.add_subplot(gs[1, 2]), ncc_s, cncc, "# bright cores")]:
        ax.plot(window, ser, "-o", color="crimson", ms=4, label="dividing")
        if cser is not None:
            ax.plot(window, cser, "--s", color="gray", ms=3, label="control")
        ax.axvline(tstar + 0.5, color="k", ls=":", lw=1)
        ax.set_title(lab, fontsize=9); ax.set_xlabel("t", fontsize=8)
        ax.tick_params(labelsize=8)
    fig.axes[-1].legend(fontsize=8, loc="best")
    p = os.path.join(OUT, f"{DS_ID}_div{di}_t{tstar}.png")
    fig.savefig(p, dpi=115, bbox_inches="tight"); plt.close(fig)

    ncc_post = ncc_s[len(frames_pre)] if frames_post else None
    peak_ratio = peak_s[len(frames_pre) - 1] / max(1e-6, peak_s[0])
    ctrl_ncc_max = max(cncc) if cncc else None
    verdicts.append((di, tstar, peak_ratio, ncc_post, ctrl_ncc_max, p))
    print(f"  div{di} t*={tstar}: peak(t*)/peak(t*-6)={peak_ratio:.2f}  "
          f"#cores@split={ncc_post}  control#cores(max)={ctrl_ncc_max}  -> {os.path.relpath(p, ROOT)}")

print("\nVERDICT (does appearance separate a division from a normal nucleus?):")
for di, ts, pr, nccp, cmax, _ in verdicts:
    sig = (nccp is not None and nccp >= 2)
    print(f"  div{di} t={ts}: split shows {nccp} bright cores"
          + (f" vs control max {cmax}" if cmax is not None else "")
          + f"; brightening x{pr:.2f}  => {'SIGNAL' if sig else 'weak/none'}")
