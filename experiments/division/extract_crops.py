#!/usr/bin/env python3
"""
Phase C0: extract labeled TEMPORAL nucleus crops for the division CNN, from every
LOCAL dataset that has BOTH a .zarr (image) and a .geff (GT). Each sample is a
3-frame stack [t-1, t, t+1] centered on a GT node (border frames clamped); label = 1
if that node is a division PARENT (>=2 children in GT), else 0. Frames normalized
per-FRAME. The temporal 1->2 transition (validated in pos_vs_neg_fair.png) is the
signal, so the stack is the input channels for a 3D CNN.

Saves  experiments/division/crops/local_crops.npz   (crops (N,3,Z,Y,X), labels, meta)
Usage: python3 experiments/division/extract_crops.py [id ...]   (default: all local zarr+geff sets)
"""
import os, sys
import numpy as np
import zarr
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))            # repo root
sys.path.insert(0, os.path.join(ROOT, "src"))
import baseline as B                                      # shared path config (BIOHUB_DATA)
OUT = os.path.join(HERE, "crops"); os.makedirs(OUT, exist_ok=True)
CZ, CY, CX = 16, 64, 64          # crop size (Z,Y,X) full-res voxels ~ 26x26x26 um
NEG_PER_POS = 40                 # negatives sampled per positive
SCALE = np.array([1.625, 0.40625, 0.40625])
rng = np.random.default_rng(0)


def find_paths(idv):
    zp = gp = None
    for sp in ("train", "test"):
        z = os.path.join(B.DATA, sp, idv + ".zarr")
        g = os.path.join(B.DATA, sp, idv + ".geff")
        if zp is None and os.path.isdir(z): zp = z
        if gp is None and os.path.isdir(g): gp = g
    return zp, gp


def all_local_ids():
    ids = set()
    for sp in ("train", "test"):
        d = os.path.join(B.DATA, sp)
        if not os.path.isdir(d): continue
        for f in os.listdir(d):
            if f.endswith(".zarr"):
                idv = f[:-5]
                _, gp = find_paths(idv)
                if gp: ids.add(idv)
    return sorted(ids)


def load_geff(gp):
    rd = lambda p: np.asarray(zarr.open(os.path.join(gp, p), mode="r"))
    ids = rd("nodes/ids")
    t, z, y, x = (rd(f"nodes/props/{k}/values") for k in "tzyx")
    ch = defaultdict(list)
    for a, b in rd("edges/ids"):
        ch[int(a)].append(int(b))
    nodes = {int(i): (int(tt), float(zz), float(yy), float(xx))
             for i, tt, zz, yy, xx in zip(ids, t, z, y, x)}
    divp = {p for p, c in ch.items() if len(c) >= 2}
    return nodes, divp


def crop3d(vol, z, y, x):
    """Fixed (CZ,CY,CX) crop centered on (z,y,x), zero-padded at borders."""
    Z, Y, X = vol.shape
    zc, yc, xc = int(round(z)), int(round(y)), int(round(x))
    out = np.zeros((CZ, CY, CX), np.float32)
    def rng_axis(c, C, S):
        lo = c - C // 2; hi = lo + C
        s0, s1 = max(lo, 0), min(hi, S)
        d0, d1 = s0 - lo, s0 - lo + (s1 - s0)
        return slice(s0, s1), slice(d0, d1)
    sz, dz = rng_axis(zc, CZ, Z); sy, dy = rng_axis(yc, CY, Y); sx, dx = rng_axis(xc, CX, X)
    out[dz, dy, dx] = vol[sz, sy, sx]
    return out


def temporal_stack(img, frame, t, z, y, x, T):
    """3-frame [t-1,t,t+1] stack centered on (z,y,x); border frames clamped. -> (3,Z,Y,X)"""
    stack = []
    for tt in (t - 1, t, t + 1):
        v, s = frame(min(max(tt, 0), T - 1))
        stack.append(crop3d(v, z, y, x) / s)
    return np.stack(stack, 0).astype(np.float32)


def main(ids):
    crops, labels, meta = [], [], []
    for idv in ids:
        zp, gp = find_paths(idv)
        if not (zp and gp):
            print(f"skip {idv}: missing zarr or geff"); continue
        img = zarr.open(zp, mode="r")["0"]                # (T,Z,Y,X) lazy
        T = img.shape[0]
        nodes, divp = load_geff(gp)
        pos_nodes = [n for n in nodes if n in divp]
        neg_all = [n for n in nodes if n not in divp]
        n_neg = min(len(neg_all), NEG_PER_POS * max(1, len(pos_nodes)))
        neg_nodes = list(rng.choice(neg_all, size=n_neg, replace=False)) if neg_all else []
        print(f"{idv}: {len(nodes)} nodes, {len(pos_nodes)} divisions -> "
              f"{len(pos_nodes)} pos + {len(neg_nodes)} neg crops")

        fcache, scache = {}, {}
        def frame(t):
            if t not in fcache:
                v = np.asarray(img[t]).astype(np.float32)
                fcache[t] = v; scache[t] = max(np.percentile(v, 99.5), 1.0)
            return fcache[t], scache[t]

        for n, is_pos in [(n, 1) for n in pos_nodes] + [(n, 0) for n in neg_nodes]:
            t, z, y, x = nodes[n]
            crops.append(temporal_stack(img, frame, t, z, y, x, T))
            labels.append(is_pos); meta.append((idv, n, t))
        fcache.clear(); scache.clear()

    crops = np.stack(crops); labels = np.array(labels, np.int64)
    np.savez_compressed(os.path.join(OUT, "local_crops.npz"),
                        crops=crops, labels=labels, meta=np.array(meta, object))
    print(f"\nsaved {len(crops)} stacks ({labels.sum()} pos / {len(labels)-labels.sum()} neg) "
          f"shape {crops.shape} (N,3,Z,Y,X) -> experiments/division/crops/local_crops.npz")


if __name__ == "__main__":
    ids = sys.argv[1:] or all_local_ids()
    print(f"datasets ({len(ids)}): {ids}")
    main(ids)
