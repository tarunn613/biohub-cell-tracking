#!/usr/bin/env python3
"""
Baseline tracking-by-detection pipeline for the biohub cell-tracking competition.

Mirrors the official "nearest-neighbor" starter kernel:
  detect  = 4x downsample -> uniform_filter(size=3) -> threshold at 90th pctile
            -> connected-components (scipy.ndimage.label) -> centroid
  link    = frame-to-frame Hungarian (linear_sum_assignment) in physical microns,
            gated at MAX_LINK_DISTANCE
refactored into importable functions (`detect_volume`, `track`, `track_dataset`)
plus a submission.csv writer.

Accepts a bare dataset id OR a .zarr path; SPLIT env (train/test) like the other scripts.

    python3 src/baseline.py 6bba_12665c0e 44b6_551a5dba          # write OUT (default submission.csv)
    SPLIT=test python3 src/baseline.py 44b6_0113de3b 44b6_0b24845f 6bba_05b6850b 6bba_05db0fb1
    OUT=sub.csv MAX_LINK_DISTANCE=10 python3 src/baseline.py <ids...>

Hyperparameters (env-overridable) default to the official starter's values.
"""
import os, sys
import numpy as np
import zarr
from scipy.ndimage import label, uniform_filter, gaussian_filter, maximum_filter
from scipy.optimize import linear_sum_assignment

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root (src/ lives one level down)
DATA = os.environ.get("BIOHUB_DATA", os.path.join(ROOT, "data"))      # dataset store; override to relocate
SCALE = np.array([1.625, 0.40625, 0.40625])          # Z, Y, X  µm/voxel

# --- detection ---
DETECTOR          = os.environ.get("DETECTOR", "cc")   # "cc" (official starter) | "peaks"
DOWNSAMPLE        = int(os.environ.get("DOWNSAMPLE", 4))
PERCENTILE        = float(os.environ.get("PERCENTILE", 90))
SMOOTH            = int(os.environ.get("SMOOTH", 3))
# peak detector (anisotropic; sigma / min-separation given in voxels as z,y,x)
SIGMA             = tuple(float(v) for v in os.environ.get("SIGMA", "1,3,3").split(","))
MIN_DIST          = tuple(int(v)   for v in os.environ.get("MIN_DIST", "1,4,4").split(","))
PEAK_PCTILE       = float(os.environ.get("PEAK_PCTILE", 99.5))
# --- linking ---
MAX_LINK_DISTANCE = float(os.environ.get("MAX_LINK_DISTANCE", 15.0))   # µm


def resolve(arg, split=None):
    """Bare id or .zarr path -> (dataset_id, zarr_path, geff_path, split)."""
    split = split or os.environ.get("SPLIT", "train")
    if os.sep in arg or arg.endswith(".zarr"):
        zpath = os.path.abspath(arg.rstrip(os.sep))
        if not zpath.endswith(".zarr"):
            zpath += ".zarr"
        ds = os.path.basename(zpath)[:-len(".zarr")]
        split = os.path.basename(os.path.dirname(zpath)) or split
    else:
        ds = arg
        zpath = os.path.join(DATA, split, f"{ds}.zarr")
    gpath = zpath[:-len(".zarr")] + ".geff"
    return ds, zpath, gpath, split


def cellpose_dir(ds, make=False):
    """Cache dir for a dataset's Cellpose detections: data/cellpose/<id>/."""
    d = os.path.join(DATA, "cellpose", ds)
    if make:
        os.makedirs(d, exist_ok=True)
    return d


def detect_cc(vol):
    """Official starter: 4x downsample -> smooth -> top-pctile -> connected components."""
    ds = vol[::DOWNSAMPLE, ::DOWNSAMPLE, ::DOWNSAMPLE].astype(np.float32)
    sm = uniform_filter(ds, size=SMOOTH)
    binary = sm > np.percentile(sm, PERCENTILE)
    lab, n = label(binary)
    if n == 0:
        return np.zeros((0, 3))
    return np.array([np.argwhere(lab == i).mean(0) for i in range(1, n + 1)]) * DOWNSAMPLE


def detect_peaks(vol):
    """Anisotropic-Gaussian smoothing -> local-intensity maxima (one peak per nucleus).

    A voxel is a detection if it equals the max in an anisotropic neighborhood
    (MIN_DIST voxels z,y,x) and its smoothed intensity is above PEAK_PCTILE."""
    v = gaussian_filter(vol.astype(np.float32), sigma=SIGMA)
    thr = np.percentile(v, PEAK_PCTILE)
    fp = np.ones((MIN_DIST[0] * 2 + 1, MIN_DIST[1] * 2 + 1, MIN_DIST[2] * 2 + 1), bool)
    peaks = (v == maximum_filter(v, footprint=fp)) & (v >= thr)
    return np.argwhere(peaks).astype(float)


def detect_volume(vol):
    """(Z,Y,X) array -> (N,3) centroid coords in full-res voxel units."""
    return detect_peaks(vol) if DETECTOR == "peaks" else detect_cc(vol)


def track(frames):
    """frames: list (indexed by t) of (n_t,3) centroid arrays.
    Returns (nodes, edges): nodes = list of dict(node_id,t,z,y,x); edges = list of (src,tgt)."""
    nodes, edges = [], []
    nid = 1
    prev_ids, prev_xyz = None, None
    for t, cents in enumerate(frames):
        ids = []
        for c in cents:
            nodes.append(dict(node_id=nid, t=t,
                              z=int(round(c[0])), y=int(round(c[1])), x=int(round(c[2]))))
            ids.append(nid); nid += 1
        if prev_ids and len(ids):
            d = np.sqrt((((prev_xyz * SCALE)[:, None] - (cents * SCALE)[None, :]) ** 2).sum(2))
            ri, ci = linear_sum_assignment(d)
            for r, c in zip(ri, ci):
                if d[r, c] <= MAX_LINK_DISTANCE:
                    edges.append((prev_ids[r], ids[c]))
        prev_ids, prev_xyz = ids, cents
    return nodes, edges


def track_dataset(zpath, verbose=False):
    img = zarr.open(zpath, mode="r")["0"]            # (T,Z,Y,X)
    T = img.shape[0]
    frames = []
    for t in range(T):
        frames.append(detect_volume(np.asarray(img[t])))
        if verbose and (t % 20 == 0 or t == T - 1):
            print(f"    detect t={t+1}/{T}  ({len(frames[-1])} nodes)", flush=True)
    return track(frames)


def rows_for(dataset, nodes, edges):
    rows = []
    for n in nodes:
        rows.append(dict(dataset=dataset, row_type="node", node_id=n["node_id"],
                         t=n["t"], z=n["z"], y=n["y"], x=n["x"], source_id=-1, target_id=-1))
    for s, tgt in edges:
        rows.append(dict(dataset=dataset, row_type="edge", node_id=-1,
                         t=-1, z=-1, y=-1, x=-1, source_id=s, target_id=tgt))
    return rows


def main(argv):
    import pandas as pd
    ids = argv or ["6bba_12665c0e"]
    out = os.environ.get("OUT", "submission.csv")
    all_rows = []
    for arg in ids:
        ds, zpath, _, split = resolve(arg)
        if not os.path.isdir(zpath):
            sys.exit(f"missing image store: {zpath}")
        print(f"[{split}/{ds}] tracking...", flush=True)
        nodes, edges = track_dataset(zpath, verbose=True)
        print(f"    -> {len(nodes)} nodes, {len(edges)} edges", flush=True)
        all_rows += rows_for(ds, nodes, edges)
    df = pd.DataFrame(all_rows,
                      columns=["dataset", "row_type", "node_id", "t", "z", "y", "x",
                               "source_id", "target_id"])
    df.index.name = "id"
    df.to_csv(out)
    print(f"wrote {len(df)} rows -> {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
