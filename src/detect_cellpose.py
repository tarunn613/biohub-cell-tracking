#!/usr/bin/env python3
"""
Run Cellpose-SAM (2D-per-slice + Z-stitch, XY-downsampled) over an entire dataset
and CACHE the result to disk, so the expensive detection is paid only once.

Saves to  data/cellpose/<id>/ :
  masks.npy      (T, Z, Y//DS, X//DS) int32  label volumes  -> input for Trackastra
  centroids.npz  arrays t,z,y,x in FULL-RES voxel coords     -> our detections/graph
  meta.json      {ds, shape, n_total, seconds}

Usage:   python3 src/detect_cellpose.py 6bba_12665c0e
Env:     DS (xy downsample, default 2), STITCH (default 0.5), BATCH (default 16)

Timing on M5 / MPS: ~27 s per 100-frame movie at DS=2  (~45 min total).
"""
import os, sys, json, time
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import numpy as np
import zarr
from scipy import ndimage as ndi
from cellpose import models
import baseline as B

DS     = int(os.environ.get("DS", "2"))
STITCH = float(os.environ.get("STITCH", "0.5"))
BATCH  = int(os.environ.get("BATCH", "16"))

arg = sys.argv[1] if len(sys.argv) > 1 else "6bba_12665c0e"
ds_id, zpath, gpath, split = B.resolve(arg)
if not os.path.isdir(zpath):
    sys.exit(f"image store not found: {zpath}")
img = zarr.open(zpath, mode="r")["0"]                 # (T, Z, Y, X)
T, Z, Y, X = img.shape
outdir = B.cellpose_dir(ds_id, make=True)                  # data/cellpose/<id>/

m = models.CellposeModel(gpu=True)
print(f"cellpose on {m.device}  |  {ds_id} {img.shape}  DS={DS} STITCH={STITCH}", flush=True)

masks_all = np.zeros((T, Z, Y // DS, X // DS), np.int32)
tt, zz, yy, xx = [], [], [], []
t0 = time.time()
for t in range(T):
    vol = np.asarray(img[t])[:, ::DS, ::DS]
    masks, _, _ = m.eval(vol, z_axis=0, batch_size=BATCH, do_3D=False, stitch_threshold=STITCH)
    masks_all[t] = masks
    n = int(masks.max())
    if n:
        c = np.array(ndi.center_of_mass(masks > 0, masks, np.arange(1, n + 1)), float)  # z, y/DS, x/DS
        zz += list(c[:, 0]); yy += list(c[:, 1] * DS); xx += list(c[:, 2] * DS); tt += [t] * n
    if t % 10 == 0 or t == T - 1:
        print(f"  t={t+1:>3}/{T}  cells={n:>3}  elapsed={time.time()-t0:.0f}s", flush=True)

np.save(os.path.join(outdir, "masks.npy"), masks_all)
np.savez(os.path.join(outdir, "centroids.npz"),
         t=np.array(tt), z=np.array(zz), y=np.array(yy), x=np.array(xx))
json.dump(dict(ds=DS, stitch=STITCH, shape=[T, Z, Y, X], n_total=len(tt), seconds=time.time() - t0),
          open(os.path.join(outdir, "meta.json"), "w"), indent=2)
print(f"DONE: {len(tt)} detections over {T} frames in {time.time()-t0:.0f}s -> {outdir}", flush=True)
