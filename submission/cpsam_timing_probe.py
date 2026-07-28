# =====================================================================
# Cellpose-SAM TIMING PROBE  (v2 — numpy-pinned install)
# Paste as a cell in a SCRATCH Kaggle notebook: INTERNET ON, GPU = T4 x2.
# Does NOT run the pipeline or write a submission — it only measures real
# per-frame cpsam inference time + detection count on actual T4 hardware,
# to decide whether cpsam fits the 12h rerun cap.
#
# IMPORTANT: if a PREVIOUS attempt already `pip install`ed cellpose in this
# session, first do  Run -> "Factory reset" (or Restart & clear)  so the
# broken numpy 2.5.x is gone, THEN run this cell in the fresh kernel.
#
# Why the pin: plain `pip install cellpose` upgrades numpy to 2.5.x, which
# breaks Kaggle's prebuilt scipy/numba (they need numpy<2.1) ->
# "ImportError: cannot import name '_center' from numpy._core.umath".
# We keep numpy<2.1 so the whole stack stays consistent. (This same pin is
# what the offline-wheel bundle for the real submission will need.)
# =====================================================================
import subprocess, sys

def _pip(*args):
    print(">> pip", *args, flush=True)
    subprocess.run([sys.executable, "-m", "pip", *args], check=False)

try:
    import cellpose  # noqa: F401
    print("cellpose already importable — skipping install")
except ModuleNotFoundError:
    _pip("install", "-q", "cellpose", "numpy<2.1")     # pin numpy so scipy/numba stay intact

# ---- imports (numpy now the pinned version) ----
import os, json, glob, time
import numpy as np
print("numpy", np.__version__, "(must be <2.1 for the prebuilt stack)")
import torch
print(f"torch {torch.__version__}  cuda: {torch.cuda.is_available()}  GPUs: {torch.cuda.device_count()}")
for i in range(torch.cuda.device_count()):
    print(f"  GPU{i}: {torch.cuda.get_device_name(i)}")
if not torch.cuda.is_available():
    print("!! NO GPU — set the accelerator to 'GPU T4 x2' (Settings -> Accelerator). Stopping.")
    raise SystemExit

import cellpose
print("cellpose", getattr(cellpose, "__version__", "?"))
from cellpose import models as cp_models
import blosc2

DS, N_FRAMES, BATCH = 2, 10, 16

# ---- locate the competition test zarr ----
def find_test_dir():
    for c in ("/kaggle/input/competitions/biohub-cell-tracking-during-development/test",
              "/kaggle/input/biohub-cell-tracking-during-development/test"):
        if os.path.isdir(c):
            return c
    for depth in range(1, 6):
        for d in sorted(glob.glob("/kaggle/input/" + "*/" * depth + "test")):
            if os.path.isdir(d) and any(n.endswith(".zarr") for n in os.listdir(d)):
                return d
    print("!! no test dir found. /kaggle/input contains:", os.listdir("/kaggle/input"))
    raise FileNotFoundError("attach the competition dataset (Add Input).")

TEST_DIR = find_test_dir()
ds_name = sorted(d[:-5] for d in os.listdir(TEST_DIR) if d.endswith(".zarr"))[0]
zp = os.path.join(TEST_DIR, ds_name + ".zarr")
meta = json.load(open(os.path.join(zp, "0", "zarr.json")))
shape, dtype = tuple(meta["shape"]), np.dtype(meta["data_type"])
print(f"TEST_DIR: {TEST_DIR}\ndataset: {ds_name}  shape(T,Z,Y,X): {shape}")

def read_volume(t):
    with open(os.path.join(zp, "0", "c", str(t), "0", "0", "0"), "rb") as f:
        raw = f.read()
    return np.frombuffer(blosc2.decompress(raw), dtype=dtype).reshape(shape[1:])

# ---- load cpsam on GPU 0 ----
mdl = cp_models.CellposeModel(gpu=True, device=torch.device("cuda:0"))
print("model device:", mdl.device)

def run_eval(vol):
    out = mdl.eval(vol, z_axis=0, batch_size=BATCH, do_3D=False, stitch_threshold=0.5)
    return out[0] if isinstance(out, (list, tuple)) else out   # robust to eval() return arity

# warmup (compiles kernels — not timed)
_ = run_eval(read_volume(0)[:, ::DS, ::DS])

frames = list(range(0, min(N_FRAMES, shape[0])))
tsum, ndet = 0.0, 0
for t in frames:
    vol = read_volume(t)[:, ::DS, ::DS]
    t0 = time.time()
    masks = run_eval(vol)
    dt = time.time() - t0
    tsum += dt; n = int(masks.max()); ndet += n
    print(f"  t={t}: {dt:.2f}s  {n} dets", flush=True)

spf = tsum / len(frames)
gpu0 = torch.cuda.get_device_name(0)
print(f"\n=== RESULT: DS={DS}  {spf:.2f} s/frame  {ndet/len(frames):.1f} dets/frame  (GPU: {gpu0}) ===")

# ---- projection: hidden test ~13x visible frame count, datasets split across GPUs ----
n_vis = sum(json.load(open(os.path.join(TEST_DIR, d, "0", "zarr.json")))["shape"][0]
            for d in os.listdir(TEST_DIR) if d.endswith(".zarr"))
hidden = n_vis * 13
ngpu = max(torch.cuda.device_count(), 1)
serial_h = hidden * spf / 3600
print(f"visible frames: {n_vis}  ->  est. hidden: {hidden}")
print(f"projected rerun: serial {serial_h:.1f}h  ->  /{ngpu} GPU(s) = {serial_h/ngpu:.1f}h   (cap 12h)")
