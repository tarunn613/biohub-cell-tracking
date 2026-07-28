# =====================================================================
# Phase C1 — TRAIN the division 3D CNN (paste as a Kaggle notebook cell).
# Trains P(divide) from a 3-frame [t-1,t,t+1] nucleus stack over ALL train
# datasets (GT geff = labels), then saves div_cnn.pt for the submit notebook.
#
# Deps: zarr + torch only (NO cellpose/motile — labels come from GT nodes).
# RUNS ON CPU OR GPU (auto-detected). Turn GPU ON for the fastest run.
#   * GPU (T4): training is ~minutes; the wall-time is dominated by crop
#     EXTRACTION (reading the 80GB train set, I/O bound). Fits well under 90 min.
#   * CPU: no GPU quota used; uses all cores, ~30-60 min.
# DIV_DS_ONLY (default on): extract crops ONLY from datasets that contain a
#   division. Bounds extraction I/O (opens ~30-50 dense sets, not all) so a GPU
#   session fits the 90-min budget, and gives HARDER negatives (non-dividing
#   nuclei from the same embryos where divisions occur).
# Tunables via env: EPOCHS, STEPS_CAP, MAX_NEG, MAX_DS (0=all), DIV_DS_ONLY,
# and for LOCAL testing BIOHUB_TRAIN_DIR / BIOHUB_OUT.
#
# AFTER it finishes: "Save Version" -> the output div_cnn.pt becomes a dataset you
# attach to the SUBMIT notebook (Phase C2) for offline inference.
# =====================================================================
import os, json, time
import numpy as np
import torch
import torch.nn as nn

# ---------------- config ----------------
COMP = "/kaggle/input/competitions/biohub-cell-tracking-during-development"
TRAIN_DIR = os.environ.get("BIOHUB_TRAIN_DIR") or os.path.join(COMP, "train")
OUT = os.environ.get("BIOHUB_OUT") or ("/kaggle/working" if os.path.isdir("/kaggle/working") else ".")
CZ, CY, CX = 16, 64, 64          # crop (Z,Y,X) full-res voxels
MAX_NEG = int(os.environ.get("MAX_NEG", "9000"))   # global cap on negatives (RAM ~ MAX_NEG*0.4MB fp16)
MAX_DS = int(os.environ.get("MAX_DS", "0"))        # 0 = all datasets (set small for a quick test)
DIV_DS_ONLY = os.environ.get("DIV_DS_ONLY", "1") != "0"   # crop only from datasets that HAVE a division
BS = 32
VAL_FRAC = 0.2                   # fraction of DATASETS held out for validation
rng = np.random.default_rng(0)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(os.cpu_count() or 4)           # use all CPU cores (matters when DEV=cpu)
_gpu = DEV.type == "cuda"
EPOCHS = int(os.environ.get("EPOCHS", "60" if _gpu else "40"))         # GPU is cheap -> train longer
STEPS_CAP = int(os.environ.get("STEPS_CAP", "600" if _gpu else "150")) # cap steps/epoch (bounds CPU wall-time)
print(f"device={DEV}  threads={torch.get_num_threads()}  epochs={EPOCHS}  "
      f"steps/epoch<={STEPS_CAP}  max_neg={MAX_NEG}  div_ds_only={DIV_DS_ONLY}")

try:
    import zarr
except ImportError:
    os.system("pip -q install zarr")
    import zarr
try:
    import blosc2                      # preinstalled on Kaggle; version-independent chunk reads
    HAVE_BLOSC = True
except ImportError:
    HAVE_BLOSC = False                 # local fallback -> read images via the zarr lib


def open_image(zp):
    """Return (read_frame(t)->float32 (Z,Y,X), T). blosc2 direct-chunk read on Kaggle
    (same as the submit pipeline), zarr-lib fallback locally."""
    meta = json.load(open(os.path.join(zp, "0", "zarr.json")))
    shape = tuple(meta["shape"]); dtype = np.dtype(meta["data_type"]); T = shape[0]
    if HAVE_BLOSC:
        def rd(t):
            with open(os.path.join(zp, "0", "c", str(t), "0", "0", "0"), "rb") as f:
                raw = f.read()
            return np.frombuffer(blosc2.decompress(raw), dtype=dtype).reshape(shape[1:]).astype(np.float32)
    else:
        arr = zarr.open(zp, mode="r")["0"]
        def rd(t):
            return np.asarray(arr[t]).astype(np.float32)
    return rd, T

# ---------------- data discovery ----------------
def find_train_sets():
    if not os.path.isdir(TRAIN_DIR):
        print("!! no train dir at", TRAIN_DIR, "— listing", COMP)
        print(os.listdir(COMP) if os.path.isdir(COMP) else "comp dir missing")
        raise SystemExit
    files = os.listdir(TRAIN_DIR)
    zarrs = sorted(f[:-5] for f in files if f.endswith(".zarr"))
    sets = [z for z in zarrs if (z + ".geff") in files]
    print(f"train dir: {len(zarrs)} zarr, {len(sets)} with matching .geff")
    if not sets:
        print("sample listing:", files[:8]); raise SystemExit("no zarr+geff pairs found")
    return sets

# ---------------- crop extraction ----------------
def load_geff(gp):
    rd = lambda p: np.asarray(zarr.open(os.path.join(gp, p), mode="r"))
    ids = rd("nodes/ids")
    t, z, y, x = (rd(f"nodes/props/{k}/values") for k in "tzyx")
    from collections import defaultdict
    ch = defaultdict(list)
    for a, b in rd("edges/ids"):
        ch[int(a)].append(int(b))
    nodes = {int(i): (int(tt), float(zz), float(yy), float(xx))
             for i, tt, zz, yy, xx in zip(ids, t, z, y, x)}
    divp = {p for p, c in ch.items() if len(c) >= 2}
    return nodes, divp

def crop3d(vol, z, y, x):
    Z, Y, X = vol.shape
    out = np.zeros((CZ, CY, CX), np.float32)
    def ax(c, C, S):
        lo = int(round(c)) - C // 2; hi = lo + C
        s0, s1 = max(lo, 0), min(hi, S)
        return slice(s0, s1), slice(s0 - lo, s0 - lo + (s1 - s0))
    sz, dz = ax(z, CZ, Z); sy, dy = ax(y, CY, Y); sx, dx = ax(x, CX, X)
    out[dz, dy, dx] = vol[sz, sy, sx]
    return out

def extract(sets):
    from collections import defaultdict
    # pass 1 (cheap): read geffs only, collect positive + candidate-negative node refs
    nodes_of, pos_refs, neg_refs = {}, [], []
    for di, idv in enumerate(sets):
        nodes, divp = load_geff(os.path.join(TRAIN_DIR, idv + ".geff"))
        nodes_of[di] = nodes
        keep_neg = (len(divp) > 0) or not DIV_DS_ONLY     # negatives only from div-containing sets
        for n in nodes:
            if n in divp:
                pos_refs.append((di, n))
            elif keep_neg:
                neg_refs.append((di, n))
        print(f"  scan [{di+1}/{len(sets)}] {idv}: {len(divp)} div", flush=True)
    # keep ALL positives; globally subsample negatives to the RAM budget (unbiased)
    if len(neg_refs) > MAX_NEG:
        sel = rng.choice(len(neg_refs), size=MAX_NEG, replace=False)
        neg_refs = [neg_refs[i] for i in sel]
    print(f"  -> {len(pos_refs)} positives, {len(neg_refs)} negatives")
    by_ds = defaultdict(list)
    for di, n in pos_refs: by_ds[di].append((n, 1))
    for di, n in neg_refs: by_ds[di].append((n, 0))
    # pass 2: read images per dataset (frame cache), extract temporal stacks in fp16
    crops, labels, ds_of = [], [], []
    for di in sorted(by_ds):
        rd, T = open_image(os.path.join(TRAIN_DIR, sets[di] + ".zarr"))
        nodes = nodes_of[di]; fcache = {}
        def frame(tt):
            tt = min(max(tt, 0), T - 1)
            if tt not in fcache:
                v = rd(tt); fcache[tt] = (v, max(np.percentile(v, 99.5), 1.0))
            return fcache[tt]
        for n, lab in by_ds[di]:
            t, z, y, x = nodes[n]
            st = []
            for tt in (t - 1, t, t + 1):
                v, s = frame(tt); st.append(crop3d(v, z, y, x) / s)
            crops.append(np.stack(st, 0).astype(np.float16)); labels.append(lab); ds_of.append(di)
        print(f"  crop [{di+1}] {sets[di]}: {len(by_ds[di])} crops  (total {len(crops)})", flush=True)
    return np.stack(crops), np.array(labels, np.int64), np.array(ds_of, np.int64)

# ---------------- model ----------------
class Div3DCNN(nn.Module):
    def __init__(self, ch=(16, 32, 64)):
        super().__init__()
        c0 = 3; blocks = []
        for c in ch:
            blocks += [nn.Conv3d(c0, c, 3, padding=1), nn.BatchNorm3d(c),
                       nn.ReLU(inplace=True), nn.MaxPool3d(2)]; c0 = c
        self.features = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.AdaptiveAvgPool3d(1), nn.Flatten(),
                                  nn.Dropout(0.3), nn.Linear(c0, 1))
    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)

def augment(x):
    for d in (-1, -2, -3):
        if torch.rand(1).item() < 0.5: x = x.flip(d)
    x = x * (0.85 + 0.3 * torch.rand(x.size(0), 1, 1, 1, 1, device=x.device))
    sy, sx = int(torch.randint(-4, 5, (1,))), int(torch.randint(-4, 5, (1,)))
    return torch.roll(x, shifts=(sy, sx), dims=(-2, -1))

def average_precision(y, p):
    o = np.argsort(-p); y = y[o]
    tp = np.cumsum(y); fp = np.cumsum(1 - y)
    prec = tp / np.maximum(tp + fp, 1); rec = tp / max(y.sum(), 1)
    ap, prev = 0.0, 0.0
    for r, pr in zip(rec, prec): ap += (r - prev) * pr; prev = r
    return float(ap)

# ---------------- balanced training ----------------
def train(crops, labels, ds_of):
    nds = int(ds_of.max()) + 1
    # STRATIFIED dataset-level split: hold out VAL_FRAC of the POSITIVE-containing datasets
    # (never all of them) and VAL_FRAC of the negative-only datasets, so both sides have
    # positives and val divisions come from unseen embryos.
    pos_ds = sorted({int(d) for d, l in zip(ds_of, labels) if l == 1})
    neg_ds = [d for d in range(nds) if d not in set(pos_ds)]
    val_ds = set()
    if len(pos_ds) >= 2:
        k = min(len(pos_ds) - 1, max(1, round(len(pos_ds) * VAL_FRAC)))
        val_ds |= set(rng.choice(pos_ds, size=k, replace=False).tolist())
    if neg_ds:
        val_ds |= set(rng.choice(neg_ds, size=max(1, round(len(neg_ds) * VAL_FRAC)), replace=False).tolist())
    val = np.array([int(d) in val_ds for d in ds_of])
    tr = ~val
    pos_idx = np.where((labels == 1) & tr)[0]; neg_idx = np.where((labels == 0) & tr)[0]
    assert len(pos_idx) > 0, "no positives in train split — check data"
    print(f"\ntrain {tr.sum()} (pos {len(pos_idx)}) | val {val.sum()} (pos {int(labels[val].sum())})  "
          f"pos_datasets={len(pos_ds)} held-out={sorted(val_ds)}  dev={DEV}")
    X = torch.from_numpy(crops)                         # fp16 on CPU; .float() per batch on GPU
    Y = torch.tensor(labels, dtype=torch.float32)
    model = Div3DCNN().to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()                      # balanced batches => no pos_weight
    half = BS // 2; steps = max(1, min(STEPS_CAP, len(neg_idx) // half)); best = 0.0
    print(f"steps/epoch={steps}  (cap {STEPS_CAP})")
    for ep in range(EPOCHS):
        model.train(); rng.shuffle(neg_idx); tot = 0.0; t_ep = time.time()
        for s in range(steps):
            nb = neg_idx[s*half:(s+1)*half]
            pb = rng.choice(pos_idx, size=half, replace=True)   # oversample positives -> 50/50
            idx = np.concatenate([pb, nb])
            xb = augment(X[idx].to(DEV).float()); yb = Y[idx].to(DEV)
            opt.zero_grad(); loss = lossf(model(xb), yb); loss.backward(); opt.step()
            tot += loss.item()
        if ep == 0:                                             # ETA after the first epoch
            dt = time.time() - t_ep
            print(f"  epoch 1: {dt:.1f}s  ->  ~{dt*EPOCHS/60:.0f} min for {EPOCHS} epochs", flush=True)
        if (ep + 1) % 5 == 0 or ep == EPOCHS - 1:
            model.eval()
            with torch.no_grad():
                p = torch.sigmoid(torch.cat([model(X[i:i+64].to(DEV).float()).cpu()
                                             for i in range(0, len(X), 64)])).numpy()
            has_val_pos = bool(val.sum()) and int(labels[val].sum()) > 0
            ap_v = average_precision(labels[val], p[val]) if has_val_pos else float("nan")
            ap_t = average_precision(labels[tr], p[tr])
            sel = ap_v if has_val_pos else ap_t        # no val positives -> select on train AP so we still save
            print(f"ep{ep+1:3d} loss={tot/steps:.3f}  AP(train)={ap_t:.3f}  AP(val)={ap_v:.3f}", flush=True)
            if sel >= best:
                best = sel; torch.save(model.state_dict(), os.path.join(OUT, "div_cnn.pt"))
    json.dump(dict(crop=[CZ, CY, CX], frames=3, norm="per_frame_p99.5", best_val_ap=best),
              open(os.path.join(OUT, "div_cnn_config.json"), "w"))
    print(f"\nBEST val AP={best:.3f}  ->  saved {OUT}/div_cnn.pt (+ config)")

# ---------------- run (executes in a Kaggle cell; skipped on import for local tests) ----------------
if __name__ == "__main__":
    t0 = time.time()
    sets = find_train_sets()
    if MAX_DS: sets = sets[:MAX_DS]
    print(f"extracting crops from {len(sets)} datasets ...")
    crops, labels, ds_of = extract(sets)
    print(f"\nextracted {len(crops)} stacks: {int(labels.sum())} pos / {int((labels==0).sum())} neg  "
          f"shape {crops.shape}  ({time.time()-t0:.0f}s)")
    train(crops, labels, ds_of)
    print(f"total {time.time()-t0:.0f}s")
