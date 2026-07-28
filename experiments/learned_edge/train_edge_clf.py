#!/usr/bin/env python3
"""
Route B, step 1 — is there a learnable signal?

Trains a small classifier to distinguish a REAL cell-to-cell link from a SPURIOUS
candidate, using motion + APPEARANCE features (cell volume, brightness, shape from the
Cellpose masks) that pure geometry ignores. Validated by GT lineage (no leakage).
Reports AUC for distance-only vs full features — if full >> distance, appearance helps.

Isolated experiment. Writes  data/cellpose/<id>/features.npz  (per-detection features).
    python3 experiments/learned_edge/train_edge_clf.py 6bba_12665c0e
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np
import zarr
from scipy import ndimage as ndi
import baseline as B
import score as S

SCALE = np.array([1.625, 0.40625, 0.40625]); GATE = 15.0
arg = sys.argv[1] if len(sys.argv) > 1 else "6bba_12665c0e"
ds_id, zpath, gpath, split = B.resolve(arg)
cdir = B.cellpose_dir(ds_id)
d = np.load(f"{cdir}/centroids.npz")
t = d["t"].astype(int); zyx = np.stack([d["z"], d["y"], d["x"]], 1); pos = zyx * SCALE
N = len(t); T = int(t.max()) + 1
import json
DS = int(json.load(open(f"{cdir}/meta.json"))["ds"])
masks = np.load(f"{cdir}/masks.npy")
img = zarr.open(zpath, mode="r")["0"]

# ---- per-detection appearance features: volume, mean & max intensity, z-extent ----
feats = np.zeros((N, 3), float)
gi = 0
for tt in range(T):
    m = masks[tt]; n = int(m.max())
    if n == 0:
        continue
    vimg = np.asarray(img[tt])[:, ::DS, ::DS].astype(np.float32)
    idx = np.arange(1, n + 1)
    vol = ndi.sum(np.ones_like(m, np.float32), m, idx)
    meanI = ndi.mean(vimg, m, idx)
    maxI = ndi.maximum(vimg, m, idx)
    for k in range(n):
        feats[gi] = [vol[k], meanI[k], maxI[k]]; gi += 1
np.savez(f"{cdir}/features.npz", feats=feats)
print(f"{ds_id}: per-detection features {feats.shape} -> features.npz", flush=True)

# ---- match Cellpose detections to GT, build positive/negative training edges ----
gtn, gte = S.load_geff(gpath)
pnodes = [dict(node_id=int(i), t=int(t[i]), z=float(zyx[i, 0]), y=float(zyx[i, 1]), x=float(zyx[i, 2])) for i in range(N)]
p2g = S.match_nodes(pnodes, gtn); g2p = {v: k for k, v in p2g.items()}
byt = {ti: np.where(t == ti)[0] for ti in range(T)}
gt_out = {}
for a, b in gte:
    gt_out.setdefault(int(a), []).append(int(b))

def edge_feat(i, j):
    dz, dy, dx = pos[j] - pos[i]
    fu, fv = feats[i], feats[j]
    return [np.linalg.norm([dz, dy, dx]), abs(dz), abs(dy), abs(dx),
            abs(fu[0] - fv[0]), fu[0] / (fv[0] + 1), abs(fu[1] - fv[1]), abs(fu[2] - fv[2])]

X, y, groups = [], [], []
for U, children in gt_out.items():
    u = g2p.get(U)
    if u is None:
        continue
    for V in children:
        v = g2p.get(V)
        if v is None:
            continue
        X.append(edge_feat(u, v)); y.append(1); groups.append(U)          # real link
        for w in byt.get(t[u] + 1, []):                                    # spurious candidates
            w = int(w)
            if w != v and np.linalg.norm(pos[w] - pos[u]) <= GATE:
                X.append(edge_feat(u, w)); y.append(0); groups.append(U)
X = np.array(X); y = np.array(y); groups = np.array(groups)
print(f"training edges: {len(y)}  ({int(y.sum())} real, {len(y)-int(y.sum())} spurious)", flush=True)

# ---- train: distance-only vs full features, grouped by lineage (no leakage) ----
try:
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
except ImportError:
    sys.exit("scikit-learn not installed:  python3 -m pip install scikit-learn")
tr, va = next(GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=0).split(X, y, groups))
names = ["dist", "dz", "dy", "dx", "d_vol", "vol_ratio", "d_meanI", "d_maxI"]
for tag, cols in [("distance-only", [0]), ("FULL (motion+appearance)", list(range(len(names))))]:
    clf = GradientBoostingClassifier(random_state=0).fit(X[tr][:, cols], y[tr])
    auc = roc_auc_score(y[va], clf.predict_proba(X[va][:, cols])[:, 1])
    print(f"  {tag:28s} val AUC = {auc:.3f}", flush=True)
    if len(cols) > 1:
        for nm, imp in sorted(zip(names, clf.feature_importances_), key=lambda z: -z[1])[:6]:
            print(f"      {nm:10s} {imp:.2f}")
