# A learned edge classifier

**Honest held-out gain: +1.8%. The real finding is that 3D distance is already a very strong
prior.**

## The idea

`master` links cells with a purely geometric cost — `EdgeDistance` in physical microns.
Replace it with a *learned* cost: train a gradient-boosted classifier to predict
`P(this candidate edge is a real link)` from motion **and appearance** features, then feed
`cost = -log(p)` into the same motile ILP with the same node pruning.

Appearance is what geometry cannot see: the Cellpose masks give per-detection volume and
intensity, so the classifier can notice that a candidate "link" joins a large nucleus to a
tiny fragment.

## Result

| | Score |
|---|---|
| Grouped AUC | 0.94 → 0.98 |
| End-to-end lenient edge-Jaccard | ~0.905 *(mild leakage — see below)* |
| **Honest held-out, 70/30 split by lineage** | **83.3% vs 81.5% for plain distance** |

The `0.905` is not trustworthy: candidate edges from the same lineage appear in both the
training and evaluation sets. `heldout_eval.py` splits **by lineage** so no cell contributes
to both sides. That gives the honest number: **+1.8%**.

Most important single feature: `vol_ratio`, the volume ratio between the two endpoints.

**Verdict.** A real but modest gain for a lot of added machinery, and it needs ground truth to
train — which the sparse annotations make awkward to scale. The transferable lesson is the
negative one: in 3D, with correct anisotropic scaling, plain distance already captures most of
the available signal. That reframed later work away from "improve the edge cost" and toward
detection quality, which is where the ceiling actually sits.

## Scripts

Run in order; all require cached Cellpose detections from `src/detect_cellpose.py`.

```bash
python3 experiments/learned_edge/train_edge_clf.py 6bba_12665c0e
```
Extracts motion + appearance features from the masks, trains the classifier, reports grouped
AUC, and writes `data/cellpose/<id>/features.npz`.

```bash
python3 experiments/learned_edge/track_learned.py 6bba_12665c0e
```
Feeds `cost = -log(p)` into motile (weighted by `COSTW`) with the same `NODE_REWARD=8`
pruning as `master`. Writes `tracks_learned.csv`.

```bash
python3 experiments/learned_edge/heldout_eval.py 6bba_12665c0e
```
The honest evaluation — 70/30 split by lineage, comparing learned cost against plain distance
on held-out GT links:

```
  distance  motile: held-out GT links recovered = 225/276 = 81.5%
  learned   motile: held-out GT links recovered = 230/276 = 83.3%
```

Needs `scikit-learn` (not in the base `requirements.txt`):

```bash
python3 -m pip install scikit-learn
```
