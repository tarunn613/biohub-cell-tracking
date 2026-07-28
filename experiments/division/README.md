# Cell divisions — a 3D CNN on 3-frame crops

**Shipped: leaderboard 0.741 → 0.748. But almost all of that gain was edge recovery, not
division credit. Divisions are tapped; the model itself is precision-limited.**

The metric awards up to `+0.1 × division_jaccard`, and `master` earns none of it
(`MaxChildren(1)` emits no divisions at all). This is the attempt to claim that term.

---

## 1. Geometric divisions fail — measured, not assumed

motile can emit divisions directly: `MaxChildren(2)` plus a `Split` cost. Sweeping `DIVCOST`
on `6bba_12665c0e` (3 GT divisions, all of them detected) caught at most **1 of 3**, and only
by accepting **58 false splits** — `div_jaccard ≈ 0.016`.

The reason showed up immediately once the distances were measured:

| edge type | separation |
|---|---|
| real division, parent → daughter | **4.9 – 8.6 µm** |
| normal frame-to-frame continuity | 2.4 µm (median) |
| **over-detection doublet "split"** | **1 – 2 µm** |

A doublet split is *cheaper* than a real division. Geometry therefore ranks true divisions
**worst-first**, and no single penalty value can separate them. The knob works fine; the
signal simply is not in the geometry.

## 2. The signal is temporal

Per-frame brightness of dividing nuclei is not reliable — parents are brighter in one dataset
and dimmer in another, so the sign flips. What *is* reliable is the **1 → 2 transition**:
centred on the parent, one nucleus at `t-1`/`t` becomes two symmetric daughters at `t+1`,
while negatives stay 1 → 1 even with neighbours crowding around.

![dividing vs non-dividing nuclei](figs/pos_vs_neg_fair.png)

So the model input has to be a temporal stack, not a single frame.

## 3. The model

**Crop spec:** 3-frame `[t-1, t, t+1]` stack centred on the nucleus, normalised **per frame**
by that frame's p99.5, shape `(3, 16, 64, 64)` = 3 channels × (Z, Y, X). Label = 1 if the GT
node has ≥2 children. Centre plus shift augmentation bridges GT-centred training against
Cellpose-centred inference (~2 µm off).

Divisions are rare — ~33 across 35 datasets, 0–4 per dataset — so **balanced batch sampling
was essential**, not an optimisation.

**Trained** on Kaggle (single GPU, 60 epochs / 446 steps, 2,361 s ≈ 39 min):
best validation **AP = 0.480**, against a pre-agreed go/no-go bar of ~0.35. Train AP → 0.80.

## 4. Wiring into the pipeline

In `submission/cells/peaks_pipeline.py` on the [`dog-peaks-submission`](../../submission/README.md) branch:

1. **Candidates** — a parent with ≥2 next-frame children *and* a daughter pair separated by
   3–14 µm (`DIV_SEPMIN`/`DIV_SEPMAX`). That range excludes the 1–2 µm over-segmentation
   doublets and bounds how many CNN calls are needed.
2. **Score** — full-resolution `[t-1, t, t+1]` crops with a rolling 3-frame cache, per-frame
   p99.5 normalisation, batched CPU inference; keep `P ≥ DIV_MIN_P`.
3. **Solve** — `P` becomes a node attribute, then `MaxChildren(2)` +
   `Split(weight=-25, attribute="div_score", constant=15)`. The split cost is `-25·P + 15`:
   suppressed at `P=0`, rewarded at `P=1`.

`torch` is preinstalled on Kaggle, so this needs no offline wheel. `BIOHUB_NO_DIV=1` is a kill
switch that restores exactly the no-division behaviour.

## 5. Result — and the honest reading

Shipping it moved the leaderboard **0.741 → 0.748**. A threshold sweep against local ground
truth shows where that `+0.007` actually came from:

| | official-metric proxy | source |
|---|---|---|
| divisions off | 0.7086 | — |
| best (`DIV_MIN_P = 0.90`) | 0.7139 | **+0.0053** |
| …of which edge recovery | 0.7086 → 0.7135 | **+0.0049** |
| …of which division credit | `div_jaccard` ≤ 0.005 | **+0.0005** |

Nearly all of it is `MaxChildren(2)` letting daughter cells **re-attach to their true parents**
— an edge-Jaccard gain that has nothing to do with detecting divisions. Edge TP went
804 → 819.

**Why AP = 0.48 did not transfer.** The model was trained on GT-centred single nuclei, with
negatives drawn from GT non-dividing nodes. At inference it sees the *detector's*
over-detection doublets — two detections ~3 µm apart on one real nucleus — which look exactly
like a 1 → 2 split. It never learned to reject them, because ground truth has one node per
nucleus, so those negatives were never in training. On the two zero-division `44b6` sets it
emits **56–204 false splits** even at `MIN_P = 0.95`; on `6bba` it catches **1 of 3** divisions
at any threshold.

**Verdict.** Keep divisions on at `DIV_MIN_P = 0.9` — the edge recovery is free, and false
divisions are harmless because `division_jaccard ≥ 0` and carries only a 0.1× weight. But the
division *model* earns roughly zero division credit. Fixing it needs a retrain with
**detector-based hard negatives** mined from DoG/Cellpose over-detections rather than GT nodes:
GPU time, uncertain payoff, and still capped at `+0.1`. The edge term is ~8× larger and has
more headroom.

---

## Scripts

```bash
python3 experiments/division/survey_divisions.py
```
Surveys `.geff` ground truth across datasets to find which ones actually contain divisions —
you cannot train on divisions you have not located. Writes `geff_survey.csv`.

```bash
python3 experiments/division/inspect_divisions.py 6bba_12665c0e
```
Renders each GT division so it can be eyeballed before any modelling. This is what showed
that single-frame brightness is not the signal. Writes PNGs to `figs/`.

```bash
python3 experiments/division/extract_crops.py
```
Two-pass temporal crop extractor → `crops/local_crops.npz` (git-ignored, ~69 MB).

```bash
python3 experiments/division/train_div_cnn.py
```
Local smoke test of the training loop on the extracted crops.

```bash
python3 experiments/division/kaggle_train_div_cnn.py
```
**The finished trainer.** Self-contained for a Kaggle notebook: two-pass extraction over the
mounted full train set → balanced 3D CNN → saves `div_cnn.pt` + `div_cnn_config.json`. This is
the one that produced the AP = 0.480 model.

`geff_survey.csv` is the division census used to pick training datasets.
