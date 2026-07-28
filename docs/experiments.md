# Experiments

Every approach tried, with its verdict. Each lives on its own branch, branched from `master`
so it inherits `src/` and can be run and scored identically.

Numbers here are lenient edge-Jaccard on `6bba_12665c0e` unless stated otherwise. See
[results.md](results.md) for the comparison tables and [metric.md](metric.md) for what the
score means.

---

## Why the best pipeline is not the submitted pipeline

The competition is a **rerun code competition** with a **12-hour execution cap** and no
internet. Cellpose-SAM inference at ~45 min/dataset extrapolates to roughly **11 hours** on
the hidden test set — inside the cap on paper, with no margin for a slower machine, a larger
hidden set, or a single retry.

So two pipelines exist, and both numbers are honest:

| | pipeline | score | runtime |
|---|---|---|---|
| **`master`** | Cellpose-SAM + motile | **0.864 local / 0.800 on the submission sets** | ~11 h rerun |
| **`dog-peaks-submission`** | DoG blobs + windowed motile | **LB 0.748** | ~4 min rerun |

---

## `dog-peaks-submission` — the pipeline that shipped

**Detection:** Difference-of-Gaussians blobs + `skimage.peak_local_max`. Pure scipy/skimage —
no Cellpose, no torch, no 1.2 GB of weights. Parameters: XY mean-pool `DS=4`, sigmas
`(1, 1.8, 3)`, `K=1.6`, `THR_PCT=90`, NMS at 4 µm, `MAX_DET=4000`/frame, centre-of-mass refine.

**Linking:** the same motile ILP, but solved in **overlapping windows** (`WINDOW_CORE=20`,
`PAD=5`) so runtime is linear in movie length instead of superlinear. Verified edge-identical
to the monolithic solve on the same input.

**Robustness:** per-dataset and per-frame checkpointing so a rerun resumes; and if `motile`
fails to install offline it silently falls back to a scipy LAP linker, so the notebook can
never fail to emit a valid CSV.

**Result:** LB **0.741**, then **0.748** with divisions. Commits in minutes rather than hours,
which is what made iteration possible at all.

**Its ceiling is over-detection.** DoG over-detects 8× on the dense `6bba` sets, and those
spurious detections steal links from real successors — see
[results.md](results.md#where-the-remaining-edge-errors-come-from). NMS de-duplication was
tested and rejected: it helps the over-detected sets and regresses the sparse ones.

---

## `experiments/cotracker` — point tracking as a motion prior

The idea: track cells the way an eye follows a moving dot, rather than matching them frame by
frame. CoTracker3 predicts each cell's next-frame XY position, and that prediction is used as
the motile edge cost instead of raw distance.

**Result: 0.892 — the highest raw score of anything tried.** But it takes ~55 min per dataset,
which is worse than Cellpose on the very axis that already disqualified Cellpose. Kept for the
record; revisit only if the runtime can be cut substantially.

Note the checkpoint (`scaled_offline.pth`, 102 MB) is not committed — it exceeds GitHub's file
size limit. Download it from the CoTracker repository.

---

## `experiments/learned-edge` — a learned edge classifier

Replace the geometric edge cost with a learned one: a gradient-boosted classifier over motion
**and appearance** features (volume and intensity read from the Cellpose masks), turned into a
motile cost as `cost = -log(p)`.

- Grouped AUC **0.94 → 0.98**, and an end-to-end score of ~0.905 — but with mild leakage.
- Evaluated honestly with a 70/30 split **by lineage** (`heldout_eval.py`): learned **83.3%**
  versus plain 3D distance **81.5%**. A real but modest **+1.8%**.
- Most important single feature: `vol_ratio` — the volume ratio between the two endpoints.

**Verdict:** the finding is that **3D distance is already a very strong prior**. There is less
headroom in the linking cost than one would expect.

---

## `experiments/trackastra` — a learned transformer linker

[Trackastra](https://github.com/weigertlab/trackastra) learns associations directly. The
blocker: all public checkpoints are **2D only** (`ctc`, `general_2d`,
`general_2d_w_SAM2_features`); feeding 3D data raises `ValueError: Expected 2D data`.

Since the `.geff` lineages are ready-made 3D training labels, a 3D model was trained from
scratch (`ndim=3`, `regionprops2` 11-feature, `d_model=256`, 6+6 layers) on Apple MPS. It
produces a `from_folder`-ready run directory and runs end-to-end on the Cellpose masks.

**Verdict: parked.** On an identical candidate-edge set (17,262 edges, containing 93.7% of all
GT links), the checkpoint at ~epoch 5 of 100 scored:

| | AUC |
|---|---|
| Trackastra learned weight | **0.673** |
| plain 3D distance | **0.798** |

The learned weight loses to a distance baseline, and the weights are badly calibrated (max
0.817, only 1.6% above 0.5). End-to-end greedy tracking scored **0.023**.

Two things to know before picking this back up:

1. **The re-test criterion:** weight AUC must exceed **0.80** to beat distance and **0.90** to
   clearly help. Re-run the candidate-edge AUC check on each new checkpoint.
2. **A bug in the library:** `trackastra/tracking/tracking.py::track_greedy` has its
   `add_nodes_from(...)` call commented out, so it silently **drops every unlinked detection**
   (454 of 8,920 nodes kept). Any real submission must re-emit all detections as nodes.
   Per-frame labels are contiguous `1..n`, so mapping `(time, label) → global centroid index`
   is exact.
3. **Domain gap:** the model was trained and validated on ground-truth `TRA` masks, but
   inference runs on Cellpose masks.

If resumed: raise `div_upweight` from 2 to 10–20 (divisions are Trackastra's unique advantage
over motile), train longer, and consider training on Cellpose-style detections. When it beats
distance, integrate it as `cost = -log(weight)` into `track_motile.py`'s pruning — **not**
via Trackastra's own greedy/ILP, because of the node-drop bug.

The vendored upstream trainer is not committed here; the run used the trackastra repository's
own training script with the config in `experiments/trackastra/`.

---

## Divisions

The metric awards up to `+0.1` for divisions, and `master` currently earns **0** of it
(`MaxChildren(1)` emits no divisions at all). This was worked on hard; here is what was learned.

### Geometric divisions fail — proven, not assumed

motile can emit divisions directly via `Split` cost + `MaxChildren(2)`. Sweeping `DIVCOST` on
`6bba_12665c0e` (3 GT divisions, all of them detected) caught at most **1 of 3**, and only by
accepting **58 false splits** (`div_jac ≈ 0.016`).

The root cause was measured:

| edge type | separation |
|---|---|
| real division parent → daughter | **4.9 – 8.6 µm** |
| normal frame-to-frame continuity | 2.4 µm (median) |
| **over-detection doublet "split"** | **1 – 2 µm** |

A doublet split is *cheaper* than a real division. Geometry therefore ranks true divisions
**worst-first**, and no single penalty value separates them. The knob exists and works; the
signal is simply not there.

### The signal is temporal

Per-frame brightness of dividing nuclei is inconsistent — brighter in one dataset, dimmer in
another, so it flips sign. The reliable signal is the **1 → 2 transition**: centred on the
parent, one nucleus at `t-1`/`t` becomes two symmetric daughters at `t+1`, while negatives
stay 1 → 1 even with neighbours nearby. The model input must be a temporal stack.

### `experiments/division-cnn` — a 3D CNN on 3-frame crops

**Crop spec:** a 3-frame `[t-1, t, t+1]` stack centred on the nucleus, per-frame normalised by
that frame's p99.5, shape `(3, 16, 64, 64)` = 3 channels × (Z, Y, X). Label = 1 if the GT node
has ≥2 children. Centre plus shift augmentation bridges GT-centred training against
Cellpose-centred inference (~2 µm off).

Divisions are rare (~33 across 35 datasets, 0–4 per dataset), so **balanced batch sampling was
essential**.

**Trained** on Kaggle (single GPU, 60 epochs / 446 steps, 2,361 s ≈ 39 min): best validation
**AP = 0.480** against a go/no-go bar of ~0.35.

**Wired into the shipped pipeline:** candidate parents (≥2 next-frame children, daughter pair
separated by 3–14 µm — which excludes 1–2 µm over-segmentation doublets) → CNN `P(divide)` →
node attribute → `MaxChildren(2)` + `Split(weight=-25, attribute="div_score", constant=15)`.
So the split cost is `-25·P + 15`: suppressed at `P=0`, rewarded at `P=1`.

**Verdict: divisions are tapped, and the model earns almost no division credit.**

Shipping it moved the leaderboard 0.741 → **0.748**. But a threshold sweep against local
ground truth showed where that came from:

- Best local configuration `DIV_MIN_P = 0.90`: official-metric proxy 0.7086 → 0.7139.
- Nearly all of it is **edge** recovery (0.7086 → 0.7135) — `MaxChildren(2)` lets daughters
  re-attach to their true parents. `division_jaccard` peaks at **0.005**, contributing +0.0005.
- On the two zero-division `44b6` sets the model emits **56–204 false splits**, even at
  `MIN_P=0.95`. On `6bba` it catches **1 of 3** divisions at any threshold.

**Why AP=0.48 did not transfer:** it was trained on GT-centred single nuclei, with negatives
drawn from GT non-dividing nodes. At inference it sees the *detector's* over-detection doublets
— two detections ~3 µm apart on one nucleus — which look exactly like a 1→2 split. Those
negatives were never in training, because GT has one node per nucleus.

**Keep divisions on** at `DIV_MIN_P = 0.9`: the edge recovery is free, and false divisions are
harmless because `division_jaccard ≥ 0` and is weighted only 0.1×. Fixing the model properly
requires retraining with **detector-based hard negatives** mined from DoG/Cellpose
over-detections — GPU time, uncertain payoff, and still capped at `+0.1`. Low return compared
with the edge term, which is ~8× larger.

---

## Kaggle submission mechanics

Notes that cost real iterations to learn.

**It is a rerun competition.** Submit a notebook; Kaggle re-executes it against a hidden test
set. A precomputed CSV attached as a dataset and copied by a trivial notebook fails with
*"incorrect format"* even when the CSV validates perfectly against the official sample — the
rerun's test folder is not the four public test datasets. The notebook must `os.listdir` the
competition test directory at runtime and generate rows from what it finds.

**Internet is off.** `cellpose` and `motile` are not preinstalled and must be attached as
offline pip-wheel datasets:

- `pip download cellpose motile -d wheels`, then `pip install --no-index --find-links=...`.
- Offline `motile` **works** — it resolves to `ilpy` + `pyscipopt` wheels with SCIP bundled,
  so there is no native build.
- Cellpose weights (`cpsam`, ~1.2 GB) must be attached as a dataset too and copied into
  `~/.cellpose/models` before `CellposeModel()` is constructed.

**The numpy trap — this cost three iterations.** Never let pip move numpy or scipy in a Kaggle
kernel. Installing or pinning numpy downgrades Kaggle's base install and leaves a version skew
(`numpy/strings` from one version, `umath` from another) that fails with
`ImportError: cannot import name '_center' from numpy._core.umath`. But simply removing numpy
from the wheel set gives `ResolutionImpossible`, because the dependencies want a different
numpy than the base.

The fix: detect the base versions at build time, run
`pip download cellpose motile "numpy=={ver}" "scipy=={ver}"` so pip resolves *older dependency
versions* that are compatible with the base numpy, then **delete the numpy/scipy wheels** and
`pip install --no-index` the rest. numpy is never touched, so there is no skew and no conflict.

Also: `pip download` only downloads — you must `pip install` before importing. And do not pass
`-q`, or batch-mode errors are invisible.
