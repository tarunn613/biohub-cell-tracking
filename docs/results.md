# Results

All local numbers are **lenient edge-Jaccard** (`score.py`'s `edge_jac_matched`) — the
quantity the official scorer actually computes. See [metric.md](metric.md) for why the
"harsh" variant is a lower bound rather than the metric.

---

## 1. Score progression

Measured on `6bba_12665c0e`, the densest available ground truth (1,036 GT nodes, 998 GT edges,
3 divisions). Each row changes exactly one thing from the row above.

| # | Detection | Linking | Lenient | Δ |
|---|---|---|---|---|
| 1 | anisotropic peaks | LAP (Hungarian) | 0.548 | — |
| 2 | **Cellpose-SAM** | LAP (Hungarian) | 0.736 | **+0.188** |
| 3 | Cellpose-SAM | motile ILP, all detections forced | 0.790 | +0.054 |
| 4 | Cellpose-SAM | **motile ILP + node pruning** | **0.864** | **+0.074** |

Two thirds of the total gain came from the detector, one third from the linker — and within
the linker, most of it came from *allowing the solver to discard detections* rather than from
the global optimisation itself.

### Why pruning matters more than it sounds

Cellpose over-detects by roughly 15% (doublets — one nucleus segmented as two). Forcing all
8,920 detections into tracks means every doublet must be linked to something, and the solver
satisfies that by breaking real tracks apart. The visible symptom was a cell's marker flipping
colour mid-movie: the track had broken and restarted with a new id.

Lowering `NODE_REWARD` from 1000 to 8 makes it cheaper to leave a detection unselected than to
link it badly, and the solver drops ~1,700 of them:

| | forced (`NODE_REWARD=1000`) | pruned (`NODE_REWARD=8`) |
|---|---|---|
| nodes kept | 8,920 / 8,920 | 7,244 / 8,920 |
| edges | — | 7,002 |
| GT nodes matched | — | 976 / 1,036 |
| median track length | 5 frames | **26 frames** |
| GT links maintained | 75% | **87%** |
| identity switches | — | **0.9%** (`fp_matched = 8`) |
| lenient edge-Jaccard | 0.790 | **0.864** |

### Detection quality

| Detector | GT recall | Notes |
|---|---|---|
| anisotropic peaks (`baseline.py`) | 64% | scipy only, seconds per dataset |
| **Cellpose-SAM `cpsam`, 2D + Z-stitch, XY/2** | **95.6%** | ~45 min/dataset, cached |

![Cellpose vs classical peaks](../assets/detection_cellpose_vs_peaks.png)

---

## 2. Per-dataset scores on the submission datasets

Ground truth exists in `train/` for three of the four test ids, so those three can be scored
locally. Only `44b6_0b24845f` is genuinely blind.

| dataset | pred nodes | GT nodes | over-pred | lenient | harsh | GT div / caught |
|---|---|---|---|---|---|---|
| `6bba_05b6850b` | 5,654 | 861 | 6.6× | **0.896** | 0.137 | 0 / 0 |
| `44b6_0113de3b` | 28,685 | 52 | 552× | **0.800** | 0.001 | 0 / 0 |
| `6bba_05db0fb1` | 73,227 | 1,229 | 60× | **0.706** | 0.012 | 3 / 0 |
| `44b6_0b24845f` | — | *no GT* | — | — | — | — |
| **mean of 3** | | | | **0.800** | 0.050 | div_jac 0.0 |

The gap between lenient and harsh is entirely an artefact of sparse ground truth: the GT
annotates 52 cells in a volume holding ~25,000, so a dense detector's edges mostly land in
unannotated space. Per [metric.md](metric.md), the official scorer ignores those.

`6bba_05db0fb1` is the hard case in the submission set — 60× over-segmented and the only
submission dataset with divisions in its ground truth (3, none caught).

---

## 3. Leaderboard history

The submitted pipeline is the fast DoG-peaks path, not `master` — see
[experiments.md](experiments.md#why-the-best-pipeline-is-not-the-submitted-pipeline).

| Date | Pipeline | Local weighted base | **Leaderboard** |
|---|---|---|---|
| 2026-07-06 | DoG-peaks (`THR_PCT=97`) + windowed motile | 0.446 | **0.653** |
| 2026-07-06 | DoG-peaks (`THR_PCT=90`) + windowed motile | 0.689 | **0.741** |
| 2026-07-11 | + CNN-gated divisions (`MaxChildren(2)`) | — | **0.748** |

Doubling the detection count raised the score, which confirmed two things at once: the
over-prediction penalty really is mild, and detection recall really is the lever.

The `+0.007` from divisions is real but not what it looks like. Measured on local ground
truth, essentially all of it came from `MaxChildren(2)` letting daughter cells re-attach to
their true parents (edge TP 804 → 819), **not** from division credit — `division_jaccard`
peaked at 0.005, worth `+0.0005`. See [experiments.md](experiments.md#divisions).

---

## 4. Comparison of every linker tried

All on `6bba_12665c0e`, all against the same cached Cellpose detections, so the numbers are
directly comparable.

| Linker | Lenient | Runtime | Status |
|---|---|---|---|
| LAP (Hungarian, per frame pair) | 0.736 | ~2 s | baseline; 11× faster than motile |
| motile ILP, forced | 0.790 | ~16 s | superseded |
| **motile ILP + node pruning** | **0.864** | **16 s** | **`master`** |
| learned edge classifier → motile cost | ~0.905 | +training | mild leakage; honest gain only +1.8% |
| CoTracker3 → motile cost | **0.892** | ~55 min | best raw score, too slow to ship |
| motion prior (1-frame velocity) | 0.751 | — | **abandoned** — velocity too noisy |
| Trackastra-3D (self-trained, greedy) | 0.023 | — | **parked** — undertrained checkpoint |

The learned-edge number carries mild leakage. Evaluated honestly with a 70/30 split **by
lineage** (`learned/heldout_eval.py`), the learned classifier scores 83.3% against 81.5% for
plain 3D distance: a **+1.8%** gain. Distance in 3D is already a strong prior, which is the
real finding.

---

## 5. The datasets are heterogeneous

This is why global parameter tuning stalls, and it is worth stating explicitly.

| dataset | node recall @ `THR=90` | failure mode | what it wants |
|---|---|---|---|
| `6bba_12665c0e` | 96.5% | 8× **over**-detection | fewer detections / dedup |
| `44b6_551a5dba` | 69% | **under**-recall, misses dim cells | more detections |

The two groups want opposite things, so no single threshold, NMS radius, or downsample factor
improves both. Measured directly: raising the NMS radius from 4 to 6 µm improved
`6bba_12665c0e` (0.888 → 0.899) while regressing `44b6_0113de3b` (0.900 → 0.840) and
`44b6_551a5dba` (0.513 → 0.467) — net negative overall.

### Where the remaining edge errors come from

Every missed GT edge on `6bba_12665c0e` was classified as either *detection* failure (an
endpoint was never detected) or *linking* failure (both endpoints detected, link missing):

- Node recall is **96.5%** — detection is not the bottleneck.
- Of 107 false-negative edges, **63 are linking failures**, and **55 of those are
  over-detection theft**: the parent links to a spurious over-detection that happens to sit
  closer than its true successor.
- Raising `MAX_NEIGHBORS` from 6 to 20 changes nothing — the true edge is already a candidate;
  the solver simply prefers a closer spurious competitor on `EdgeDistance`.

So the ceiling of a blob-based detector is set by **over-detection corrupting the linking**,
not by recall or by solver gates. The clean fix is a detector that segments actual cells
(Cellpose ≈ 0.80 versus DoG-peaks ≈ 0.45 on the same weighted basis) — which is precisely the
runtime-limited path.
