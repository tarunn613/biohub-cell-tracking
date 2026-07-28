# Biohub Cell Tracking During Development

3D + time cell-lineage tracking of developing zebrafish embryos, for the Kaggle
competition [`biohub-cell-tracking-during-development`](https://www.kaggle.com/competitions/biohub-cell-tracking-during-development)
(Chan Zuckerberg Biohub, $60,000, deadline 2026-09-29).

Given a 4D `(T, Z, Y, X)` fluorescence volume of cell nuclei, reconstruct the lineage
graph: **nodes** = a cell detected at `(t, z, y, x)`, **edges** = a temporal link between
the same cell in consecutive frames, **division** = a node with two outgoing edges.

![tracked cells over time](assets/tracks_demo.gif)

---

## Result

`master` holds the **best-scoring** pipeline: **Cellpose-SAM detection + motile global ILP
linking with node pruning**.

| | lenient edge-Jaccard | harsh edge-Jaccard |
|---|---|---|
| `6bba_12665c0e` (dense ground truth, 1,036 GT nodes) | **0.864** | 0.122 |
| mean over the 3 locally-scorable submission datasets | **0.800** | 0.050 |

"Lenient" (`edge_jac_matched`) is the metric that matters — it is what the official scorer
computes. Ground truth is *sparse* (only a curated subset of cells is annotated), and the
official metric only counts a predicted edge as a false positive when both of its endpoints
matched GT nodes; extra edges in unannotated regions are ignored. "Harsh" (`edge_jac_all`)
counts every extra edge as an FP and is reported only as a lower bound. See
[docs/metric.md](docs/metric.md).

**Honest caveat about the leaderboard.** This pipeline was never the one submitted. The
competition is a *rerun* code competition with a 12-hour execution cap, and Cellpose-SAM
inference alone extrapolates to ~11 h on the hidden test set — too close to the cap to risk.
What actually shipped was a faster classical detector on the [`dog-peaks-submission`](#branches)
branch (LB **0.748**). So: `master` is the best *score*; `dog-peaks-submission` is the best
*submission*. Both numbers are real; neither is the other.

---

## How it works

```mermaid
flowchart LR
    A["OME-Zarr<br/>(T,Z,Y,X) uint16"] --> B["detect_cellpose.py<br/>Cellpose-SAM, 2D-per-slice<br/>+ Z-stitch at XY/2"]
    B --> C["centroids.npz<br/>~8,900 detections"]
    C --> D["track_motile.py<br/>global ILP over the whole<br/>spatiotemporal graph"]
    D --> E["tracks_motile.csv<br/>7,244 nodes / 7,002 edges"]
    E --> F["assemble_submission.py<br/>→ submission.csv"]
    E --> G["score.py<br/>edge + division Jaccard vs GEFF"]
```

**Stage 1 — Detection.** Cellpose-SAM (`cpsam`) run 2D-per-slice with `stitch_threshold=0.5`
at XY/2 downsampling. Ground-truth recall **95.6%**, against 64% for the anisotropic-peak
baseline. Detection is effectively solved; the score is won or lost in linking.

**Stage 2 — Linking.** [motile](https://funkelab.github.io/motile/) solves an integer linear
program over the whole movie at once: candidate edges within a 15 µm gate, `EdgeDistance`
cost, `Appear`/`Disappear` costs, `MaxParents(1)`, `MaxChildren(1)`.

**The key finding is node pruning.** Cellpose over-detects (~15% doublets). Forcing all 8,920
detections into tracks (`NODE_REWARD=1000`) *manufactured* fragmentation — a cell's track
would break mid-movie and restart with a new id. Lowering the node reward to `NODE_REWARD=8`
lets the solver **drop ~1,700 doublet/noise detections instead of linking them**:

| | forced (`NODE_REWARD=1000`) | pruned (`NODE_REWARD=8`) |
|---|---|---|
| median track length | 5 frames | **26 frames** |
| GT links maintained | 75% | **87%** |
| identity switches | — | **0.9%** (8 mismatched edges) |
| lenient edge-Jaccard | 0.790 | **0.864** |

All distances are computed in **physical microns** (`z=1.625`, `y=x=0.40625` µm/voxel).
Z is ~4× coarser than XY; working in voxels distorts every neighbourhood.

**Stage 3 — Divisions.** Not solved on this branch. `MaxChildren(1)` means zero divisions are
emitted, forfeiting the metric's `0.1 × division_jaccard` term. Geometric division costs were
measured and *fail* — see [docs/experiments.md](docs/experiments.md#divisions).

---

## System requirements

### Hardware

| | Used for development | Minimum to reproduce |
|---|---|---|
| Machine | Apple M5, 24 GB unified memory | any 16 GB machine |
| GPU | Apple MPS (via `torch`) | CUDA GPU, MPS, or CPU (slow) |
| Disk | ~5 GB for the 3-dataset working set | ~1.5 GB per dataset (image + masks) |
| OS | macOS 26.5.2 | macOS / Linux |

Peak memory is dominated by the cached mask volume: a 100-frame movie at XY/2 is
`(100, 64, 128, 128) int32` ≈ **419 MB** held in RAM before it is written, plus the Cellpose
model itself. 16 GB is comfortable; 8 GB is tight.

### Software

- **Python 3.14.6** (any 3.10+ should work; nothing depends on 3.14 specifics).
- `pip install -r requirements.txt` — see [requirements.txt](requirements.txt) for the exact
  verified version set.
- **`torch` is pinned to 2.12.0** in this environment because the same install is used for
  LoRA fine-tuning. Never let a `pip install` move it — `cellpose` will happily upgrade it.
- **Apple Silicon:** export `PYTORCH_ENABLE_MPS_FALLBACK=1`. A few Cellpose ops have no MPS
  kernel and must fall back to CPU; without this the run crashes instead of falling back.
- **`motile`** pulls `ilpy` + `pyscipopt`; SCIP is bundled in the wheel, so there is no
  native build step and it installs cleanly offline.
- **napari** (`tools/view_*_napari.py`) needs a real display. It segfaults headless — run
  those scripts from your own terminal, not over SSH or from an agent shell.
- **Kaggle CLI auth** for `tools/download_datasets.py`: `~/.kaggle/access_token` or
  `~/.kaggle/kaggle.json`.

### Storage

The full competition dataset is **~82 GB across 24,886 files** — too large to pull in full.
`reference/file_manifest.csv` is a cached listing of all 24,886 files, so you can plan and
script downloads offline and fetch only the ids you need (~350–600 MB per image store).

---

## Time constraints

This problem is runtime-bound as much as accuracy-bound. Measured numbers:

### Local (Apple M5 / MPS)

| Stage | Time | Note |
|---|---|---|
| Cellpose-SAM, `do_3D=True` | **~21 min per frame** → ~35 h/dataset | **impractical — rejected** |
| Cellpose-SAM, 2D-per-slice + Z-stitch, XY/2 | **~27 s per frame** → **~45 min/dataset** | the mode used; cached to disk, paid once |
| motile ILP linking (8,920 nodes, 32,360 candidate edges, 100 frames) | **16 s** | CPU; linking is cheap, detection is the cost |
| LAP (Hungarian) linking | ~2 s | 11× faster than motile, ~0.03 worse |
| CoTracker linking | ~55 min/dataset | best raw score (0.892), too slow to use |
| Division-CNN training (Kaggle GPU, 60 epochs) | ~39 min | val AP 0.480 |

The 45 min detection cost is **paid once per dataset** and cached to
`data/cellpose/<id>/`. Every linker then runs against the cache in seconds, which is what
makes iterating on the linking stage practical at all.

### Kaggle rerun budget — the binding constraint

The competition is a **rerun code competition**: you submit a notebook, and Kaggle re-executes
it against a hidden test set with **internet off** and a **12-hour cap**. That budget is why
this branch is not the submitted branch:

| Pipeline | Estimated rerun time | Fits 12 h? |
|---|---|---|
| Cellpose-SAM + motile (`master`) | **~11 h** | technically yes, no margin — not risked |
| DoG-peaks + windowed motile (`dog-peaks-submission`) | **~4 min** (251 s for 4 datasets) | comfortably |
| DoG-peaks at DS=2 | 638 s | yes, but 2.5× cost for a worse score |

Internet being off also means `cellpose` and `motile` are not preinstalled and must be
attached as offline pip-wheel datasets, and the 1.2 GB `cpsam` weights must be attached too.
See [docs/experiments.md](docs/experiments.md#kaggle-submission-mechanics).

---

## Quickstart

```bash
git clone https://github.com/tarunn613/biohub-cell-tracking.git
cd biohub-cell-tracking
python3 -m pip install -r requirements.txt
export PYTORCH_ENABLE_MPS_FALLBACK=1        # Apple Silicon only
```

Fetch a dataset (image + ground-truth graph), then run the pipeline:

```bash
python3 tools/download_datasets.py 6bba_12665c0e
```

```bash
DS=2 python3 src/detect_cellpose.py 6bba_12665c0e
```

```bash
python3 src/track_motile.py 6bba_12665c0e
```

`track_motile.py` scores itself against the ground truth when a `.geff` is present:

```
6bba_12665c0e: 8920 nodes, 32360 candidate edges, 100 frames -> solving ILP...
solved: 7244 nodes, 7002 edges selected
MOTILE[child=1 divcost=25 appear=15 gate=15/0]  lenient=0.864  harsh=0.122
  TP=869 FN=129 fp_matched=8  div pred=0 (GT 3, TP=0)
```

Build a submission across the four test datasets:

```bash
SPLIT=test python3 tools/download_datasets.py 44b6_0113de3b 44b6_0b24845f 6bba_05b6850b 6bba_05db0fb1
```

```bash
python3 src/assemble_submission.py submission.csv
```

Scripts resolve data through `baseline.DATA` and work from any working directory. To keep
the dataset store elsewhere (e.g. an external disk), set `BIOHUB_DATA=/path/to/data`.

### Key environment variables

| Variable | Default | Effect |
|---|---|---|
| `BIOHUB_DATA` | `<repo>/data` | dataset store location |
| `SPLIT` | `train` | which split a bare dataset id resolves against |
| `DS` | `2` | Cellpose XY downsample factor (1 = full res, 4× slower) |
| `NODE_REWARD` | `8` | **the pruning knob** — higher keeps more detections, lower prunes harder |
| `GATE1` / `GATE2` | `15` / `0` | µm gate for `t→t+1` / `t→t+2` (gap-closing) candidate edges |
| `MAXCHILD` | `1` | `2` allows divisions (see [experiments](docs/experiments.md#divisions)) |
| `NFRAMES` | `0` (all) | truncate to the first N frames for a fast smoke test |

---

## Repository layout

```
├── src/                        # the pipeline
│   ├── baseline.py             #   shared: resolve(), path config, peak/cc detection, LAP linker
│   ├── detect_cellpose.py      #   STAGE 1 — Cellpose-SAM detection, cached to disk
│   ├── track_motile.py         #   STAGE 2 — motile global ILP + node pruning   ← the best result
│   ├── track_lap.py            #   STAGE 2 alt — Hungarian baseline linker (0.736)
│   ├── score.py                #   local scorer: edge + division Jaccard vs GEFF
│   └── assemble_submission.py  #   per-dataset track CSVs → one valid submission.csv
├── tools/                      # data fetch + visualisation (not part of the pipeline)
│   ├── download_datasets.py    #   resumable Kaggle fetch by dataset id
│   ├── visualize_zarr.py       #   static PNG: MIP timelapse + orthogonal views + GT overlay
│   ├── animate_zarr.py         #   GIF over all timepoints with GT circles
│   ├── animate_detections.py   #   GIF: detections (red ×) vs GT (yellow ○)
│   ├── animate_tracks.py       #   GIF: one track CSV, coloured dots + trails
│   ├── animate_compare.py      #   GIF: two track CSVs side by side
│   └── view_*_napari.py        #   interactive 3D napari viewers (need a display)
├── docs/
│   ├── competition.md          #   data format, GEFF ground truth, submission format
│   ├── metric.md               #   the official metric and what it implies for tuning
│   ├── results.md              #   full score progression and per-dataset numbers
│   └── experiments.md          #   every approach tried, including the failures
├── reference/                  # small cached competition metadata (no bulk data)
│   ├── sample_submission.csv
│   ├── file_manifest.csv       #   all 24,886 competition files — plan downloads offline
│   └── zarr_meta/              #   zarr.json dumps from metadata-only inspection
├── assets/                     # figures used by this README
└── data/                       # dataset store — git-ignored, see data/README.md
```

---

## Branches

`master` is the best-scoring pipeline. Every other approach lives on its own branch, each
branched from `master` so it inherits `src/` and can be run and scored the same way.

| Branch | What it is | Verdict |
|---|---|---|
| **`master`** | Cellpose-SAM + motile with node pruning | **best score: 0.864 / 0.800** |
| `dog-peaks-submission` | Difference-of-Gaussians blobs + windowed motile, pure scipy — the notebook that actually shipped | **best submission: LB 0.748**, runs in ~4 min |
| `experiments/cotracker` | CoTracker3 point tracking predicts each cell's next XY → motile edge cost | highest raw score **0.892**, but ~55 min/dataset |
| `experiments/learned-edge` | Gradient-boosted edge classifier on motion + appearance features → `-log(p)` motile cost | honest held-out gain only **+1.8%** |
| `experiments/division-cnn` | 3D CNN on 3-frame crops → `P(divide)` → motile `Split` cost | shipped **+0.007 LB**, but the gain was edge recovery, not division credit |
| `experiments/trackastra` | Transformer linker; no public 3D checkpoint, so one was trained from the GEFF lineages | **parked** — undertrained, weight AUC 0.673 < plain distance 0.798 |
| `experiments/motion-prior` | Iterative velocity extrapolation as the edge cost | **abandoned** — 0.790 → 0.751; 1-frame velocity is noise |

Each branch carries a README explaining the idea, the measured result, and why it did or did
not ship. Negative results are kept deliberately.

Full write-ups, including what failed and why, are in [docs/experiments.md](docs/experiments.md).

---

## What did not work

Recorded so the same ground is not re-covered:

- **Forcing every detection into a track** — the cause of the fragmentation, not the cure.
- **Tighter LAP distance gates** — consistently worse.
- **Naive gap-closing / high appear cost** — manufactured continuity out of *wrong* links; identity switches went up.
- **1-frame velocity motion prior** — velocity is too noisy at this frame rate (0.790 → 0.751).
- **Geometric divisions in motile** — real parent→daughter edges span 4.9–8.6 µm while over-detection doublets sit at 1–2 µm, so geometry ranks true divisions *worst-first*. No single `Split` penalty separates them.
- **Detector NMS de-duplication** — helps the over-detected `6bba` sets, regresses the sparse `44b6` sets; the datasets have opposite failure modes, so no global knob wins.
- **A precomputed submission CSV** — this is a rerun competition; the notebook must generate predictions from the test folder at runtime or it grades as "incorrect format".

---

## Documentation

| Document | Contents |
|---|---|
| [docs/competition.md](docs/competition.md) | data format, GEFF ground truth, splits, submission format |
| [docs/metric.md](docs/metric.md) | the exact official metric and what it implies for optimisation |
| [docs/results.md](docs/results.md) | score progression, per-dataset numbers, leaderboard history |
| [docs/experiments.md](docs/experiments.md) | every approach tried, with verdicts |
| [data/README.md](data/README.md) | expected dataset layout |

## References

- Competition — <https://www.kaggle.com/competitions/biohub-cell-tracking-during-development>
- Official metric — [royerlab/kaggle-cell-tracking-competition](https://github.com/royerlab/kaggle-cell-tracking-competition/blob/main/metrics.md)
- [motile](https://funkelab.github.io/motile/) · [Cellpose](https://github.com/MouseLand/cellpose) · [traccuracy](https://github.com/Janelia-Trackathon-2023/traccuracy) · [Trackastra](https://github.com/weigertlab/trackastra) · [GEFF](https://github.com/live-image-tracking-tools/geff)
