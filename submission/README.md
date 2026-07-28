# The Kaggle submission — DoG peaks + windowed motile

**This is the pipeline that actually shipped: leaderboard 0.748.**

`master` holds the higher-scoring Cellpose + motile pipeline (0.864 local), but it cannot be
submitted — Cellpose-SAM inference extrapolates to ~11 h against the competition's 12-hour
rerun cap, with no margin. This branch trades detector quality for a ~4-minute runtime.

| | `master` | this branch |
|---|---|---|
| Detection | Cellpose-SAM (`cpsam`, 1.2 GB weights, GPU) | Difference-of-Gaussians blobs (pure scipy) |
| Local weighted base | ~0.80 | ~0.69 |
| **Leaderboard** | never submitted | **0.748** |
| Rerun time | ~11 h | **251 s for 4 datasets** |

---

## It is a rerun code competition

You submit a **notebook**, and Kaggle re-executes it against a hidden test set with
**internet off** and a **12-hour cap**. A precomputed CSV does not work — attaching one as a
dataset and copying it grades as *"incorrect format"*, because the rerun's test folder is not
the four public test datasets.

The notebook must `os.listdir` the competition test directory at runtime and generate rows
from whatever it finds there. Full write-up:
[docs/experiments.md](../docs/experiments.md#kaggle-submission-mechanics).

## Layout

```
submission/
├── kernel/
│   ├── notebook.ipynb          the submitted notebook
│   └── kernel-metadata.json    `kaggle kernels push` metadata
├── cells/                      notebook cells kept as editable .py files
│   ├── motile_deps_cell.py     CELL 1 (fast path) — installs motile only, from offline wheels
│   ├── peaks_pipeline.py       CELL 2 (fast path) — THE SHIPPED PIPELINE
│   ├── offline_deps_cell.py    CELL 1 (cellpose path) — installs cellpose + motile + cpsam weights
│   └── pipeline.py             CELL 2 (cellpose path) — too slow to ship, kept for reference
├── build_offline_deps.py       run ONCE with internet ON to build the offline-wheels dataset
└── cpsam_timing_probe.py       the probe that measured the ~11 h Cellpose rerun estimate
```

---

## `peaks_pipeline.py` — the shipped pipeline

**Detection.** Difference-of-Gaussians blobs + `skimage.peak_local_max`. Parameters:
`DS=4` XY mean-pool, sigmas `(1, 1.8, 3)`, `K=1.6`, `THR_PCT=90`, NMS at 4 µm,
`MAX_DET=4000` per frame, centre-of-mass refinement. Reads zarr chunks with `blosc2`
directly, so it does not even need the `zarr` package.

**Linking.** The same motile ILP as `master`, but solved in **overlapping windows**
(`WINDOW_CORE=20`, `PAD=5`) so runtime is linear in movie length rather than superlinear.
Verified edge-identical to the monolithic solve on the same input.

**Divisions.** Optionally loads a trained 3D CNN (`div_cnn.pt`, auto-discovered under
`/kaggle/input/*/`) and adds CNN-gated divisions via `MaxChildren(2)` +
`Split(weight=-25, attribute="div_score", constant=15)`. See
[`experiments/division-cnn`](../docs/experiments.md#divisions) — and note the honest finding
that the `+0.007` came from edge recovery, not division credit.

**It cannot fail to produce a CSV.** Every dependency is optional with a fallback: if `motile`
did not install, it falls back to a scipy LAP linker; if no division model is found, it runs
without divisions. Per-dataset and per-frame checkpointing means a rerun resumes rather than
restarting.

### `THR_PCT` is the recall lever

Everything about tuning this pipeline reduces to one parameter. Per
[docs/metric.md](../docs/metric.md), over-detection is barely penalised, so recall wins:

| `THR_PCT` | node recall (dense set) | local weighted base | **leaderboard** |
|---|---|---|---|
| 97 | 0.28 | 0.446 | **0.653** |
| **90** (default) | **0.72** | **0.689** | **0.741** |

Twice as many detections, and the score went **up**.

`DS=2` was tested and rejected: it regresses the sparse `44b6` sets (0.89 → 0.78) *and* is
2.5× slower (638 s vs 251 s).

### Environment overrides

| Variable | Purpose |
|---|---|
| `BIOHUB_TEST_DIR` / `BIOHUB_WORKING` | run the pipeline locally instead of on Kaggle |
| `BIOHUB_DS` / `BIOHUB_THR_PCT` / `BIOHUB_NMS_UM` | detection knobs |
| `BIOHUB_NO_DIV` | kill switch — disables divisions entirely |
| `BIOHUB_DIV_MODEL`, `DIV_W`, `DIV_C`, `DIV_MINP`, `DIV_SEPMIN`, `DIV_SEPMAX` | division-model knobs |

Known wrinkle: `_nms(..., r_um=NMS_UM)` binds its default at definition time, so
`BIOHUB_NMS_UM` only takes effect if it is set **before** the module is imported.

---

## Building the offline dependencies

Internet is off during the rerun, so `cellpose` and `motile` must be attached as an offline
pip-wheel dataset. Run `build_offline_deps.py` once in a notebook **with internet on**, then
create a single Kaggle Dataset from `/kaggle/working`.

**Never let pip move numpy or scipy.** This is the trap that cost three iterations: installing
or pinning numpy in a Kaggle kernel downgrades the base install and leaves a version skew that
fails with `ImportError: cannot import name '_center' from numpy._core.umath`. But removing
numpy from the wheel set gives `ResolutionImpossible`.

The working recipe: detect the base `numpy`/`scipy` versions at build time, run
`pip download cellpose motile "numpy=={ver}" "scipy=={ver}"` so pip resolves *older dependency
versions* compatible with the base, then **delete the numpy and scipy wheels** and
`pip install --no-index --find-links=...` the rest. numpy is never touched.

Offline `motile` works cleanly — it resolves to `ilpy` + `pyscipopt` wheels with SCIP bundled,
so there is no native build step. `torch` is preinstalled on Kaggle, so the division CNN needs
no wheel at all.

---

## Running it locally

```bash
BIOHUB_TEST_DIR=data/test BIOHUB_WORKING=/tmp/biohub python3 submission/cells/peaks_pipeline.py
```

## Submitting

```bash
kaggle kernels push -p submission/kernel
```

```bash
kaggle competitions submit -c biohub-cell-tracking-during-development -f submission.csv -k <user>/<notebook> -v <version> -m "message"
```

The official starter notebook (`inversion/cell-tracking-getting-started-w-nearest-neighbor`)
is a useful reference for a guaranteed-valid submission — it is scipy-only and needs no extra
dependencies. Pull it with `kaggle kernels pull`; it is not vendored here.
