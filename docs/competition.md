# The competition and the data

Reference notes on `biohub-cell-tracking-during-development`. Data facts here were verified
directly against the files (mostly through metadata-only inspection, without downloading the
full 82 GB).

| | |
|---|---|
| Host | Chan Zuckerberg Biohub |
| Category | Research |
| Prize | $60,000 USD |
| Deadline | 2026-09-29 |
| Biology | Zebrafish embryos, early development |
| Data licence | CC0 |
| Dataset size | ~82 GB, 24,886 files |
| Submission | **rerun code competition** — a notebook, not a CSV upload |

---

## 1. The task

Follow every cell through a 3D time-lapse of a developing embryo and reconstruct its
**lineage** — the family tree, including cell divisions (mitosis).

- **Input:** a 4D `(T, Z, Y, X)` fluorescence-microscopy volume of cell **nuclei**.
- **Output:** a directed graph.
  - **node** = a cell detected at `(t, z, y, x)`
  - **edge** = a temporal link, the same cell from one frame to the next
  - **division** = a node with **two** outgoing edges (parent → two daughters)

This is the classic **tracking-by-detection** formulation: detect first, then link.

---

## 2. Image data

**Format:** OME-Zarr / OME-NGFF v0.5, stored as **Zarr v3** (chunk directories are `.../c/...`),
compressed with blosc + zstd (level 1, bitshuffle).

| Property | Value |
|---|---|
| Axes | `(T, Z, Y, X)` = time, depth, height, width |
| Typical shape | `[100, 64, 256, 256]` — 100 frames × 64 z-slices × 256×256 px |
| dtype | `uint16` (mostly dark, bright nuclei; intensity ~15 → 4319) |
| Chunking | `[1, 64, 256, 256]` → **one full 3D volume per chunk**, ~4.5 MB |
| Size on disk | ~350–600 MB compressed per dataset |

### Voxel scale and anisotropy — the thing that bites

Physical scale `(T, Z, Y, X)` = `(1.0 s, 1.625 µm, 0.40625 µm, 0.40625 µm)`.

**Z is ~4× coarser than XY.** Every distance, every neighbourhood, every kernel must either
work in physical microns or use anisotropic sizes — otherwise Z gets silently distorted.
Field of view is roughly 104³ µm. `baseline.SCALE = [1.625, 0.40625, 0.40625]` exists for
exactly this reason and is used by every linker and the scorer.

---

## 3. Splits

```
sample_submission.csv
test/    →   4 datasets, IMAGES ONLY               (these are what you predict)
train/   → 150 datasets, IMAGE + .geff GT graph    (these are what you learn from)
```

Two specimen groups, distinguished by id prefix: `44b6_*` and `6bba_*`. They behave very
differently — see [results.md](results.md#the-datasets-are-heterogeneous).

### Test ids also appear in train

All four test ids also exist under `train/`, with both image and ground truth. For
`44b6_0113de3b` the train and test images are **byte-for-byte identical** (every timepoint
chunk has an identical size). The annotated time range can differ — `44b6_0113de3b` GT covers
t0–75 while the image runs t0–99.

**What this buys you:** three of the four submission datasets can be scored locally against
real ground truth. That is the entire reason [results.md](results.md) has per-dataset numbers
for the submission set.

**The caveat:** leaderboard scoring presumably uses held-out or denser annotations — otherwise
the train GT would simply *be* the answer. Treat local submission-set scores as a strong
signal, not as the leaderboard.

---

## 4. Ground truth: GEFF

Ground-truth graphs are **GEFF v1.1** (Graph Exchange File Format — a Zarr-based graph store),
one `<id>.geff/` per train dataset.

- **`nodes/`** — props `t, x, y, z`, all `int64`, as **voxel indices** matching the image array.
- **`edges/`** — directed `source → target`, with no additional edge properties.
- Graphs are **forests of lineage trees**: `#edges ≈ #nodes − #founder_cells`.
- Node ids encode the timepoint: `1xxxxxx` at t0, `2xxxxxx` at t1, … so `t = id // 1_000_000`.

Reading one needs no special library:

```python
import numpy as np, zarr
g = lambda p: np.asarray(zarr.open(f"data/train/6bba_12665c0e.geff/{p}"))
ids = g("nodes/ids")
t, z, y, x = (g(f"nodes/props/{k}/values") for k in "tzyx")
edges = g("edges/ids")            # (E, 2): parent -> child
```

`src/score.py` wraps this as `load_geff(path) -> (nodes, edges)`.

### Ground truth is SPARSE — the single most important data fact

Only a **curated subset** of cells is annotated: complete lineages of selected founder cells,
far fewer than the cells actually present in the volume.

| dataset | GT nodes | GT edges | est. cells in volume | GT coverage |
|---|---|---|---|---|
| `44b6_0113de3b` | 52 | 50 | 25,755 | 0.2% |
| `44b6_551a5dba` | 228 | 224 | 57,627 | 0.4% |
| `6bba_12665c0e` | 1,036 | 998 | 8,314 | ~12% |
| `6bba_7f87b3d8` | 1,000 | 934 | 10,581 | ~9% |

The annotations are **complete lineages, start to finish** — not a per-frame random subsample.
In `6bba_12665c0e` the 1,036 nodes form 44 tracklets spanning t=0→99 from ~44 founders, with
3 divisions producing 6 daughter branches.

Two consequences that shape the whole solution:

1. **You cannot train a detector on the ground truth.** Every real but unannotated nucleus
   would become a false-negative training signal. Pretrained detectors (Cellpose, Stardist)
   are the right tool.
2. **Over-detection is not directly punished.** The scorer only evaluates predicted edges
   whose endpoints matched GT nodes. See [metric.md](metric.md).

---

## 5. Submission format

`sample_submission.csv` columns:

```
id, dataset, row_type, node_id, t, z, y, x, source_id, target_id
```

| | `row_type = node` | `row_type = edge` |
|---|---|---|
| `node_id` | set, **per-dataset 1-based** (restarts at 1 for each dataset) | `-1` |
| `t, z, y, x` | set, voxel indices, clipped to image bounds | `-1` |
| `source_id`, `target_id` | `-1` | set, referencing `node_id`s within the same dataset |

- `dataset` is the bare zarr id, e.g. `44b6_0113de3b`.
- One combined CSV covering all test datasets, with the global `id` column as the
  0-based row index.
- `src/assemble_submission.py` produces this and asserts every invariant: ids are
  `1..N` per dataset, every edge endpoint references a real node, coordinates are
  clipped into image bounds, and all id/coordinate columns are integers.

## 6. Submission mechanics — it is a rerun competition

You submit a **notebook**, and Kaggle re-executes it at scoring time against a hidden test
set. A precomputed CSV does not work: attaching one as a dataset and copying it grades as
*"your notebook generated a submission file with incorrect format"* even when the CSV is
structurally perfect — almost certainly because the rerun's test folder differs from the four
public test datasets.

The notebook must `os.listdir` the competition test directory at runtime and generate rows
from whatever it finds there. Internet is **off** during the rerun, so third-party packages
and model weights must be attached as offline datasets. Details and the working offline
install recipe are in [experiments.md](experiments.md#kaggle-submission-mechanics).
