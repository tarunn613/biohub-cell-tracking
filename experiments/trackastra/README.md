# Trackastra — a learned transformer linker

**Parked. The self-trained 3D model is undertrained: its learned edge weight (AUC 0.673)
loses to plain 3D distance (AUC 0.798).**

## The blocker, and getting past it

[Trackastra](https://github.com/weigertlab/trackastra) learns cell associations with a
transformer instead of scoring them geometrically. It is the natural upgrade over motile —
and crucially, it proposes **division candidates**, which motile cannot do on geometry alone
(see [`experiments/division-cnn`](../../docs/experiments.md#divisions)).

The blocker: every public checkpoint is **2D only** — `ctc`, `general_2d`,
`general_2d_w_SAM2_features`. Feeding 3D data raises `ValueError: Expected 2D data`. There is
no public 3D checkpoint.

But the `.geff` ground truth *is* a set of ready-made 3D training labels. So a 3D model was
trained from scratch on Apple MPS: `ndim=3`, `regionprops2` (11 features), `d_model=256`,
6 encoder + 6 decoder layers. It produces a `from_folder`-ready run directory and runs
end-to-end on the Cellpose masks. The 2D-only blocker is genuinely gone.

## The verdict — measured on identical candidate edges

Both scorers were evaluated on the *same* candidate-edge set (17,262 edges, containing 93.7%
of all GT links), so the comparison is apples to apples:

| edge scorer | AUC |
|---|---|
| Trackastra learned weight | **0.673** |
| plain 3D distance | **0.798** |

The learned model loses to a distance baseline. Its weights are also badly calibrated — the
maximum weight over all edges is 0.817, and only 1.6% exceed 0.5. End-to-end greedy tracking
scored **0.023**, against 0.864 for motile.

This is a checkpoint at roughly **epoch 5 of 100**. It is undertrained, not disproven.

## Before picking this back up

**1. The re-test criterion.** Score any new checkpoint on the candidate-edge AUC. It needs
**> 0.80** to beat plain distance, and **> 0.90** to clearly help. Below 0.80 there is nothing
to integrate — distance already wins.

**2. There is a bug in the library.** `trackastra/tracking/tracking.py::track_greedy` has its
`add_nodes_from(...)` call commented out, so it silently **drops every unlinked detection** —
454 of 8,920 nodes survived. Any real submission must re-emit all detections as nodes.
Per-frame labels are contiguous `1..n`, so mapping `(time, label) → global centroid index`
is exact.

**3. There is a domain gap.** The model was trained and validated on ground-truth `TRA` masks,
but inference runs on Cellpose masks, whose centroids sit ~2 µm off and which include
over-detection doublets that GT never contains.

**4. Integrate it as a cost, not as a tracker.** When the AUC clears 0.80, feed
`cost = -log(weight)` into `src/track_motile.py`'s pruning — the same pattern as
[`experiments/learned-edge`](../learned_edge/README.md). Do **not** use Trackastra's own
greedy or ILP tracker, because of the node-drop bug above. That keeps the 0.864 optimiser and
adds learned appearance plus division proposals on top.

**5. Config changes for the next run.** Raise `div_upweight` from 2 to **10–20** — divisions
are Trackastra's unique advantage, and the trained run used the default of 2. Train longer,
use more `train_samples`, and consider training on Cellpose-style detections to close the
domain gap.

## Files

| File | What it is |
|---|---|
| `track_trackastra.py` | runs a Trackastra model over cached Cellpose masks and writes a submission CSV |
| `trackastra_config.yaml` | the training config used for the 3D run |
| `trained_run_config.yaml` | the full resolved config of the trained model, as written by the trainer |

The upstream training script is **not vendored here** — it is
[trackastra](https://github.com/weigertlab/trackastra)'s own trainer, run with the config
above. Install `trackastra` and use its training entry point.

## Running it

```bash
MODEL=<run_dir> MODE=greedy python3 experiments/trackastra/track_trackastra.py 6bba_12665c0e
```

`MODEL` accepts either a `from_folder`-ready run directory (containing `model.pt` +
`config.yaml`) or a pretrained name. Requires cached Cellpose masks from
`src/detect_cellpose.py`. Trained model artefacts are git-ignored — they live under
`data/trackastra/models/`.

| Variable | Default | Purpose |
|---|---|---|
| `MODEL` | `general_2d` | run directory or pretrained name (`general_2d` is 2D-only and will fail on this data) |
| `MODE` | `greedy` | `greedy` / `greedy_nodiv` / `ilp` |
| `DEVICE` | `mps` | torch device |
| `NFRAMES` | `0` (all) | truncate for a quick test |
