# CoTracker as a motion prior

**Score 0.892 — the highest raw score of anything tried. Runtime ~55 min/dataset — too slow
to use.**

## The idea

Instead of matching cells frame by frame on distance, track them the way an eye follows a
moving dot. [CoTracker3](https://github.com/facebookresearch/co-tracker) is a video
point-tracking model: give it a set of query points in frame `t` and it predicts where each
one lands in frame `t+1`.

That prediction replaces raw distance as the motile edge cost. An edge is cheap when the
successor sits where CoTracker says the cell *went*, not merely where something happens to be
nearby.

## Result

| Linker | Lenient edge-Jaccard | Runtime |
|---|---|---|
| motile + node pruning (`master`) | 0.864 | 16 s |
| **CoTracker → motile cost** | **0.892** | **~55 min** |

A real `+0.028`. But the whole reason `master` is not the submitted pipeline is that
Cellpose's ~45 min/dataset is already too slow for the 12-hour Kaggle rerun cap — and this is
slower still, *on top of* detection. It cannot ship as it stands.

Kept because the score is genuine: if the runtime can be cut substantially (fewer query
points, larger chunks, coarser temporal stride), this is the most promising linking idea
that was tested.

## Running it

CoTracker operates on 2D video, so this predicts next-frame **XY** only; Z is handled by the
existing 3D distance term.

```bash
PYTHONPATH=src python3 experiments/cotracker/track_cotracker.py 6bba_12665c0e
```

Requires cached Cellpose detections — run `src/detect_cellpose.py` first.

| Variable | Purpose |
|---|---|
| `COTRACKER_CKPT` | path to `scaled_offline.pth` (default: `experiments/cotracker/checkpoints/`) |
| `NFRAMES` | truncate to the first N frames |
| `CHUNK` | frames per CoTracker forward pass |

**The checkpoint is not committed** — `scaled_offline.pth` is 102 MB, over GitHub's file size
limit. Download it from the CoTracker repository and place it at
`experiments/cotracker/checkpoints/scaled_offline.pth`, or point `COTRACKER_CKPT` at it.
