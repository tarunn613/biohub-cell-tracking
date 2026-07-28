# The evaluation metric

Confirmed against the organizers' published definition
([royerlab/kaggle-cell-tracking-competition/metrics.md](https://github.com/royerlab/kaggle-cell-tracking-competition/blob/main/metrics.md)).
Getting this right changed what the pipeline optimises for, so it is worth stating precisely.

```
score = adjusted_edge_jaccard + 0.1 × division_jaccard
```

The score can exceed 1.0 (under-prediction earns a small bonus).

---

## 1. Node matching

Predicted nodes are matched to GT nodes **per timepoint** by optimal bipartite assignment on
centroid distance, with a hard cutoff of **7 µm**, using physical scale
`z = 1.625`, `y = x = 0.40625` µm/voxel.

`src/score.py::match_nodes` implements exactly this (`MATCH_UM = 7.0`).

**Implication:** 7 µm is ~17 px in XY and ~4 px in Z. Centroid localisation can be quite loose,
and precise segmentation boundaries are nearly irrelevant. Do not over-invest in segmentation
quality — invest in *finding every cell* and *linking it correctly*.

---

## 2. Edge Jaccard (the dominant term)

```
base_edge_jaccard = TP / (TP + FP + FN)
```

A predicted edge is a **true positive** only when **both** endpoints match GT nodes that are
themselves connected by a GT edge.

**False positives are "matched-only".** Only predicted edges whose matched endpoints conflict
with GT connectivity are counted as FP. Every other predicted edge — anything in the vast
unannotated regions of the volume — is simply **ignored**.

This is the single most consequential detail in the whole competition. Ground truth covers
0.2%–12% of the cells present, so the overwhelming majority of a dense detector's edges fall
outside the annotated lineages and cost nothing.

This corresponds exactly to `score.py`'s `edge_jac_matched` — the "lenient" number. That is
the correct quantity to optimise. `edge_jac_all` (the "harsh" number, where every extra edge
is an FP) is reported alongside it only as a pessimistic lower bound; it is **not** the metric.

### The over-prediction penalty is mild

```
adjusted_edge_jaccard = max(0, base × (1 − 0.1 × (T_pred − T_true) / T_true))
```

`T_pred` is your total predicted node count; `T_true` is the organizers' coarse estimate of the
**real dense cell count**, including cells the sparse GT never annotates. `T_true` is not
provided locally, so this term cannot be computed offline.

Its shape is what matters: **2× over-prediction costs only −10%**, and the term does not reach
zero until ~11× over-prediction. Over-detecting is close to free.

### Aggregation

- Per-dataset edge Jaccards are **weight-averaged** by `w_i = TP + FP + FN`.
- Division Jaccard is **micro-averaged** (TP/FP/FN summed across all videos).

---

## 3. Division Jaccard

A division is a node with **≥2 outgoing edges**, scored with **±1 timepoint tolerance**.
Weighted at `0.1`, so a perfect division score is worth `+0.1` — about **⅛** of the edge term.

---

## 4. What this means for tuning

**Recall of real cells is the whole game.** Detect and correctly link the true cells so their
edges become TP. Over-detection is nearly free, so prefer higher recall even when it produces
many extra detections.

This was verified empirically, not just read off the formula. Lowering the DoG detection
threshold from the 97th to the 90th percentile roughly doubled the detection count and:

| | node recall (dense set) | local weighted base | **leaderboard** |
|---|---|---|---|
| `THR_PCT = 97` | 0.28 | 0.446 | **0.653** |
| `THR_PCT = 90` | 0.72 | 0.689 | **0.741** |

Twice as many detections, and the score went **up** — confirming both that the penalty is mild
and that recall is the lever.

A second useful calibration from those two submissions: the local weighted `edge_jac_matched`
computed on the hard `6bba` ground-truth sets is **conservative** — the real leaderboard lands
roughly **+0.05 to +0.20 above it**, because the full hidden test set also contains easier,
sparser `44b6` datasets.

### Priorities, in order

1. **Detection recall**, then **linking correctness** — together these are the ~0.8 term.
2. **Divisions** are worth at most `+0.1`, and only after edges are solid.
3. **Do not tune against `edge_jac_all`.** It is not the metric, and optimising it would push
   toward exactly the wrong behaviour (suppressing detections).
