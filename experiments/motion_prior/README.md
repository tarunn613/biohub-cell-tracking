# A motion prior — abandoned

**Score went 0.790 → 0.751. Kept as a documented negative result.**

## The idea

Cells do not teleport. If a cell moved in some direction between `t-1` and `t`, its position at
`t+1` should be predictable, and an edge that agrees with that prediction should be cheaper
than one that merely happens to be nearby.

This linker iterates: link on distance, estimate each track's velocity from the result, re-link
with the velocity-extrapolated position as the cost, repeat.

## Result

Every iteration made it worse:

```
iter0 (distance-only): lenient=0.790  tracks=823  median_len=5
iter1 (motion-aware):  lenient=0.776  tracks=887  median_len=4
iter2 (motion-aware):  lenient=0.755  tracks=873  median_len=5
iter3 (motion-aware):  lenient=0.751  tracks=872  median_len=5
```

## Why it fails

A velocity estimated from a **single frame pair** is dominated by noise, not by motion. At this
frame rate and voxel scale, the frame-to-frame displacement of a real cell (median 2.4 µm) is
close to the centroid jitter introduced by segmentation, so the "velocity" is mostly
measurement error. Extrapolating it *moves the predicted position away* from the true
successor, and confidently so — which is worse than not predicting at all.

Note the tracks got **more** fragmented (823 → 887), not fewer. The prior was actively
breaking correct links.

This is the same lesson that came out of [`experiments/learned-edge`](../learned_edge/README.md)
from the other direction: plain 3D distance is a strong prior, and beating it requires
genuinely new information — appearance, or a model that has seen many cells — not a
re-derivation of the geometry already in hand.

A multi-frame velocity estimate with proper smoothing might behave differently. It was not
pursued, because [CoTracker](../cotracker/README.md) does the same job properly with a model
trained on real video motion, and scored 0.892.

## Running it

```bash
python3 experiments/motion_prior/track_motion.py 6bba_12665c0e
```

Requires cached Cellpose detections. Prints the score and fragmentation at each iteration, so
the divergence is visible directly.
