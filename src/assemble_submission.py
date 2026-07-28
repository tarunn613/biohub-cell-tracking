#!/usr/bin/env python3
"""
Assemble the 4 per-test-dataset motile track CSVs into ONE Kaggle submission.csv,
matching sample_submission conventions EXACTLY:
  - node_id is PER-DATASET and 1-based (1..N) -- each dataset restarts at 1 (like the sample);
    edges are remapped to reference those ids.
  - node rows: node_id,t,z,y,x set; source_id=target_id=-1
  - edge rows: source_id,target_id set; node_id=t=z=y=x=-1
  - node coords clipped to image voxel bounds; all id/coord columns int.
  - global `id` = row index 0..N-1.

Usage: python3 src/assemble_submission.py [out.csv]   (default: submission.csv)
"""
import os, sys
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root
sys.path.insert(0, os.path.join(ROOT, "src"))
import baseline as B

SAMPLE = os.path.join(ROOT, "reference", "sample_submission.csv")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "submission.csv")
ZMAX, YMAX, XMAX = 63, 255, 255   # image (T,Z,Y,X)=(100,64,256,256) -> valid voxel indices

test_ids = list(dict.fromkeys(pd.read_csv(SAMPLE)["dataset"].tolist()))
print(f"test ids ({len(test_ids)}): {test_ids}")

parts = []
for ds in test_ids:
    p = os.path.join(B.cellpose_dir(ds), "tracks_motile.csv")
    if not os.path.exists(p):
        sys.exit(f"MISSING: {p}\n  -> run detect_cellpose.py + track_motile.py for {ds} first")
    df = pd.read_csv(p)
    nmask, emask = df.row_type == "node", df.row_type == "edge"
    # per-dataset 1-based node ids (match sample); remap edge endpoints to match
    remap = {int(o): k + 1 for k, o in enumerate(df.loc[nmask, "node_id"].astype(int))}
    df.loc[nmask, "node_id"] = df.loc[nmask, "node_id"].astype(int).map(remap)
    df.loc[emask, "source_id"] = df.loc[emask, "source_id"].astype(int).map(remap)
    df.loc[emask, "target_id"] = df.loc[emask, "target_id"].astype(int).map(remap)
    # clip node coords into image bounds
    df.loc[nmask, "z"] = df.loc[nmask, "z"].clip(0, ZMAX)
    df.loc[nmask, "y"] = df.loc[nmask, "y"].clip(0, YMAX)
    df.loc[nmask, "x"] = df.loc[nmask, "x"].clip(0, XMAX)
    assert df[["node_id", "source_id", "target_id"]].isna().sum().sum() == 0, f"unmapped id in {ds}"
    print(f"  {ds}: {int(nmask.sum())} nodes (id 1..{int(nmask.sum())}), {int(emask.sum())} edges")
    parts.append(df)

sub = pd.concat(parts, ignore_index=True)
for c in ["node_id", "t", "z", "y", "x", "source_id", "target_id"]:
    sub[c] = sub[c].astype(int)
sub = sub[["dataset", "row_type", "node_id", "t", "z", "y", "x", "source_id", "target_id"]]
sub.insert(0, "id", range(len(sub)))
sub.to_csv(OUT, index=False)

# validation
assert list(sub.columns) == ["id","dataset","row_type","node_id","t","z","y","x","source_id","target_id"]
assert set(sub.dataset.unique()) == set(test_ids)
for ds in test_ids:
    g = sub[sub.dataset == ds]
    nodes = set(g.loc[g.row_type == "node", "node_id"])
    e = g[g.row_type == "edge"]
    bad = (~e.source_id.isin(nodes)).sum() + (~e.target_id.isin(nodes)).sum()
    assert bad == 0, f"{ds}: {bad} edge endpoints reference missing node_id"
    assert nodes == set(range(1, len(nodes) + 1)), f"{ds}: node_ids not 1..N"
print(f"\nwrote {OUT}: {len(sub)} rows -- VALID (node_id 1..N per dataset, all edges reference real nodes)")
