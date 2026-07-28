#!/usr/bin/env python3
"""
Survey divisions across ALL 6bba_* train datasets by downloading only the small
.geff ground-truth graphs (a few KB-MB each) -- NO images. Lets us pick the
division-richest datasets to spend the expensive (~45 min) Cellpose runs on,
instead of detecting blindly. Writes experiments/division/geff_survey.csv (sorted by #divisions,
updated incrementally so it can be monitored while running).
"""
import os, sys, time, csv, zipfile
import numpy as np, zarr
from collections import defaultdict

COMP = "biohub-cell-tracking-during-development"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))            # repo root
sys.path.insert(0, os.path.join(ROOT, "src"))
import baseline as B                                      # shared path config (BIOHUB_DATA)
DATA = B.DATA
MANIFEST = os.path.join(ROOT, "reference", "file_manifest.csv")
OUT = os.path.join(HERE, "geff_survey.csv")


def geff_files_by_ds():
    m = defaultdict(list)
    with open(MANIFEST) as f:
        for line in f:
            name = line.split(",")[0]
            if name.startswith("train/6bba_") and ".geff/" in name:
                ds = name.split("/")[1].split(".geff")[0]
                m[ds].append(name)
    return m


def dl_file(api, fn):
    dest = os.path.join(DATA, fn)
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return True
    tgt = os.path.dirname(dest); os.makedirs(tgt, exist_ok=True)
    for a in range(4):
        try:
            api.competition_download_file(COMP, fn, path=tgt, quiet=True, force=True)
            z = os.path.join(tgt, os.path.basename(fn)) + ".zip"
            if os.path.exists(z):
                with zipfile.ZipFile(z) as zf:
                    zf.extractall(tgt)
                os.remove(z)
            if os.path.exists(dest) and os.path.getsize(dest) > 0:
                return True
        except Exception:
            time.sleep(1.5 * (a + 1))
    return False


def count_div(ds):
    base = os.path.join(DATA, "train", f"{ds}.geff")
    g = lambda p: np.asarray(zarr.open(f"{base}/{p}"))
    ids = g("nodes/ids"); t = g("nodes/props/t/values").astype(int); E = g("edges/ids")
    i_of = {int(v): k for k, v in enumerate(ids)}
    out = defaultdict(int)
    for s, _ in E:
        out[int(s)] += 1
    divs = [n for n, c in out.items() if c >= 2]
    dts = sorted(int(t[i_of[n]]) for n in divs)
    founders = len(ids) - len(set(int(d) for _, d in E))
    return len(ids), len(E), len(divs), dts, founders, (int(t.min()), int(t.max()))


def write_csv(rows):
    cols = ["dataset", "divisions", "nodes", "edges", "founders", "t0", "t1", "div_ts"]
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for r in sorted(rows, key=lambda r: -r["divisions"]):
            w.writerow({k: r[k] for k in cols})


def main():
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi(); api.authenticate()
    by = geff_files_by_ds()
    dss = sorted(by)
    print(f"surveying {len(dss)} 6bba geffs -> {OUT}", flush=True)
    rows = []; t0 = time.time()
    for i, ds in enumerate(dss, 1):
        if not all(dl_file(api, fn) for fn in by[ds]):
            print(f"  [{i}/{len(dss)}] {ds}: geff incomplete, skip", flush=True); continue
        try:
            nn, ne, nd, dts, nf, tr = count_div(ds)
        except Exception as e:
            print(f"  [{i}/{len(dss)}] {ds}: parse error {e}", flush=True); continue
        rows.append(dict(dataset=ds, nodes=nn, edges=ne, divisions=nd,
                         div_ts=" ".join(map(str, dts)), founders=nf, t0=tr[0], t1=tr[1]))
        write_csv(rows)
        print(f"  [{i}/{len(dss)}] {ds}: nodes={nn} edges={ne} div={nd} "
              f"ts={dts[:8]} ({time.time()-t0:.0f}s)", flush=True)
    tot = sum(r["divisions"] for r in rows)
    print(f"\nDONE {len(rows)}/{len(dss)} datasets, total divisions={tot}, {time.time()-t0:.0f}s", flush=True)
    print("top by divisions:", flush=True)
    for r in sorted(rows, key=lambda r: -r["divisions"])[:15]:
        print(f"  {r['dataset']}: {r['divisions']} div, {r['nodes']} nodes, t={r['t0']}..{r['t1']}", flush=True)


if __name__ == "__main__":
    main()
