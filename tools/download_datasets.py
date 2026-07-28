#!/usr/bin/env python3
"""
Download selected datasets (image .zarr + ground-truth .geff) from the Kaggle
competition `biohub-cell-tracking-during-development` WITHOUT pulling all 86 GB.

Each file is fetched individually and placed back into its original folder tree,
so the result is a valid Zarr/GEFF store under ./data/.

Usage:
    python3 tools/download_datasets.py                  # download the DATASETS below
    python3 tools/download_datasets.py 6bba_12665c0e    # override: download these ids
    SPLIT=test python3 tools/download_datasets.py 44b6_0113de3b   # test split (image only)

Re-running is safe: existing, non-empty files are skipped (resume).
Requires: kaggle CLI/SDK installed and ~/.kaggle/access_token (or kaggle.json).
"""
import os, sys, time, glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root
sys.path.insert(0, os.path.join(ROOT, "src"))                        # project modules

COMP = "biohub-cell-tracking-during-development"
DATA_ROOT = os.path.join(ROOT, "data")
MANIFEST = os.path.join(ROOT, "reference", "file_manifest.csv")

# Default datasets to fetch (train = image + GEFF ground-truth graph).
# Edit this list, or pass ids as command-line args.
DATASETS = ["6bba_12665c0e", "44b6_551a5dba", "44b6_0113de3b"]
SPLIT = os.environ.get("SPLIT", "train")     # "train" (has GT) or "test" (image only)

if len(sys.argv) > 1:
    DATASETS = sys.argv[1:]


def list_files_from_manifest():
    """Fast path: read the local manifest produced during inspection."""
    out = []
    with open(MANIFEST) as f:
        for line in f:
            name = line.split(",")[0]
            for ds in DATASETS:
                if name.startswith(f"{SPLIT}/{ds}.zarr/") or name.startswith(f"{SPLIT}/{ds}.geff/"):
                    out.append(name)
                    break
    return out


def list_files_from_api(api):
    """Fallback: enumerate competition files via the Kaggle API (slower)."""
    print("Manifest not found - listing files via Kaggle API (this can take a few minutes)...", flush=True)
    wanted = tuple(f"{SPLIT}/{ds}." for ds in DATASETS)
    out, token = [], None
    while True:
        res = api.competition_list_files(COMP, page_token=token, page_size=200)
        items = getattr(res, "files", res)
        for it in items:
            name = getattr(it, "name", getattr(it, "ref", str(it)))
            if name.startswith(wanted) and (".zarr/" in name or ".geff/" in name):
                out.append(name)
        token = getattr(res, "nextPageToken", None) or getattr(res, "next_page_token", None)
        if not token:
            break
    return out


def main():
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi(); api.authenticate()

    files = list_files_from_manifest() if os.path.exists(MANIFEST) else list_files_from_api(api)
    if not files:
        print(f"No files found for {DATASETS} in split '{SPLIT}'. Check the dataset ids.")
        sys.exit(1)
    print(f"{len(files)} files to fetch for {DATASETS} (split={SPLIT}) -> {DATA_ROOT}", flush=True)

    done = skipped = fail = 0
    failed = []
    t0 = time.time()
    for i, fn in enumerate(files, 1):
        dest = os.path.join(DATA_ROOT, fn)
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            skipped += 1; done += 1; continue
        tgt = os.path.dirname(dest)
        os.makedirs(tgt, exist_ok=True)
        ok = False
        for attempt in range(4):
            try:
                api.competition_download_file(COMP, fn, path=tgt, quiet=True, force=True)
                z = os.path.join(tgt, os.path.basename(fn)) + ".zip"
                if os.path.exists(z):
                    import zipfile
                    with zipfile.ZipFile(z) as zf:
                        zf.extractall(tgt)
                    os.remove(z)
                if os.path.exists(dest) and os.path.getsize(dest) > 0:
                    ok = True; break
            except Exception:
                time.sleep(1.5 * (attempt + 1))
        if ok:
            done += 1
        else:
            fail += 1; failed.append(fn)
        if i % 30 == 0 or i == len(files):
            print(f"  {i}/{len(files)}  ok={done} (skipped {skipped}) fail={fail}  {time.time()-t0:.0f}s", flush=True)

    print(f"\nDONE: {done}/{len(files)} ok, {fail} failed, {time.time()-t0:.0f}s", flush=True)
    if failed:
        print("Re-run to retry the failed files:", failed[:20], flush=True)

    print("\nDownloaded sizes:", flush=True)
    for ds in DATASETS:
        for sub in ("zarr", "geff"):
            p = os.path.join(DATA_ROOT, SPLIT, f"{ds}.{sub}")
            if os.path.isdir(p):
                tot = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(p) for f in fs)
                nf = sum(len(fs) for _, _, fs in os.walk(p))
                print(f"  {SPLIT}/{ds}.{sub}: {tot/1e6:.1f} MB ({nf} files)", flush=True)


if __name__ == "__main__":
    main()
