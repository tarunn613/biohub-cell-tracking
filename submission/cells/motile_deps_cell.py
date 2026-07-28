# ============================================================================
# CELL 1 — put this ABOVE the peaks_pipeline cell. Internet OFF at scoring.
#
# Installs ONLY motile from the offline wheels dataset (no cellpose, no weights).
# It is NON-FATAL: if the wheels aren't found or motile won't install, the
# pipeline below automatically falls back to LAP linking and still produces a
# valid submission.csv. So the notebook can't fail to compile because of deps.
#
# Attach: (a) the competition, (b) the offline wheels dataset you already built
#         (the one with a `wheels/` folder — cellpose wheels in it are ignored).
# ============================================================================
import glob, subprocess

hits = glob.glob("/kaggle/input/**/wheels", recursive=True)
if hits:
    WH = hits[0]
    print("offline wheels:", WH)
    r = subprocess.run(f'pip install --no-index --find-links={WH} motile', shell=True)
    print("motile install rc:", r.returncode, "(0=ok; nonzero -> pipeline uses LAP linking)")
else:
    print("no offline wheels dataset attached -> pipeline will use LAP linking")

try:
    import motile  # noqa
    print("motile import OK -> windowed-motile linking will be used")
except Exception as e:
    print("motile unavailable ->", repr(e), "\n(pipeline will use LAP linking; still a valid submission)")
