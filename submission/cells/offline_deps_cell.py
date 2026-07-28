# ============================================================================
# STEP 2 — put this cell ABOVE the pipeline cell in the SUBMIT notebook.
# Internet OFF. Attach: (a) the competition, (b) the dataset built in step 1.
#
# It installs cellpose+motile from the offline wheels and stages the cpsam
# weights into cellpose's cache so nothing is fetched at runtime.
#
# IMPORTANT: this cell must NOT import numpy / cellpose / motile — that way the
# pipeline cell below imports the freshly-reinstalled versions, so no kernel
# restart is needed (works in Save & Run All / batch mode).
# ============================================================================
import os, glob, shutil, subprocess

base = os.path.dirname(glob.glob('/kaggle/input/**/wheels', recursive=True)[0])  # the offline dataset root
WH = os.path.join(base, 'wheels')
print('offline dataset:', base)

# install cellpose + motile from wheels. numpy/scipy are NOT in the bundle on purpose;
# the bundle's deps were resolved against Kaggle's base numpy, so pip leaves numpy alone
# -> no _blas clash, no _center skew, no ResolutionImpossible. (no -q, so errors show.)
subprocess.run(f'pip install --no-index --find-links={WH} cellpose', shell=True, check=True)  # required
r = subprocess.run(f'pip install --no-index --find-links={WH} motile', shell=True)             # optional
print('motile install rc:', r.returncode, '(0=ok; nonzero -> pipeline runs LAP-only)')

# stage cellpose weights where cellpose looks -> no runtime download
cache = os.path.expanduser('~/.cellpose/models'); os.makedirs(cache, exist_ok=True)
for f in glob.glob(os.path.join(base, 'cellpose_models', '*')):
    shutil.copy(f, cache)

# sanity: confirm motile actually imports offline (else pipeline will use LAP)
try:
    import motile  # noqa
    print('motile import OK')
except Exception as e:
    print('motile import FAILED offline ->', repr(e), '\n(pipeline will run LAP-only)')
print('staged cellpose models:', os.listdir(cache))
