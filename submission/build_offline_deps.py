# ============================================================================
# STEP 1 — run ONCE in a Kaggle notebook with INTERNET ON (Save & Run All is fine).
# Builds offline wheels + cpsam weights under /kaggle/working.
#
# The whole trick: resolve cellpose's deps AGAINST KAGGLE'S BASE numpy/scipy, so the
# offline install never has to change numpy (changing numpy in a batch kernel is what
# caused every prior failure — the _blas clash, the _center skew, the ResolutionImpossible).
# ============================================================================
import os, shutil, subprocess, glob
OUT = '/kaggle/working'; WH = os.path.join(OUT, 'wheels')
shutil.rmtree(WH, ignore_errors=True); os.makedirs(WH)      # fresh (earlier runs left it mixed)

# detect the versions we must stay compatible with
import numpy, scipy
NPV, SPV = numpy.__version__, scipy.__version__
print(f'Kaggle base -> numpy {NPV} | scipy {SPV}')

# 1) download cellpose+motile, but PIN numpy/scipy to base so pip picks dep versions
#    (tifffile, imagecodecs, ...) that are compatible with the base numpy.
subprocess.run(f'pip download cellpose motile "numpy=={NPV}" "scipy=={SPV}" -d {WH}',
               shell=True, check=True)

# 2) drop the numpy/scipy wheels -> the offline install uses the UNCHANGED base ones
for pat in ('numpy-*', 'scipy-*'):
    for f in glob.glob(os.path.join(WH, pat)):
        os.remove(f)

# 3) install cellpose from the local wheels (base numpy untouched) + trigger cpsam download
subprocess.run(f'pip install --no-index --find-links={WH} cellpose', shell=True, check=True)
from cellpose import models
_ = models.CellposeModel(gpu=False)
src = os.path.expanduser('~/.cellpose/models')
dst = os.path.join(OUT, 'cellpose_models'); shutil.rmtree(dst, ignore_errors=True)
shutil.copytree(src, dst)

# 4) report
ws = sorted(os.listdir(WH))
print(f'\n{len(ws)} wheels (numpy/scipy intentionally excluded -> use base)')
for key in ('ilpy', 'pyscipopt', 'cellpose', 'motile'):
    print(f'  {key:10s}:', [w for w in ws if key in w.lower()] or 'MISSING')
print('cellpose_models:', os.listdir(dst))
print('\nDONE -> create a Dataset from /kaggle/working (wheels/ + cellpose_models/).')
