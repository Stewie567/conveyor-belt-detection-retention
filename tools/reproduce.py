"""Run the archived statistical pipeline in a new working directory only."""
import argparse,os,subprocess,sys,shutil
from pathlib import Path
from verify import root,verify
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--refit',action='store_true',help='also refit paired scene models and comparator predictions')
p.add_argument('--out',type=Path,default=root/'work'/'analysis')
a=p.parse_args()
verify()
if a.out.exists():raise SystemExit('Choose an unused --out directory to preserve existing results.')
shutil.copytree(root/'analysis',a.out,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
if a.refit:
    subprocess.run([sys.executable,'-B',str(root/'tools/comparators.py')],check=True,cwd=root)
subprocess.run([sys.executable,'-B','run.py']+(['--refit'] if a.refit else []),cwd=a.out,check=True)
print('Analysis complete. Compare the new results and figures with the reference tables.')
