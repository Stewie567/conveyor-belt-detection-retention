"""Run in a fresh copy. The default uses the stored paired fits. --refit regenerates them."""
from pathlib import Path
import os,subprocess,sys
here=Path(__file__).resolve().parent
os.chdir(here)
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
os.environ['MPLCONFIGDIR']=str(here/'qa'/'mpl')
os.environ['PYTHONIOENCODING']='utf-8'
for sub in ['results','qa','figures']:(here/sub).mkdir(exist_ok=True)
stages=['calibrate']
if '--refit' in sys.argv:stages+=['resample','replay']
stages+=['design','support','check','convergence','figures','framework']
for name in stages:
    print('Running',name,flush=True)
    subprocess.run([sys.executable,'-B',str(here/'code'/(name+'.py'))],check=True)
print('All checks completed.')
