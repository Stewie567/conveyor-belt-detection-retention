"""Compare a fixed-checkpoint rerun with archived per-annotation matches."""
from pathlib import Path
import csv
root=Path(__file__).resolve().parents[1]
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return {(r['image_name'],r['gt_id'],r['condition_id']):r['detected'] for r in csv.DictReader(f)}
ref=read(root/'experiment/records/instance_results.csv')
run=read(root/'work/instance_results.csv')
if ref.keys()!=run.keys() or len(run)!=12544:raise SystemExit('Annotation or condition keys differ.')
n=sum(ref[k]!=run[k] for k in ref)
print('Different binary matches:',n,'of',len(ref))
if n:raise SystemExit('Review numerical, platform and dependency differences before interpreting the new run.')
