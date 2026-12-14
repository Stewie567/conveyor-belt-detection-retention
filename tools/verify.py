"""Read-only, standard-library integrity and provenance checks. No fitting or inference."""
from pathlib import Path
import csv, hashlib, json, math, argparse, collections, zipfile
root=Path(__file__).resolve().parents[1]
def manifest(path):
    return {name:dig for dig,name in (line.split('  ',1) for line in path.read_text('utf8').splitlines())}
def check(ok,message):
    if not ok:raise ValueError(message)
def digest(f):
    h=hashlib.sha256()
    with f.open('rb') as b:
        for block in iter(lambda:b.read(2**20),b''):h.update(block)
    return h.hexdigest()
def rows(rel):
    with (root/rel).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def verify(assets=None,unpacked=False):
    for rel,h in manifest(root/'SHA256SUMS.txt').items():
        check(digest(root/rel)==h,rel)
    sp=rows('data/split_per_image.csv')
    split={r['image_name']:r for r in sp}
    check(len(sp)==len(split)==2252,'file identities')
    check(collections.Counter(r['split'] for r in sp)==dict(train=1489,val=541,test=222),'partition')
    groups=collections.defaultdict(set)
    for r in sp:groups[r['super_group_id']].add(r['split'])
    check(len(groups)==11 and all(len(s)==1 for s in groups.values()),'scene leakage')
    files=manifest(root/'data/files.sha256')
    check(len(files)==4504 and len({v for k,v in files.items() if k.startswith('images/')})==2252,'hash manifest')
    for name,r in split.items():
        check('images/'+r['split']+'/'+name in files and 'labels/'+r['split']+'/'+Path(name).stem+'.txt' in files,name)
    if assets:
        for rel,h in manifest(root/'ASSETS.sha256').items():check(digest(assets/rel)==h,rel)
        with zipfile.ZipFile(assets/'dataset-v1.0.0.zip') as z:
            check(z.testzip() is None,'dataset CRC')
            counts=collections.Counter()
            for n,h in files.items():
                b=z.read('dataset/'+n)
                check(hashlib.sha256(b).hexdigest()==h,n)
                if n.startswith('labels/'):counts[n.split('/')[1]]+=len(b.splitlines())
            check(counts==dict(train=4988,val=1084,test=448),'label totals')
        print('Release assets and all 4504 original files verified.')
    if unpacked:
        for rel,h in files.items():check(digest(root/'dataset'/rel)==h,rel)
        check(digest(root/'dataset/analysis/split_per_image.csv')==digest(root/'data/split_per_image.csv'),'split')
    records=rows('experiment/records/instance_results.csv')
    grid=rows('analysis/inputs/grid.csv')
    key=lambda r:r['image_name']+'::'+r['gt_id']
    ids={k:str(i+1) for i,k in enumerate(sorted(set(map(key,records))))}
    check(len(records)==len(grid)==12544 and len(ids)==448,'record counts')
    index={(r['id'],r['condition_id']):r for r in grid}
    check(len(index)==len(grid) and len(set(k[1] for k in index))==28,'condition keys')
    check({r['image_name'] for r in records}=={k for k,v in split.items() if v['split']=='test'},'test set')
    subset={}; totals=collections.Counter()
    for r in records:
        s=split[r['image_name']]
        check(s['super_group_id']==r['super_group_id'],'group assignment')
        uid=ids[key(r)];cid=r['condition_id'];g=index[uid,cid]
        q=float(r['h_px_original'])*float(r['alpha'])
        check(int(g['group'])==int(s['super_group_id'][-2:]) and g['class_name']==r['class_name'],'labels')
        check(math.isclose(float(g['q']),q) and math.isclose(float(g['rho']),float(r['blur_px'])/q),'variables')
        check(g['y']==r['detected'] and g['clean_detected']==index[uid,'a100_b00']['y']==r['clean_detected'],'outcomes')
        totals[cid]+=int(g['y'])
        if cid!='a100_b00' and g['clean_detected']=='1' and g['class_name']!='block':subset[uid,cid]=g
    check(totals=={r['condition_id']:int(r['TP']) for r in rows('analysis/inputs/condition_results.csv')},'TP')
    fit=rows('analysis/inputs/fit.csv')
    check(len(fit)==len(subset)==3483 and len({r['id'] for r in fit})==129 and len({r['group'] for r in fit})==6,'model population')
    for r in fit:
        g=subset.pop((r['id'],r['condition_id']))
        check(all(g[k]==r[k] for k in ('class_name','group','y','q','rho')),'fit record')
    t=rows('analysis/results/target_cluster_draws.csv');s=rows('analysis/results/replay.csv')
    check(len(s)==len(t)==2000 and all(x['draw']==y['draw'] for x,y in zip(s,t)),'paired scenarios')
    check([sum(r['converged']=='True' for r in series) for series in (t,s)]==[1998,1980],'fit status')
    v=json.loads((root/'analysis/results/verification.json').read_text())
    check(v['nested_fits']==36 and v['n_scenario_policies']==176,'verification record')
    print('Verified 2252 images, 11 groups, 28 conditions, 12544 outcomes, 3483 model records and 2000 paired draws.')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,help='directory containing both release downloads')
    p.add_argument('--unpacked',action='store_true',help='also verify extracted dataset/')
    a=p.parse_args();verify(a.assets,a.unpacked)
