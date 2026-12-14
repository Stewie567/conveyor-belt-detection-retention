"""Replay the three original exchangeable grouped GEE forecasts for comparison with fit.csv."""
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
root=Path(__file__).resolve().parents[1]
rec=pd.read_csv(root/'experiment/records/instance_results.csv')
uid=rec.image_name+'::'+rec.gt_id.astype(str)
ids={k:i+1 for i,k in enumerate(sorted(set(uid)))}
p=pd.read_csv(root/'experiment/records/primary_fit_data.csv')
p['id']=p.gt_uid.map(ids)
f=pd.read_csv(root/'analysis/inputs/fit.csv').set_index(['id','condition_id'])
assert len(f)==len(p)==3483 and p.id.notna().all()
for name in ('geo','min','parallel'):
    err=[]
    for g in sorted(p.super_group_id.unique()):
        tr=p[p.super_group_id!=g];te=p[p.super_group_id==g]
        assert set(tr.gt_uid).isdisjoint(te.gt_uid)
        x=lambda t:sm.add_constant(t[['ln_q_'+name+'_eff','rho_'+name]].astype(float),has_constant='add')
        fit=sm.GEE(tr.y.astype(float),x(tr),groups=tr.gt_uid,family=sm.families.Binomial(),cov_struct=sm.cov_struct.Exchangeable()).fit(maxiter=200)
        expected=f.loc[pd.MultiIndex.from_frame(te[['id','condition_id']]),'pred_M_'+name].to_numpy()
        observed=np.clip(np.asarray(fit.predict(x(te))),1e-9,1-1e-9)
        err.append(np.max(np.abs(expected-observed)))
    print(name,'maximum prediction discrepancy',max(err))
    assert max(err)<1e-6
