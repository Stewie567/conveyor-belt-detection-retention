"""Use identical seed-42 scene draws to audit archived coefficients and change working clusters only."""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm

base=Path(__file__).resolve().parents[1]
inp=base/'inputs'
out=base/'results'
out.mkdir(exist_ok=True)
f=pd.read_csv(inp/'fit.csv')
G=sorted(f.group.unique())
X=np.c_[np.ones(len(f)),np.log(f.q),f.rho]
Y=f.y.values.astype(float)
ID=f.id.to_numpy()
T={g:np.flatnonzero(f.group==g) for g in G}

def gee(x,y,groups):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        r=sm.GEE(y,x,groups,family=sm.families.Binomial(),cov_struct=sm.cov_struct.Exchangeable()).fit(maxiter=200)
    return r,','.join(sorted(set(v.category.__name__ for v in w)))

if __name__=='__main__':
    b=pd.read_csv(inp/'bootstrap_coefficients.csv')
    rng=np.random.default_rng(42)
    draws=rng.choice(G,(2000,len(G)),replace=True)
    assert len(b)==2000
    result=[]
    for i,draw in enumerate(draws):
        ix=np.concatenate([T[g] for g in draw])
        rep=np.repeat(np.arange(len(G)),[len(T[g]) for g in draw])
        item=dict(iteration=i,draw='-'.join(map(str,draw)),scenes=len(set(draw)),rows=len(ix))
        if i<20:
            check,w=gee(X[ix],Y[ix],rep)
            delta=max(abs(check.params-b.loc[i,['beta0','beta_q','beta_rho']].values))
            item['archive_check_maxdiff']=delta
            assert delta<1e-6,(delta,i)
        try:
            r,w=gee(X[ix],Y[ix],rep*1000+ID[ix])
            item.update(converged=bool(r.converged and np.all(np.isfinite(r.params))),warning=w,
                beta0=r.params[0],beta_q=r.params[1],beta_rho=r.params[2])
        except Exception as ex:
            item.update(converged=False,warning=str(ex))
        result.append(item)
        if (i+1)%250==0:print(i+1,flush=True)
    df=pd.DataFrame(result)
    df.to_csv(out/'target_cluster_draws.csv',index=False)
    print(df.groupby('converged').size(),df.archive_check_maxdiff.max(),df.describe().T)
