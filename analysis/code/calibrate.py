"""Nested leave-one-scene-out calibration using the frozen 129-target table."""
from resample import *
from scipy.special import expit,logit
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score, log_loss
import scipy, sklearn, sys, statsmodels, json
from importlib.metadata import version
(out/'versions.json').write_text(json.dumps(dict(python=sys.version,**{p:version(p) for p in ['pandas','numpy','scipy','scikit-learn','statsmodels','matplotlib','Pillow']}),indent=2))
r,w=gee(X,Y,ID)
assert r.converged
beta=pd.read_csv(inp/'gee_primary_coefficients.csv').loc[0,['beta0','beta_q','beta_rho']].astype(float)
print(r.params,r.bse,r.cov_struct.dep_params)
assert np.allclose(beta,r.params,atol=1e-7)
pd.DataFrame(dict(term=['constant','lnq','rho'],estimate=r.params,se=r.bse,correlation=r.cov_struct.dep_params)).to_csv(out/'main_gee.csv',index=False)
pred=f.copy()
pred['geo']=f.pred_M_geo
pred['minimum']=f.pred_M_min
log=[];inner=[];weights=[]
def apply_fit(test,exclude,outer,stage):
    train=np.flatnonzero(~f.group.isin(exclude))
    assert not set(ID[train]) & set(ID[test])
    assert not set(f.group.iloc[train]) & set(exclude)
    fit,w=gee(X[train],Y[train],ID[train])
    log.append(dict(outer=outer,stage=stage,test=int(f.group.iloc[test[0]]),train_groups=' '.join(map(str,sorted(set(f.group.iloc[train])))),train_targets=len(set(ID[train])),n_test=len(test),converged=fit.converged,warning=w,b0=fit.params[0],bq=fit.params[1],br=fit.params[2]))
    assert fit.converged and np.isfinite(fit.params).all(),log[-1]
    return logit(np.clip(expit(X[test]@fit.params),1e-9,1-1e-9))
for g in G:
    test=T[g]
    train=np.flatnonzero(f.group!=g)
    outer_z=apply_fit(test,[g],g,'outer')
    z=np.full(len(f),np.nan)
    for h in G:
        if h==g:continue
        z[T[h]]=apply_fit(T[h],[g,h],g,'inner')
    assert np.all(np.isnan(z[test])) and np.isfinite(z[train]).all()
    inner.append(f.loc[train,['id','condition_id','group','y']].assign(outer=g,inner_logit=z[train]))
    pred.loc[test,'raw']=expit(outer_z)
    pred.loc[test,'prevalence']=Y[train].mean()
    for scheme in ('offset','affine'):
        def obj(t):
            a,s=t
            eta=a+s*z[train]
            err=expit(eta)-Y[train]
            value=(np.logaddexp(0,eta)-Y[train]*eta).sum()/27+(a*a+(s-1)**2)/2
            return value,np.array([err.sum()/27+a,err@z[train]/27+s-1])
        opt=minimize(obj,[0.,1.],jac=True,bounds=[(None,None),(1,1) if scheme=='offset' else (0,None)],method='L-BFGS-B',options=dict(ftol=1e-14,gtol=1e-9))
        assert opt.success
        a,s=opt.x
        weights.append(dict(group=g,scheme=scheme,intercept=a,slope=s,train_n=len(train),objective=opt.fun))
        pred.loc[test,scheme]=expit(a+s*outer_z)
delta=abs(pred.raw-f.pred_M_parallel).max()
print('Prediction replay sup error',delta)
assert delta<1e-7
pred.to_csv(out/'outer_predictions.csv',index=False)
pd.concat(inner).to_csv(out/'inner_predictions.csv',index=False)
pd.DataFrame(log).to_csv(out/'fit_audit.csv',index=False)
pd.DataFrame(weights).to_csv(out/'calibrators.csv',index=False)
print(pd.DataFrame(weights))
res=[];bins=[];thr=[]
for name in ['prevalence','geo','minimum','raw','offset','affine']:
    for g,dd in [('pooled',pred),*pred.groupby('group')]:
        y=dd.y.to_numpy()
        p=dd[name].to_numpy()
        row=dict(method=name,unit=str(g),n=len(y),targets=dd.id.nunique(),observed=y.mean(),prediction=p.mean(),bias=p.mean()-y.mean(),brier=np.mean((p-y)**2),logloss=log_loss(y,p,labels=[0,1]),auc=roc_auc_score(y,p) if len(set(y))>1 else np.nan)
        for nb in [5,10,15]:
            ece=0
            for i in range(nb):
                sel=(np.minimum((p*nb).astype(int),nb-1)==i)
                m=sum(sel)
                bins.append(dict(method=name,unit=g,nb=nb,lo=i/nb,hi=(i+1)/nb,n=m,obs=y[sel].mean() if m else None,pred=p[sel].mean() if m else None))
                if m:ece+=abs((p[sel]-y[sel]).sum())/len(p)
            row['ece'+str(nb)]=ece
        res.append(row)
        for r0 in [.8,.85,.9,.95]:
            ix=p>=r0
            thr.append(dict(method=name,unit=g,R=r0,n=ix.sum(),groups=dd.loc[ix,'group'].nunique(),targets=dd.loc[ix,'id'].nunique(),hits=sum(y[ix]),mean_pred=p[ix].mean() if ix.any() else None,observed=y[ix].mean() if ix.any() else None,gap_to_target=y[ix].mean()-r0 if ix.any() else None))
m=pd.DataFrame(res)
macro=m[m.unit!='pooled'].groupby('method')[['brier','logloss','auc','bias','ece5','ece10','ece15']].mean().reset_index().assign(unit='macro')
m=pd.concat([m,macro])
for name,t in [('metrics',m),('calibration_bins',bins),('thresholds',thr)]:pd.DataFrame(t).to_csv(out/(name+'.csv'),index=False)
print(m[m.unit.isin(['macro','pooled']) | (m.method=='raw')].round(5).to_string(index=False))
print(pd.DataFrame(thr).query("unit=='pooled' and method in ('raw','affine','offset')").to_string(index=False))
