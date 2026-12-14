"""Analytical and numerical design, signed slopes, conditional full-view extension."""
from pathlib import Path
import numpy as np
import pandas as pd
from math import log,exp,ceil
from scipy.special import logit,lambertw,wrightomega,expit
from scipy.optimize import brentq,minimize_scalar
base=Path(__file__).resolve().parents[1]
out=base/'results'
inp=base/'inputs'
pars=['beta0','beta_q','beta_rho']
main=pd.read_csv(inp/'gee_primary_coefficients.csv')[pars].values[0]
rs=[.80,.85,.90,.95]
ql,qh=np.percentile(pd.read_csv(inp/'fit.csv').q,[5,95])
assert np.allclose([ql,qh],[8.775,622])
N,d,te,fr,overlap=640,.013,.002,30,.10
V=d/te
L=N*te*fr*(1-overlap)
K=N*te*fr
H=te*fr
B=12.
def limits(tag):
    return [(L,0.,'frame')]+([(B,0.,'support')] if tag!='free' else [])+([(K,H,'full')] if tag=='full' else [])
def solve(beta,r,tag,lo=ql,hi=qh):
    b0,bq,br=beta
    if br>=0:raise ValueError('blur inversion not applicable')
    lim=limits(tag)
    lo0=lo;hi0=hi
    if tag=='full':hi=min(hi,N)
    m=logit(r)
    a=(b0-m)/(-br)
    s=bq/(-br)
    z=dict(R=r,policy=tag,sign=np.sign(bq),feasible=False,active='empty',location='empty')
    if hi<lo:return z
    tl,th=log(lo),log(hi)
    if s>0:tl=max(tl,-a/s)
    elif s<0:th=min(th,-a/s)
    elif a<0:return z
    if tl>th+1e-13:return z
    th=max(tl,th)
    def det(t):return a+s*t
    def ceiling(t):return min(k*exp(-t)-h for k,h,_ in lim)
    def budget(t):return min(det(t),ceiling(t))
    def gap(t):return det(t)-ceiling(t)
    if s<=0 or gap(tl)>=0:t=tl
    elif gap(th)<=0:t=th
    else:t=brentq(gap,tl,th,xtol=1e-14)
    if s>0:
        # u=a+s log q and u=k/q-h, so q=k/[s W(k exp((a+h)/s)/s)].
        def tw(k,h):
            arg=log(k/s)+(a+h)/s
            w=lambertw(exp(arg)).real if -650<arg<650 else wrightomega(arg)
            return log(k/s)-log(w) if w>0 else -(a+h)/s
        tw0=min(tw(k,h) for k,h,_ in lim)
        z.update(tW=tw0,W_Brent_diff=abs(t-np.clip(tw0,tl,th)))
    q=exp(t)
    u=max(0,budget(t))
    bounds={'detection':det(t),**{label:k/q-h for k,h,label in lim}}
    active='+'.join(key for key,val in bounds.items() if abs(val-u)<1e-9)
    mode='lower' if abs(q-lo0)<1e-7 else 'upper' if abs(q-hi0)<1e-7 else 'interior'
    # Independent direct scalar optimization of the lower envelope, endpoints included.
    opt=minimize_scalar(lambda x:-budget(x),bounds=(tl,th),method='bounded',options={'xatol':1e-14})
    check=max(budget(tl),budget(th),-opt.fun)
    assert abs(u-check)<1e-6 and min(bounds.values())>-1e-8
    assert b0+bq*t+br*u>=m-1e-8
    z.update(feasible=True,qlo=exp(tl),qhi=exp(th),width=exp(th)-exp(tl),q=q,rho=u,speed=V*u,Fmm=1000*d*N/q,b=q*u,active=active,location=mode,direct_error=abs(u-check),**bounds)
    return z

def signed_count(beta,q,u,r):
    return int(np.sum(beta[:,0]+beta[:,1]*np.log(q)+beta[:,2]*u>=logit(r)-1e-11))

def margin(beta,r,policy,fraction):
    """Maximum nominal speed under an extra simultaneous empirical scenario count.
    For fixed u each nonzero slope admits a half-line in log q. Search events inclusively."""
    assert np.all(beta[:,2]<0) and main[1]>0 and main[2]<0
    n=len(beta)
    need=ceil(n*fraction-1e-10)
    m=logit(r)
    def inside(u):
        l=max(log(ql),(m-main[0]-main[2]*u)/main[1])
        h=min([log(qh)]+[log(k/(u+v)) for k,v,_ in limits(policy) if u+v>0])
        if l>h:return None
        if need==0:return l
        z=m-beta[:,0]-beta[:,2]*u
        b=beta[:,1]
        starts=np.sort(z[b>0]/b[b>0])
        ends=np.sort(z[b<0]/b[b<0])
        # Count can rise only at the left domain endpoint or a positive-slope start.
        t=np.r_[l,starts[(starts>l)&(starts<=h)]]
        count=np.searchsorted(starts,t,side='right')+len(ends)-np.searchsorted(ends,t,side='left')+((b==0)&(z<=0)).sum()
        ix=np.flatnonzero(count>=need)
        return t[ix[0]] if len(ix) else None
    row=dict(R=r,policy=policy,fraction=fraction,required=need,n=n,feasible=False)
    if inside(0) is None:return row
    low=0.;high=B/ql+1
    for _ in range(55):
        mid=(low+high)/2
        if inside(mid) is not None:low=mid
        else:high=mid
    q=exp(inside(low))
    hits=signed_count(beta,q,low,r)
    assert hits>=need and inside(low+1e-9) is None
    nominal=solve(main,r,policy)
    row.update(feasible=True,q=q,rho=low,speed=V*low,Fmm=1000*d*N/q,b=low*q,hits=hits,
        nominal_P=expit(main[0]+main[1]*log(q)+main[2]*low),loss=1-low/nominal['rho'])
    return row
def archive():
    yield 'archive',pd.read_csv(inp/'bootstrap_coefficients.csv')[pars].values
    other=pd.read_csv(out/'target_cluster_draws.csv')
    yield 'target',other.loc[other.converged,pars].values
if __name__=='__main__':
    ref=pd.read_csv(inp/'final_optima_SUPPORT_FIXED.csv')
    checks=[]
    for i,r in enumerate(rs):
        for k,label in [(L,'model'),(B,'support')]:
            a=(main[0]-logit(r))/(-main[2]);s=main[1]/(-main[2])
            q=k/(s*lambertw(k/s*exp(a/s)).real)
            x=brentq(lambda x:a-s*log(x)-k*x,1e-12,1.,xtol=1e-16)
            assert abs(q-ref['q_'+label][i])<1e-6 and abs(1/q-x)<1e-12
            checks.append(dict(R=r,branch=label,qW=q,qBrent=1/x,x_diff=abs(1/q-x),rho=k/q,blur=k,zero_q=exp(-a/s)))
    pd.DataFrame(checks).to_csv(out/'switch_checks.csv',index=False)
    p=pd.DataFrame([solve(main,r,t) for r in rs for t in ('free','original','full')])
    p.to_csv(out/'nominal.csv',index=False)
    print(p[['R','policy','qlo','qhi','q','rho','speed','Fmm','b','active','location']].to_string(index=False))
    assert np.allclose(p.query("policy=='original'").q.iloc[:3],ref.q_final.iloc[:3].astype(float))
    assert not solve(main,.8,'full',641,700)['feasible']
    assert solve(main,.8,'full',640,640)['speed']<1e-10
    assert solve([3,0,-4],.8,'original')['location']=='lower'
    assert solve([4,-.1,-4],.8,'original')['location']=='lower'
    assert not solve([0,0,-4],.8,'original')['feasible']
    rows=[];summary=[];fixed=[];trade=[]
    for series,beta in archive():
        draw_ids=np.arange(len(beta)) if series=='archive' else pd.read_csv(out/'target_cluster_draws.csv').query('converged').iteration.values
        assert np.isfinite(beta).all() and (beta[:,2]<0).all()
        for tag in ['original','full']:
            for r in rs:
                t=pd.DataFrame([dict(draw=int(draw_ids[i]),series=series,**solve(b,r,tag)) for i,b in enumerate(beta)])
                rows.append(t)
                assert t.W_Brent_diff.max()<1e-9
                a=t[t.feasible]
                rec=dict(series=series,policy=tag,R=r,total=len(t),feasible=len(a),nonpositive=sum(t.sign<=0),nonpositive_feasible=sum(a.sign<=0),lower=sum(a.location=='lower'),upper=sum(a.location=='upper'),switch=sum(a.active.str.contains('\\+')))
                for col in ['speed','Fmm','qlo','qhi','width']:
                    for pc in [.025,.5,.975]:
                        rec[col+'_'+str(pc)]=a[col].quantile(pc)
                summary.append(rec)
                nom=solve(main,r,tag)
                if nom['feasible']:
                    hits=signed_count(beta,nom['q'],nom['rho'],r)
                    fixed.append(dict(series=series,policy=tag,R=r,n=len(beta),hits=hits,share=hits/len(beta)))
                for v in [0,.40,.50,.60,.70,.75,.80,.85,.90,.95,1.0]:
                    trade.append(dict(series=series,**margin(beta,r,tag,v)))
    allrows=pd.concat(rows)
    allrows.to_csv(out/'all_designs.csv',index=False)
    allrows.groupby(['series','policy','R','sign','active','location']).size().rename('n').reset_index().to_csv(out/'active_counts.csv',index=False)
    print('max errors',allrows.W_Brent_diff.max(),allrows.direct_error.max())
    for name,obj in [('design_summary',summary),('fixed',fixed),('margin',trade)]:
        t=pd.DataFrame(obj);t.to_csv(out/(name+'.csv'),index=False)
        if name=='margin':print(t[t.policy=='original'].pivot(index=['series','R'],columns='fraction',values='speed').round(5).to_string())
        else:print(t[t.policy=='original'].iloc[:,:16].round(5).to_string(index=False))
