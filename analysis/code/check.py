"""Independent grid check of the simultaneous scenario constraint and reporting tables."""
from design import *
from resample import G
import json
au=pd.read_csv(out/'fit_audit.csv')
assert len(au)==36 and au.converged.all()
for row in au.itertuples():
    groups=set(map(int,row.train_groups.split()))
    assert groups==set(G)-{row.outer,row.test}
dd=pd.read_csv(out/'target_cluster_draws.csv')
assert len(dd)==2000 and dd.archive_check_maxdiff.count()==20
T=pd.read_csv(out/'margin.csv')
allfits=pd.read_csv(out/'all_designs.csv')
assert len(allfits)==(2000+dd.converged.sum())*8
assert allfits[~allfits.feasible].speed.isna().all()
assert allfits.loc[allfits.feasible & (allfits.sign<=0),'location'].eq('lower').all()
assert np.isfinite(allfits.loc[allfits.feasible,'speed']).all()
f=pd.read_csv(inp/'fit.csv')
fit=pd.read_csv(out/'main_gee.csv').estimate.values
dense=[]
for name,b in archive():
    for R in rs:
        # Sort the available detection budgets directly on a log grid. Include the full domain.
        data=T[(T.series==name)&(T.R==R)]
        best=np.full(len(data),-np.inf)
        qgrid=np.geomspace(ql,qh,12001)
        logp=logit(R)
        for q in np.array_split(qgrid,60):
            budget=(b[:,0,None]+b[:,1,None]*np.log(q)-logp)/(-b[:,2,None])
            budget.sort(axis=0)
            common=np.minimum((main[0]+main[1]*np.log(q)-logp)/(-main[2]),B/q)
            for i,r in enumerate(data.itertuples()):
                u=np.minimum(common,budget[-int(r.required)]) if r.required else common
                if r.policy=='full':u=np.minimum(u,K/q-H)
                best[i]=max(best[i],u.max())
        for val,r in zip(best,data.itertuples()):
            if r.feasible:assert -1e-9<=r.rho-val<.00025,(r,val)
            else: assert val<0
            dense.append(dict(series=name,R=R,policy=r.policy,fraction=r.fraction,grid_max=val,exact=r.rho,gap=r.rho-val))
pd.DataFrame(dense).to_csv(out/'grid_verification.csv',index=False)
t=pd.read_csv(out/'outer_predictions.csv')
report=dict(numerical_max_logq_error=allfits.W_Brent_diff.max(),direct_max_speed_error_normalized=allfits.direct_error.max(),grid_max_gap_normalized=pd.DataFrame(dense).gap.max(),pred_max_diff=abs(t.raw-t.pred_M_parallel).max(),cluster_replay_diff=dd.archive_check_maxdiff.max(),nested_fits=len(au),n_scenario_policies=len(dense),n_designs=len(allfits))
print(report)
(out/'verification.json').write_text(json.dumps(report,indent=2))

# Match by original draw identifier, including after any target-level convergence failures.
has04=dd.loc[dd.draw.str.split('-').apply(lambda z:'4' in z),'iteration']
allfits['contains_04']=allfits.draw.isin(has04)
allfits.groupby(['series','policy','R','contains_04']).feasible.agg(['sum','size','mean']).to_csv(out/'composition.csv')
for k,t in allfits.groupby(['series','policy']):
    mv=t.pivot(index='draw',columns='R',values='speed').fillna(-1)
    assert np.all(np.diff(mv.to_numpy(),axis=1)<=1e-8)
coef=[]
for name,b in archive():
    for col,v in zip(pars,b.T):
        coef.append(dict(series=name,term=col,n=len(v),negative=(v<0).sum(),positive=(v>0).sum(),p025=np.quantile(v,.025),median=np.median(v),p975=np.quantile(v,.975)))
pd.DataFrame(coef).to_csv(out/'coefficients_summary.csv',index=False)

