"""Audit every saved scenario with the historical cluster definition, seed and draw order."""
from resample import *
b=pd.read_csv(inp/'bootstrap_coefficients.csv')
draws=pd.read_csv(out/'target_cluster_draws.csv')
audit=[]
for i,row in draws.iterrows():
    picks=list(map(int,row.draw.split('-')))
    ix=np.concatenate([T[g] for g in picks])
    reps=np.repeat(np.arange(len(G)),[len(T[g]) for g in picks])
    line=dict(iteration=i,draw=row.draw,n04=picks.count(4))
    try:
        r,w=gee(X[ix],Y[ix],reps)
        delta=abs(r.params-b.loc[i,['beta0','beta_q','beta_rho']].to_numpy(float))
        line.update(converged=r.converged,warning=w,max_change=delta.max(),b0=r.params[0],bq=r.params[1],br=r.params[2])
    except Exception as ex:line.update(converged=False,warning=str(ex))
    audit.append(line)
t=pd.DataFrame(audit)
t.to_csv(out/'replay.csv',index=False)
print(t.converged.value_counts(),t.max_change.describe(),t.nlargest(3,'max_change').to_string(index=False))
