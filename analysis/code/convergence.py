"""A secondary check only. Retain all 2000 archived vectors in the primary reproduction."""
from design import *
rep=pd.read_csv(out/'replay.csv')
assert len(rep)==2000 and rep.max_change.max()<1e-7
sel=rep[rep.converged].iteration.values
beta=next(archive())[1][sel]
t=pd.read_csv(out/'all_designs.csv')
t=t[(t.series=='archive') & t.draw.isin(sel)]
df=t.groupby(['policy','R']).agg(n=('draw','size'),feasible=('feasible','sum'),median_speed=('speed','median'),median_Fmm=('Fmm','median'))
df.to_csv(out/'converged_archive_designs.csv')
print(df)
trade=pd.DataFrame([margin(beta,r,tag,v) for r in rs for tag in ['original','full'] for v in [0,.4,.5,.6,.7,.75,.8,.85,.9,.95,1.]])
trade.to_csv(out/'converged_archive_margin.csv',index=False)
print(trade[trade.policy=='original'].pivot(index='R',columns='fraction',values='speed').to_string())
print(trade[(trade.policy=='original') & (trade.fraction==0)].to_string())
print(pd.read_csv(out/'coefficients_summary.csv'))
