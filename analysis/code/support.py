from design import *
g=pd.read_csv(inp/'grid.csv')
f=pd.read_csv(inp/'fit.csv')
g0=g[(g.class_name!='block') & (g.clean_detected==1)]
m=g0.groupby(['alpha','blur_px']).agg(hits=('y','sum'),n=('id','size'),rate=('y','mean')).reset_index()
m.to_csv(out/'retention_grid.csv',index=False)
print(m.pivot(index='alpha',columns='blur_px',values='rate'))
g[(g.condition_id=='a100_b00')].groupby('class_name').agg(hits=('y','sum'),n=('id','size'),recall=('y','mean')).to_csv(out/'recall.csv')
cut=[0,8.775,16,32,64,128,192,256,384,512,622.0000001,641]
f['band']=pd.cut(f.q,cut,right=False,labels=['<8.775','8.775–16','16–32','32–64','64–128','128–192','192–256','256–384','384–512','512–622','>622'])
stats=f.groupby(['band','blur_px'],observed=False).agg(rows=('id','size'),targets=('id','nunique'),groups=('group','nunique'),observed=('y','mean')).reset_index()
stats.to_csv(out/'joint.csv',index=False)
f.groupby(['group','class_name']).agg(targets=('id','nunique'),rows=('id','size'),low=('q','min'),high=('q','max'),rate=('y','mean')).to_csv(out/'group_range.csv')
def local(designs,path):
    a=[]
    for _,row in designs.iterrows():
        if not row.feasible:continue
        q=row.q;b=row.b
        low=2*np.floor((b+1e-8)/2);high=2*np.ceil((b-1e-8)/2)
        for e in [.025,.05,.10,.20]:
            for restrict in (True,False):
                for blur in sorted(set([low,high])):
                    ss=f[(abs(f.q/q-1)<=e+1e-12)&(f.blur_px==blur)]
                    if restrict:ss=ss[ss.q.between(ql-1e-8,qh+1e-8)]
                    a.append(dict(R=row.R,policy=row.policy,fraction=row.get('fraction',0),series=row.get('series','nominal'),q=q,b=b,bandwidth=e,trim=restrict,level=blur,rows=len(ss),targets=ss.id.nunique(),groups=ss.group.nunique(),scene_ids=' '.join(map(str,sorted(ss.group.unique()))),classes=' '.join(sorted(ss.class_name.unique())),hits=ss.y.sum(),observed=ss.y.mean(),nearest_q_distance=min(abs(f[f.blur_px==blur].q-q))))
    t=pd.DataFrame(a)
    t.to_csv(out/path,index=False)
    return t
p=pd.read_csv(out/'nominal.csv')
t=local(p[p.policy!='free'],'neighbourhoods.csv')
print(t.query('trim and bandwidth in [0.05,0.1]').round(4).to_string(index=False))
if (out/'margin.csv').exists():local(pd.read_csv(out/'margin.csv'),'margin_support.csv')
