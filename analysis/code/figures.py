"""Publication plots. Every plotted quantity comes from saved tables or Eq. (5)."""
from design import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
from PIL import Image
import json
figdir=base/'figures'
figdir.mkdir(exist_ok=True)
prev=base/'qa'
prev.mkdir(exist_ok=True)
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,'axes.labelsize':9,
 'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'axes.spines.right':False,'axes.spines.top':False,
 'axes.edgecolor':'#637583','axes.linewidth':.7,'axes.labelcolor':'#182D40','text.color':'#142B40',
 'xtick.color':'#293950','ytick.color':'#293950','svg.fonttype':'none','pdf.fonttype':42,'svg.hashsalt':'conveyor',
 'axes.titleweight':'bold','axes.titlelocation':'left','legend.frameon':False,'lines.linewidth':1.6})
blue='#13669E';orange='#BA480A';teal='#007961';ink='#152E48';grey='#627487';purple='#744188'
cmap=LinearSegmentedColormap.from_list('density',['#F1F6FA','#ABCED8','#5497AF','#146385','#103755'])
def save(fig,i):
    dest=figdir/f'Fig{i+1}'
    for ext in ['.pdf','.svg','.png']:
        fig.savefig(dest.with_suffix(ext),dpi=600,facecolor='white',bbox_inches='tight',pad_inches=.06)
    im=Image.open(dest.with_suffix('.png')).convert('RGB')
    im.save(dest.with_suffix('.png'),dpi=(600,600))
    print(i,im.size)
    im.thumbnail((1000,800))
    im.save(prev/f'fig{i+1}.png')
    plt.close(fig)
def setup(ax,title,x,y):
    ax.set_title(title,pad=9)
    ax.set_xlabel(x);ax.set_ylabel(y)
    ax.grid(axis='y',color='#DBE4EB',lw=.6)
    ax.set_axisbelow(True)
def mat(ax,df,title,ylabel,percent=False):
    a=df.to_numpy()
    ax.imshow(a,cmap=cmap,aspect='auto',vmin=0,vmax=1 if percent else a.max())
    ax.set_title(title,pad=10)
    ax.set_yticks(range(len(a)),df.index)
    ax.set_xticks(range(7),df.columns)
    ax.set(xlabel='Blur length, b (pixels)',ylabel=ylabel)
    ax.tick_params(length=0,pad=5)
    for spine in ax.spines.values():spine.set_visible(False)
    for i,j in np.ndindex(a.shape):
        val=a[i,j]
        ax.text(j,i,f'{100*val:.1f}' if percent else str(int(val)),color='white' if val>.56*(1 if percent else a.max()) else ink,ha='center',va='center',fontsize=8.1)
def first():
    fig,ax=plt.subplots(1,2,figsize=(7,2.45),gridspec_kw={'width_ratios':[1,1.8],'wspace':.39})
    a=pd.read_csv(out/'recall.csv').set_index('class_name').loc[['foreign','hole','crack','block']]
    ax[0].barh(range(4),a.recall,height=.55,color=[blue]*3+[grey])
    ax[0].set_yticks(range(4),['Foreign','Hole','Crack','Block'])
    ax[0].invert_yaxis();ax[0].set_xlim(0,1.02)
    for i,v in enumerate(a.recall):ax[0].text(v+.02,i,f'{v:.1%}',va='center',size=8)
    ax[0].xaxis.set_major_formatter(PercentFormatter(1,0))
    ax[0].set_title('(a)  Reference recall',pad=10);ax[0].set_xlabel('All annotated instances')
    ax[0].set_xticks([0,.5,1])
    r=pd.read_csv(out/'retention_grid.csv').pivot(index='alpha',columns='blur_px',values='rate').sort_index(ascending=False)
    r.index=[f'{i:.2f}' for i in r.index]
    mat(ax[1],r,'(b)  Conditional retention (%)','Scale factor, α',True)
    save(fig,1)
def second():
    fig,axs=plt.subplots(1,2,figsize=(7.0,2.93),gridspec_kw={'wspace':.37})
    m=pd.read_csv(out/'metrics.csv')
    bins=pd.read_csv(out/'calibration_bins.csv').query("unit=='pooled' and nb==10 and n>0")
    ax,ay=axs
    setup(ax,'(a)  Pooled calibration','Mean prediction in bin','Observed fraction')
    setup(ay,'(b)  Error by held-out scene','Scene group (targets)','Mean prediction − observed')
    ax.plot([0,1],[0,1],ls='--',c=grey,lw=1,zorder=0)
    ay.axhline(0,c=grey,lw=1)
    for j,(name,col,marker,label) in enumerate([('raw',blue,'o','GEE'),('offset',orange,'^','Offset'),('affine',teal,'s','Affine')]):
        a=bins[bins.method==name]
        ax.scatter(a.pred,a.obs,marker=marker,s=26,edgecolor=col,facecolor='none' if j else col,lw=1.15,label=label)
        t=m[(m.method==name)&~m.unit.isin(['pooled','macro'])]
        ay.bar(np.arange(6)+(j-1)*.24,t.bias,width=.226,color=col,hatch=['','///','..'][j],edgecolor='white',lw=.25)
    ax.set(xlim=(-.025,1.025),ylim=(-.025,1.025))
    ax.legend(loc='lower right',handletextpad=.2)
    ay.set_xticks(range(6),[f'{int(k):02d}\n({int(n)})' for k,n in zip(t.unit,t.targets)])
    ay.set_ylim(min(-.65,m.bias.min()-.03),.35)
    save(fig,2)
def third():
    p=pd.read_csv(out/'nominal.csv')
    fig,(ax,ay)=plt.subplots(1,2,figsize=(7,2.95),gridspec_kw={'wspace':.33})
    data=[]
    for a,r,low,high,top,title in [(ax,.80,30,410,1.24,'(a)  Retention target 0.80'),(ay,.90,450,635,.183,'(b)  Retention target 0.90')]:
        q=np.linspace(low,high,1500)
        det=V*(main[0]+main[1]*np.log(q)-logit(r))/(-main[2])
        setup(a,title,'Target sampling, q (pixels)','Speed (m/s)')
        a.plot(q,det,color=blue,label='Detection')
        a.plot(q,V*B/q,color=orange,ls='--',label='Blur limit')
        if r==.80:a.plot(q,V*L/q,color=grey,ls=':',lw=2,label='Overlap')
        else:
            a.plot(q,V*(K/q-H),color=teal,ls='-.',label='Full view')
            a.axvspan(622,635,color='#E8EDF1')
            a.axvline(622,color=grey,ls=':',lw=1)
        a.set(xlim=(low,high),ylim=(0,top))
        for k,kind in enumerate(['free','original'] if r==.8 else ['original','full']):
            row=p[(p.R==r)&(p.policy==kind)].iloc[0]
            a.plot(row.q,row.speed,'o' if k==0 else 's',mec=ink,mfc='white' if k==0 else ink,ms=6)
            a.annotate(f'{row.speed:.3f}',(row.q,row.speed),xytext=((-12,-24) if not k else (-36,-4)) if r==.8 else ((-23,-18) if not k else (-10,15)),bbox=dict(facecolor='white',alpha=.93,edgecolor='none',pad=.4),textcoords='offset points',fontsize=8,weight='bold')
        a.legend(loc='upper center',bbox_to_anchor=(.5,-.22),fontsize=7.45,ncol=3,columnspacing=.64,handletextpad=.35,handlelength=1.33,borderpad=.1)
        data.append(pd.DataFrame(dict(R=r,q=q,detection=det,overlap=V*L/q,blur=V*B/q,full=V*(K/q-H))))
    pd.concat(data).to_csv(out/'figure3_curves.csv',index=False)
    save(fig,3)
def fourth():
    a=pd.read_csv(out/'joint.csv')
    fig,ax=plt.subplots(1,2,figsize=(7,3.48),gridspec_kw={'wspace':.42})
    for x,k,t in zip(ax,['targets','groups'],['(a)  Distinct targets','(b)  Distinct scene groups']):
        table=a.pivot(index='band',columns='blur_px',values=k).loc[a.band.unique()]
        mat(x,table,t,'Target sampling, q (pixels)' if k=='targets' else '')
    save(fig,4)
def fifth():
    m=pd.read_csv(out/'margin.csv').query("policy=='original'")
    s=pd.read_csv(out/'design_summary.csv').query("policy=='original'")
    fig,(a,b)=plt.subplots(1,2,figsize=(7,3.05),gridspec_kw={'wspace':.36,'width_ratios':[1,1.24]})
    setup(a,'(a)  Re-optimized per draw','Retention target','Draws with a feasible design (%)')
    setup(b,'(b)  One design across draws','Minimum share of draws (%)','Speed (m/s)')
    for j,(ser,col,marker,label) in enumerate([('archive',blue,'o','Scene clusters'),('target',orange,'s','Target clusters')]):
        t=s[s.series==ser]
        a.bar(np.arange(4)+(j-.5)*.35,100*t.feasible/t.total,width=.33,color=col,hatch='///' if j else '',edgecolor='white',lw=.3,label=label)
        for i,h in enumerate(100*t.feasible/t.total):
            a.text(i+(j-.5)*.38,h+2,f'{h:.0f}',ha='center',fontsize=7.1)
        for r,style in zip([.80,.85,.90],['-','--',':']):
            p=m[(m.series==ser)&(m.R==r)]
            b.plot(100*p.fraction,p.speed,ls=style,c=col,marker=marker,mfc='white' if j else col,ms=3.8 if j else 6.6,lw=1.35 if j else 2.1,zorder=4 if j else 2)
    a.set_xticks(range(4),['0.80','0.85','0.90','0.95'])
    a.set_ylim(0,114);a.set_yticks([0,25,50,75,100])
    a.legend(loc='upper center',bbox_to_anchor=(.49,-.22),ncol=2,handlelength=1.2,columnspacing=.8)
    b.set(xlim=(-3,103),ylim=(0,.63))
    for r,style in zip([.80,.85,.90],['-','--',':']):b.plot([],[],ls=style,color=ink,label=f'{r:.2f}')
    b.legend(loc='upper center',bbox_to_anchor=(.5,-.22),ncol=3,handlelength=1.7,columnspacing=.9)
    save(fig,5)
if __name__=='__main__':
    first();second();third();fourth()
    if (out/'margin.csv').exists():fifth()
