"""Editable Figure 1. Layout coordinates and font sizes in typographic points."""
import json
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
W,H=456,282
ink,blue,teal,line='#172F43','#22577B','#106961','#415D6D'
paper,cool,mint='#F2F6F9','#EAF2F9','#E8F5F1'
objects=[]
def obj(kind,loc,**kw):
    objects.append(dict(id=f'item_{len(objects)+1:02}',kind=kind,xy=loc,**kw))
def rect(x,y,w,h,c):obj('box',[x,y,w,h],fill=c)
def label(x,y,tx,size=9.2,c=ink,b=False):
    obj('text',[x,y],s=tx,pt=size,color=c,bold=b)
def arrow(x,y,X,Y):
    if y==Y:pts=[[X-5,Y-2.65],[X,Y],[X-5,Y+2.65]];X-=4.6
    else:pts=[[X-2.65,Y-4.8],[X,Y],[X+2.65,Y-4.8]];Y-=4.5
    obj('edge',[x,y,X,Y],color=line,lw=1.1)
    obj('tip',pts,fill=line)
def panel(x,y,w,h,title,lines,c=blue,bg=cool):
    rect(x,y,w,h,bg);rect(x,y,2.5,h,c)
    label(x+w/2,y+11.6,title,10.45,c,True)
    for i,s in enumerate(lines):label(x+w/2,y+25+i*11.6,s)
panel(1,1,210,44,'Controlled degradation',['4 sampling factors × 7 blur lengths','222 test images per condition'])
panel(245,1,210,44,'Fixed-detector retention',['YOLO11n  •  129 reference detections','27 non-reference conditions per instance'])
arrow(212,23,244,23);arrow(350,45,350,57)
panel(1,58,454,33,'GEE probability modelling',['3483 repeated outcomes across 6 scene groups  •  Working clusters by annotation'])
arrow(228,91,228,103)
panel(1,104,454,33,'Dimensionless physical mapping',['Target sampling and relative displacement link field of view and speed to retention'],ink,paper)
for x in (111,345):arrow(x,137,x,151)
panel(1,152,220,65,'Nominal analytical optimization',['Frame overlap and tested blur range','Optional complete view','Lambert W solution and Brent check'],teal,mint)
panel(235,152,220,65,'Scenario-based common design',['Nominal limits and a coverage requirement','2000 paired scene draws','Interval counting and speed bisection'],teal,mint)
for x in (111,345):arrow(x,217,x,231)
rect(1,232,454,49,ink)
label(228,245,'Operating-boundary assessment and empirical support',10.65,'white',True)
label(228,259,'Candidate speed, field of view and active constraints at each retention target',9.25,'white')
label(228,271,'Held-out calibration and local counts of annotations and scene groups',9.25,'white')
def draw():
    out=ROOT/'figures';qa=ROOT/'qa'
    for f in (out,qa):f.mkdir(exist_ok=True)
    layout=dict(width=W,height=H,units='pt',font='Arial',objects=objects)
    (qa/'master_layout_manifest.json').write_text(json.dumps(layout,ensure_ascii=False,indent=1),encoding='utf8')
    mpl.rcParams.update({'font.family':['Arial','DejaVu Sans'],'svg.fonttype':'none','pdf.fonttype':42,'svg.hashsalt':'fig1'})
    fig=plt.figure(figsize=(W/72,H/72),dpi=144)
    ax=fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(H,0));ax.axis('off')
    for item in objects:
        k=item['kind'];p=item['xy'];gid=item['id']
        if k=='text':
            t=ax.text(*p,item['s'],ha='center',va='center',color=item['color'],fontsize=item['pt'],weight='bold' if item['bold'] else 'normal',gid=gid)
            a=t.get_window_extent().transformed(ax.transData.inverted())
            assert min(a.xmin,W-a.xmax)>3 and (p[0]==228 or a.width<211),item
        elif k=='edge':ax.plot(p[::2],p[1::2],color=line,lw=item['lw'],gid=gid)
        elif k=='box':ax.add_patch(Rectangle(p[:2],*p[2:],fc=item['fill'],ec='none',gid=gid))
        else:ax.add_patch(Polygon(p,fc=item['fill'],ec='none',gid=gid))
    for ext in ['svg','pdf','png']:fig.savefig(out/('Fig1.'+ext),dpi=600,facecolor='white')
    plt.close(fig)
    dst=out/'Fig1.png'
    im=Image.open(dst).convert('RGB');im.save(dst,dpi=(600,600))
    im.thumbnail((932,650),Image.Resampling.LANCZOS);im.save(qa/'framework.png')
if __name__=='__main__':draw()
