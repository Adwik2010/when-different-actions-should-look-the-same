"""Draw the explanatory diagrams and paired comparison from the saved counts."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
root=Path(__file__).resolve().parent
plt.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':8})
ink='#172D43'
green='#006858'
orange='#ab430d'
gray='#4d5d6b'
def canvas(h):
    f=plt.figure(figsize=(5.5,h))
    a=f.add_axes([0,0,1,1])
    a.axis('off')
    a.set(xlim=(0,396),ylim=(0,h*72))
    return f,a
def save(f,name):
    f.savefig(root/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    plt.close(f)
def label(a,x,y,s,c=ink,size=8,bold=False,align='left'):
    a.text(x,y,s,color=c,fontsize=size,va='center',ha=align,weight='bold' if bold else 'normal')
def rect(a,x,y,w,h,col):
    a.add_patch(FancyBboxPatch((x,y),w,h,facecolor=col,linewidth=0,boxstyle='round,pad=0,rounding_size=2'))
f,a=canvas(1.63)
for x,s in zip((4,118,209,312),('Scoring rule','Winner','Path','Hits target?')):
    label(a,x,109,s,gray,8,True)
for n,(left,choice,path,hit) in enumerate((
        ('Full menu','Up (1)','Stay','No'),
        ('Pool holds at 4','Right (3)','Move right','Yes'),
        ('Delete up','Right (3)','Move right','Yes'))):
    y=89-n*19
    rect(a,0,y-8.5,395,17,'#eff3f6' if not n else '#e5f3ef')
    for x,s in zip((4,118,209,312),(left,choice,path,hit)):
        label(a,x,y,s,ink if not n else green,8.2,x==118)
for x,s,k in [(0,'Command only','Up → down, both stay'),(132,'Path only¹','Stay → right, both miss'),(264,'Success changes','Stay → right, hit')]:
    label(a,x+4,28,s,ink,8,True)
    label(a,x+4,14,k,gray,7.7)
save(f,'choice')
f,a=canvas(1.08)
for x,h,d,u,v,c in [(0,'Per-state repair','Knows every group','Change forecast vectors','Can labels and ties coexist?',green),
                    (134,'Learned scorer','Training groups only','Fit one map across starts','Does the map transfer?',ink),
                    (268,'Fixed filter','Knows local physics','Delete after scoring','Does success change?',orange)]:
    rect(a,x,1,128,75,'#f0f4f6')
    rect(a,x,72,128,4,c)
    label(a,x+6,60,h,c,8.8,True)
    for y,t in zip((43,28,13),(d,u,v)):label(a,x+6,y,t,ink,7.7)
save(f,'scope')
src=root.parents[1]/'evidence'/'matched'/'pairs.csv'
if src.exists():
    with src.open(encoding='utf-8-sig') as file:
        rows=[r for r in csv.DictReader(file) if (r['architecture'],r['sample'],r['rule'])==('FiLM','matched','step')]
    assert len(rows)==8
    f,ax=plt.subplots(1,2,figsize=(5.5,1.96))
    f.subplots_adjust(left=.077,bottom=.16,right=.977,top=.84,wspace=.30)
    for j,(field,heading,lim,ticks) in enumerate([('full','Full-menu success (%)',72,[0,20,40,60]),('change','Success changes (%)',22,[0,5,10,15,20])]):
        a=ax[j]
        a.set_xlim(-lim*.03,lim)
        a.set_ylim(8.6,.4)
        a.set_yticks(range(1,9),labels=list('ABCDEFGH') if not j else ['']*8)
        a.set_xticks(ticks)
        a.tick_params(length=0,labelsize=8,colors=gray,pad=4)
        a.spines[:].set_visible(False)
        a.grid(axis='x',color='#dce4e7',lw=.6)
        a.set_title(heading,loc='left',color=ink,weight='bold',fontsize=8.5)
        for i,r in enumerate(rows,1):
            b,h=[100*int(r[k+'_'+field])/int(r['goals']) for k in ['base','recover']]
            a.plot([b,h],[i,i],lw=1.3,color='#9cabb7',zorder=2)
            a.scatter(b,i,s=24,c='white',ec=ink,zorder=3)
            a.scatter(h,i,s=22,c=orange,marker='D',lw=.4,zorder=4)
    save(f,'pairs')
