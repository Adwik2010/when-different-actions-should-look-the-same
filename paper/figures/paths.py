"""First rescue and loss under step preference in fit and goal order."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Circle
import numpy as np
here=Path(__file__).resolve().parent
d=np.load(here.parents[1]/'evidence'/'dash'/'cnn.npz')
plt.rcParams.update({'font.size':8,'font.family':'DejaVu Sans','pdf.fonttype':42})
hit=d['position'][:,1,:2,:,-1]==d['goal']
f,axs=plt.subplots(1,4,figsize=(5.5,1.85))
f.subplots_adjust(wspace=.08,top=.779,bottom=.10,left=.014,right=.986)
for pair,mask in enumerate([~hit[:,0]&hit[:,1], hit[:,0]&~hit[:,1]]):
    i,j=np.argwhere(mask)[0]
    board=d['x'][d['layout'][j]]
    start=board[1].argmax()
    goal=d['goal'][j]
    f.text(.25+pair*.5,.94,('Rescue','Loss')[pair],fontsize=9,weight='bold',color='#162d43',ha='center')
    for rule in range(2):
        a=axs[2*pair+rule]
        cells=[start,*d['position'][i,1,rule,j]]
        a.set(xlim=(0,10),ylim=(10,0),aspect='equal')
        a.axis('off')
        a.set_title(('Full menu','Prefer step')[rule],color='#213d55',pad=2,fontsize=7.8)
        for idx,w in enumerate(board[0]):
            a.add_patch(Rectangle((idx%10,idx//10),1,1,facecolor='#41576a' if w else '#eef2f5',ec='white',lw=.3))
        def at(k):return (k%10+.5,k//10+.5)
        for k,c in [(goal,'#eda628'),(start,'#357bb4')]:
            a.add_patch(Rectangle((k%10,k//10),1,1,facecolor=c,ec='white',lw=.35))
        color='#007060' if hit[i,rule,j] else '#ae3611'
        for n,(u,v) in enumerate(zip(cells,cells[1:])):
            if u==v:
                a.add_patch(Circle(at(u),.44+.19*n,fill=False,lw=1.35,ec=color))
            else:
                a.annotate('',xy=at(v),xytext=at(u),arrowprops=dict(arrowstyle='-|>',lw=1.5,color=color,shrinkA=0,shrinkB=0,mutation_scale=6))
        a.text(5,11.03,' → '.join(map(str,cells)),color=color,ha='center',va='center',size=7.4)
f.savefig(here/'removals.pdf',metadata={'CreationDate':None,'ModDate':None},bbox_inches='tight',pad_inches=.02)
