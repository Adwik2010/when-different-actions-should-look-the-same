from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
root=Path(__file__).resolve().parent
path=root.parents[1]/'evidence'/'navigation'
rows=list(csv.DictReader((path/'results.csv').open()))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42})
ink='#192f46';teal='#006b5f';red='#983f1c'
fig=plt.figure(figsize=(5.55,1.94))
for n,(panel,name,doors) in enumerate([('old','Original starts',[62,78,146,162]),('new','Additional starts',[54,70,90,134,154,170])]):
    a=fig.add_axes([.07+.502*n,.02,.417,.96]);a.set_xlim(-.80,4.05);a.set_ylim(6.6,-1.9);a.axis('off')
    a.text(-.7,-1.4,name,fontweight='bold',color=ink)
    for j,title in enumerate(['Wall L','Wall R','Near L','Near R']):
        a.text(j+.5,-.34,title,ha='center',size=7,color=ink)
    for i,door in enumerate(doors):
        a.text(-.1,i+.52,str(door),ha='right',va='center',size=7,color=ink)
        for j in range(4):
            g=[r for r in rows if r['panel']==panel and int(r['root'])==i*4+j]
            assert len(g)==12 and int(g[0]['door'])==door
            x=sum(int(r['net']) for r in g)
            col=teal if x>0 else red if x<0 else ink
            alpha=.058 if x==0 else .11+.86*np.sqrt(abs(x)/175.)
            a.add_patch(Rectangle((j,i),.96,.94,fc=col,alpha=alpha,lw=0))
            a.text(j+.48,i+.49,f'{x:+d}' if x else '0',ha='center',va='center',weight='bold',color='white' if alpha>.61 else ink)
    if not n:
        a.text(-.68,5.27,'Positive values favor the penalty.',color=teal,size=7)
        a.text(-.68,6.07,'Negative values favor calibration.',color=red,size=7)
fig.savefig(root/'starts.pdf',bbox_inches='tight',pad_inches=.01,metadata={'CreationDate':None,'ModDate':None})
