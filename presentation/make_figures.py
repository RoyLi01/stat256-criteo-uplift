"""Build vector figures from the full-sample project tables."""
import os
from pathlib import Path
root = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(root.parent / ".mpl"))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

navy, teal, muted, rust = '#173247','#087F83','#566572','#A24D28'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.8, 'text.color':navy,
    'axes.labelcolor':navy,'xtick.color':navy,'ytick.color':navy,'pdf.fonttype':42,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.spines.bottom':False,'axes.grid':True,'axes.grid.axis':'y','axes.axisbelow':True,
    'grid.linewidth':.6,'grid.color':'#dce4e7','legend.frameon':False,
    'xtick.major.size':0,'ytick.major.size':0})
data=root.parent/'results'
def save(name):
    plt.tight_layout(pad=.3)
    plt.savefig(root/'figures'/(name+'.pdf'),bbox_inches='tight',pad_inches=.04)
    plt.close()

a = pd.read_csv(data/'deciles.csv').query("policy=='TARNet' and outcome=='visit'")
fig,ax=plt.subplots(figsize=(8.1,2.98))
ax.axhline(0,color=muted,lw=.7)
ax.errorbar(a.decile,a.effect,yerr=a.upper-a.effect,fmt='o',color=teal,capsize=4,lw=1.9,ms=6)
ax.set(xticks=range(1,11),xlabel='TARNet score decile, highest first',ylabel='Visit lift (percentage points)',ylim=(-.45,6.6),xlim=(.6,10.5))
for i in (0,1):
    r=a.iloc[i]
    ax.text(r.decile+.26,r.effect,f'{r.effect:.2f} pp',va='center',weight='bold',color=teal)
save('deciles')

a=pd.read_csv(data/'policy.csv').query("outcome=='visit'")
fig,ax=plt.subplots(figsize=(8.1,3.06))
for name,color,ls,mark in [('TARNet',teal,'-','o'),('Response',rust,'--','s'),('Random',muted,':',None)]:
    d=a[a.policy==name]
    ax.plot(d.budget,d.gain,c=color,ls=ls,label=name,lw=2,marker=mark,ms=3.3,markevery=[4,6])
ax.legend(loc='lower right',bbox_to_anchor=(1.01,-.02),fontsize=10.7)
ax.set(xticks=range(0,101,10),xlim=(-1,101),ylim=(-25,790),xlabel='Share eligible for ads (%)',ylabel='Extra visitors per 100,000')
save('coverage')

a=pd.read_csv(data/'contrasts.csv').query("outcome=='visit' and policy=='TARNet' and baseline=='Response' and budget < 100")
fig,ax=plt.subplots(figsize=(8.15,3.03))
x=np.arange(len(a))
ax.axhline(0,color=navy,lw=.9)
for i,(_,r) in enumerate(a.iterrows()):
    col=teal if i<2 else navy
    ax.errorbar(i,r.gain_diff,yerr=r.upper-r.gain_diff,fmt='o',color=col,capsize=5,lw=1.8,ms=6)
    ax.text(i,r.upper+10,f'{r.gain_diff:+.1f}'.replace('-','−'),color=col,ha='center',fontsize=10.6,weight='bold')
ax.set_xticks(x,[f'{v}%' for v in a.budget])
ax.set(xlim=(-.55,5.55),ylim=(-48,205),yticks=[-25,0,50,100,150,200],xlabel='Eligibility quota',ylabel='Difference per 100,000')
save('differences')
