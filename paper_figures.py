"""Vector figures for the LaTeX manuscript. Render from aggregate test outputs."""
from pathlib import Path
import os
root = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(root/'.mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

folder = root/'results'
out = folder/'paper'
out.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral'],'mathtext.fontset':'stix',
                     'font.size':10.5, 'pdf.fonttype':42, 'axes.spines.top':False, 'axes.spines.right':False,
                     'axes.grid':True,'axes.grid.axis':'y','grid.linewidth':.45,'grid.color':'#d9d9d9',
                     'axes.axisbelow':True,'legend.frameon':False,'legend.fontsize':9.5})
navy,red,gray='#16466d','#a43a25','#5f6469'


def save(fig,name):
    fig.tight_layout(pad=.5)
    fig.savefig(out/(name+'.pdf'),bbox_inches='tight',pad_inches=.04)
    plt.close(fig)


df=pd.read_csv(folder/'balance.csv')
fig,ax=plt.subplots(figsize=(6.3,2.45))
for i,(key,marker,col) in enumerate([('train','o',navy),('validation','x',red),('test','^',gray)]):
    d=df[df.split==key]
    ax.scatter(np.arange(12)+.15*(i-1),d.smd,marker=marker,s=22,color=col,label=key.title())
ax.axhline(0,color='0.3',lw=.65)
ax.set_xticks(range(12),d.feature)
ax.set(ylabel='Standardized difference',ylim=(-.060,.042))
ax.legend(ncol=3,loc='lower right')
save(fig,'balance')

df=pd.read_csv(folder/'deciles.csv').query("policy=='TARNet' and outcome=='visit'")
fig,axs=plt.subplots(1,2,figsize=(6.35,2.68))
for ax,d,title in [(axs[0],df,'(a) All deciles'), (axs[1],df.iloc[2:],'(b) Deciles 3–10, expanded scale')]:
    ax.errorbar(d.decile-.08,d.effect,yerr=d.upper-d.effect,color=navy,fmt='o',ms=4,lw=1.1,capsize=2,label='AIPW estimate')
    ax.scatter(d.decile+.08,d.prediction,marker='x',color=red,s=20,label='Prediction')
    ax.axhline(0,c='0.3',lw=.6)
    ax.set_xticks(d.decile)
    ax.set_xlabel('Rank decile, highest first')
    ax.set_title(title,fontsize=10.5)
axs[0].set_ylabel('Visit lift (percentage points)')
axs[0].legend(loc='upper right')
save(fig,'deciles')

df=pd.read_csv(folder/'policy.csv')
fig,axs=plt.subplots(1,2,figsize=(6.35,2.85))
for ax,m,title in [(axs[0],100,'(a) All quotas'),(axs[1],20,'(b) Quotas up to 20%')]:
    for name,col,style,marker in [('Random','0.45','--',None),('Response',red,'-','s'),('T-Learner','#6e5482',':','+'),('Causal Forest','#277661','-.','^'),('TARNet',navy,'-','o')]:
        d=df[(df.policy==name)&(df.outcome=='visit')&(df.budget<=m)]
        ax.plot(d.budget,d.gain,ls=style,label=name,c=col,lw=1.3,marker=marker if m==20 else None,ms=3.5,fillstyle='none')
    ax.set(xlabel='Eligibility quota (%)',xlim=(0,m),ylim=(-15,790))
    ax.set_title(title,fontsize=10.5)
axs[0].set_ylabel('Visitors gained per 100,000')
axs[1].legend(loc='lower right',fontsize=8.3,labelspacing=.22,frameon=True,edgecolor='none',framealpha=.88)
save(fig,'gain')

df=pd.read_csv(folder/'contrasts.csv').query("policy=='TARNet' and baseline=='Response' and budget<100")
fig,axs=plt.subplots(1,2,figsize=(6.35,2.65))
for ax,kind,title in [(axs[0],'visit','(a) Visitors'),(axs[1],'conversion','(b) Converters')]:
    d=df[df.outcome==kind]
    x=np.arange(len(d))
    ax.axhline(0,c='0.3',lw=.8)
    ax.errorbar(x-.07,d.gain_diff,yerr=d.upper-d.gain_diff,fmt='o',c=navy,ms=4,lw=1.1,capsize=3,label='Main estimate')
    ax.scatter(x+.07,d.adjusted_diff,marker='x',s=23,c=red,label='Fitted propensity')
    ax.set_xticks(x,d.budget)
    ax.set_xlabel('Eligibility quota (%)')
    ax.set_title(title,fontsize=10.5)
axs[0].set_ylabel('Difference per 100,000')
axs[0].legend(loc='upper right',fontsize=8.3)
save(fig,'contrasts')
