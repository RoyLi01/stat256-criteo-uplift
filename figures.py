"""Create the report figures from the exported results, without training."""
import os
import json
from pathlib import Path
import argparse

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

colors = {'TARNet':'#006b66', 'Random':'#737d89', 'Causal Forest':'#326aa3',
          'Response':'#c24c28', 'T-Learner':'#825b97'}
plt.rcParams.update({'font.size':10, 'axes.spines.right':False, 'axes.spines.top':False,
                     'axes.spines.left':False, 'axes.edgecolor':'#c3cfd3', 'text.color':'#173347',
                     'axes.labelcolor':'#173347', 'xtick.color':'#334859','ytick.color':'#334859',
                     'axes.axisbelow':True, 'axes.grid':True, 'axes.grid.axis':'y',
                     'grid.color':'#dce4e6', 'axes.titlelocation':'left', 'axes.titlepad':13,
                     'axes.titleweight':'bold', 'axes.titlesize':13, 'legend.frameon':False})


def run(folder):
    out = ROOT / folder
    images = out / 'figures'
    images.mkdir(exist_ok=True)
    selected = json.loads((out / 'selected.json').read_text())['model']
    def save(fig, name):
        fig.tight_layout(pad=1.1)
        fig.savefig(images / (name+'.png'), dpi=190, facecolor='white')
        plt.close(fig)

    df = pd.read_csv(out / 'balance.csv')
    fig, ax = plt.subplots(figsize=(8,3.6))
    for i, (name, color, marker) in enumerate([('train','#326aa3','s'),('validation','#c24c28','x'),('test','#006b66','o')]):
        a = df[df.split == name]
        ax.scatter(np.arange(12)+.13*(i-1), a.smd, color=color, label=name.title(), marker=marker, s=33)
    ax.set_xticks(range(12), a.feature)
    ax.axhline(0, color='#758691', lw=.9)
    ax.set(title='Feature balance by split', ylabel='Standardized mean difference', ylim=(-.06,.042))
    ax.legend(ncol=3, loc='lower right', fontsize=9)
    save(fig,'balance')

    df = pd.read_csv(out / 'policy.csv')
    for outcome, label in [('visit','visitors'),('conversion','converters')]:
        fig, ax = plt.subplots(figsize=(8,4.1))
        for name, style in zip(['Random','Response','T-Learner','Causal Forest','TARNet'],
                                ['--','-','-.',':','-']):
            a = df[(df.outcome == outcome) & (df.policy == name)]
            ax.plot(a.budget, a.gain, style, label=name, color=colors[name], lw=2.1)
        ax.set(title='Incremental '+label+' per 100,000 candidates', xlabel='Share eligible for ads (%)',
               ylabel='Gain over no eligibility', xticks=np.arange(0,101,10), xlim=(0,100))
        ax.legend(loc='lower right', ncol=2, fontsize=9, facecolor='white', framealpha=.93, frameon=True, edgecolor='none')
        save(fig, outcome+'_curve')

    df = pd.read_csv(out / 'contrasts.csv')
    for outcome in ['visit','conversion']:
        a = df[(df.policy==selected)&(df.baseline=='Response')&(df.outcome==outcome)&(df.budget<100)]
        fig, ax = plt.subplots(figsize=(8,3.6))
        ax.axhline(0, color='#758691', lw=1)
        x = np.arange(len(a))
        ax.errorbar(x, a.gain_diff, yerr=a.upper-a.gain_diff, fmt='o', color=colors[selected], capsize=5,
                    label='Paired difference with 95% interval')
        ax.scatter(x+.12, a.adjusted_diff, color=colors['Response'], marker='x', s=45, label='Fitted propensity')
        ax.set_xticks(x,[f'{q}%' for q in a.budget])
        ax.set(title=f'{selected} minus response targeting', ylabel=('Visitors' if outcome=='visit' else 'Converters')+' per 100,000', xlabel='Eligibility quota')
        ax.legend(loc='upper right', fontsize=9)
        save(fig, outcome+'_differences')

    df = pd.read_csv(out / 'deciles.csv')
    a = df[(df.policy==selected)&(df.outcome=='visit')]
    fig, ax = plt.subplots(figsize=(8,3.7))
    ax.bar(a.decile, a.effect, color=colors[selected], width=.58, label='Held-out AIPW estimate',
           yerr=a.upper-a.effect, error_kw={'capsize':3,'ecolor':'#18314a','lw':1.3})
    ax.scatter(a.decile+.17, a.prediction, s=26, color=colors['Response'], marker='D', label='Mean model prediction')
    ax.axhline(0, color='#758691', lw=.8)
    ax.set(title='Visit lift by '+selected+' score decile', xlabel='Decile, highest score first',
           ylabel='Percentage points', xticks=range(1,11))
    ax.legend(loc='upper right', fontsize=9)
    save(fig,'deciles')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', default='results')
    run(parser.parse_args().folder)
