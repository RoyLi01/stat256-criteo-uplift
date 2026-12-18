"""Post-hoc decomposition of the nested quota comparisons on the test split."""
import json
import numpy as np
import pandas as pd
from prepare import ROOT, split
from evaluate import rank, interval, load_scores, aipw, SCALE


def run():
    out = ROOT / 'results'
    model = json.loads((out / 'selected.json').read_text())['model']
    _, valid, test = split()
    scores, models, p = load_scores(out/'scores', slice(len(valid), None))
    a, b = rank(scores[model]), rank(scores['Response'])
    n = len(test)
    y, t = test[:, 14].astype(float), test[:, 12].astype(float)
    phi = aipw(t, y, *models['visit'], .85)
    alt = aipw(t, y, *models['visit'], p)
    rows, weights = [], []
    for q in [10,20]:
        k = round(n*q/100)
        selected, response = a<k, b<k
        weights.append(selected.astype(float)-response)
        for name, mask in [('Both',selected&response),('Uplift only',selected&~response),
                           ('Response only',response&~selected),('Neither',~selected&~response)]:
            tau,lo,hi = interval(phi[mask],100)
            rows.append(dict(quota=q, group=name, users=mask.sum(), treated=t[mask].mean(),
                        control_rate=y[mask & (t==0)].mean(), eligible_rate=y[mask & (t==1)].mean(),
                        effect_pp=tau, lower=lo, upper=hi, contribution=phi[mask].sum()*SCALE/n))
    df = pd.DataFrame(rows)
    df.to_csv(out/'disagreement.csv',index=False)
    print(df.round(5).to_string(index=False))
    weight=weights[0]-weights[1]
    diff,lo,hi=interval(weight*phi)
    print(diff,lo,hi)
    pd.DataFrame([dict(contrast='10 minus 20',difference=diff,lower=lo,upper=hi,
                       fitted=(weight*alt).mean()*SCALE)]).to_csv(out/'quota_difference.csv',index=False)
    sub=test[:,15]==1
    pd.DataFrame([dict(exposed=int(sub.sum()), exposed_visit=y[sub].mean(),
                       unexposed_visit=y[~sub].mean())]).to_csv(out/'exposure.csv',index=False)


if __name__=='__main__':
    run()
