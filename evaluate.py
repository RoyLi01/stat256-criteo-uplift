"""Held-out policy evaluation. All gains are per 100,000 candidates."""
import argparse
import json
import numpy as np
import pandas as pd
from prepare import N, ROOT, split

MODELS = ['Response', 'T-Learner', 'Causal Forest', 'TARNet']
BUDGETS = [0, 1, 2, 5] + list(range(10, 101, 5))
SCALE = 100000


def aipw(t, y, m0, m1, e):
    return m1 - m0 + t*(y-m1)/e - (1-t)*(y-m0)/(1-e)


def interval(v, scale=SCALE):
    avg = v.mean()*scale
    se = v.std(ddof=1)*scale/np.sqrt(len(v))
    return avg, avg-1.96*se, avg+1.96*se


def rank(score):
    # Break ties in the shuffled row order from prepare.py without using treatment or outcome labels.
    order = np.argsort(-score, kind='stable')
    r = np.empty(len(order), dtype='int32')
    r[order] = np.arange(len(order))
    return r


def load_scores(folder, sl):
    def read(name):
        x = np.load(folder / (name+'.npy'), mmap_mode='r')[sl].astype(float)
        if not np.isfinite(x).all():
            raise ValueError(name)
        return x
    v0, v1 = read('visit0'), read('visit1')
    scores = dict(zip(MODELS, [v1, v1-v0, read('forest'), read('tarnet')]))
    models = {'visit': (v0, v1), 'conversion': (read('conversion0'), read('conversion1'))}
    return scores, models, read('propensity').clip(.025, .975)


def choose(valid, folder, out):
    scores, models, _ = load_scores(folder, slice(0, len(valid)))
    phi = aipw(valid[:, 12], valid[:, 14], *models['visit'], .85)
    rows = []
    for name in MODELS[1:]:
        idx = rank(scores[name]) < round(len(valid)*.20)
        rows.append(dict(policy=name, visits=(idx*phi).mean()*SCALE))
    df = pd.DataFrame(rows)
    df.to_csv(out / 'validation.csv', index=False)
    return df.loc[df.visits.idxmax(), 'policy']


def make_curve(r, phi, t, y, name, outcome):
    # Use cumulative sums for all quotas and the expected gain for random selection at each quota.
    n = len(t)
    k = np.rint(n*np.array(BUDGETS)/100).astype(int)
    q = k/n
    if name == 'Random':
        vals = q*phi.mean()*SCALE
        se = q*phi.std(ddof=1)/np.sqrt(n)*SCALE
        raw = q*(y[t == 1].mean()-y[t == 0].mean())*SCALE
    else:
        order = np.argsort(r)
        def total(x):
            return np.r_[0., np.cumsum(x[order], dtype=float)[k[1:]-1]]
        vals = total(phi)/n*SCALE
        se = np.sqrt(np.maximum(0, total(phi**2)/n*SCALE**2-vals**2)/(n-1))
        nt = total(t)
        raw = q*(total(t*y)/np.maximum(nt,1) - total((1-t)*y)/np.maximum(k-nt,1))*SCALE
    return pd.DataFrame(dict(outcome=outcome, policy=name, budget=BUDGETS, selected=k,
                             gain=vals, lower=vals-1.96*se, upper=vals+1.96*se, raw=raw))


def run(n=N):
    out = ROOT / ('results' if n == N else f'run_{n}')
    folder = out / 'scores'
    _, valid, test = split(n)
    winner = choose(valid, folder, out)
    (out / 'selected.json').write_text(json.dumps(dict(model=winner, budget=20, outcome='visit')))
    print('Validation selection:', winner)
    scores, models, e = load_scores(folder, slice(len(valid), None))
    ranks = {name: rank(s) for name, s in scores.items()}
    t = test[:, 12].astype(float)
    n = len(t)
    curves, pairs, checks, deciles, cap, heterogeneity = [], [], [], [], [], []
    for outcome, col in [('visit',14), ('conversion',13)]:
        y = test[:, col].astype(float)
        phi = aipw(t, y, *models[outcome], .85)
        alternative = aipw(t, y, *models[outcome], e)
        ipw = aipw(t, y, 0, 0, .85)
        curves.append(make_curve(None, phi, t, y, 'Random', outcome))
        for name in MODELS:
            r = ranks[name]
            curves.append(make_curve(r, phi, t, y, name, outcome))
            group = r*10//n
            for i in range(10):
                mask = group == i
                avg, lo, hi = interval(phi[mask], 100)
                deciles.append(dict(outcome=outcome, policy=name, decile=i+1, users=int(mask.sum()),
                                    prediction=scores[name][mask].mean()*100, effect=avg, lower=lo, upper=hi))
            # The top and bottom deciles are disjoint, so their variances add.
            a, b = phi[group == 0], phi[group == 9]
            diff = (a.mean()-b.mean())*100
            se = np.sqrt(a.var(ddof=1)/len(a)+b.var(ddof=1)/len(b))*100
            heterogeneity.append(dict(outcome=outcome, policy=name, top_minus_bottom=diff,
                                      lower=diff-1.96*se, upper=diff+1.96*se))
            for budget in [5,10,20,30,50,80,100]:
                k = round(n*budget/100)
                mask = r < k
                base = ranks['Response'] < k
                weights = [('Random', mask-k/n), ('Response', mask.astype(float)-base)]
                if name == winner:
                    for other in MODELS[1:]:
                        if other != name:
                            weights.append((other, mask.astype(float)-(ranks[other] < k)))
                for comparator, weight in weights:
                    avg, lo, hi = interval(weight*phi)
                    pairs.append(dict(outcome=outcome, policy=name, budget=budget, baseline=comparator,
                                      gain_diff=avg, lower=lo, upper=hi,
                                      adjusted_diff=(weight*alternative).mean()*SCALE))
                checks.append(dict(outcome=outcome, policy=name, budget=budget,
                                   aipw=phi[mask].sum()*SCALE/n, ipw=ipw[mask].sum()*SCALE/n,
                                   adjusted=alternative[mask].sum()*SCALE/n,
                                   overlap_response=(mask & base).sum()/k,
                                   treated=int(t[mask].sum()), control=k-int(t[mask].sum())))
                if name != 'Response':
                    positive = mask & (scores[name] > 0)
                    cap.append(dict(outcome=outcome, policy=name, budget=budget,
                                    actual_percent=100*positive.mean(), gain=phi[positive].sum()*SCALE/n))
        print('Evaluated', outcome)
    curve = pd.concat(curves, ignore_index=True)
    auuc = []
    for (outcome, name), df in curve.groupby(['outcome','policy']):
        x = df.budget.to_numpy()/100
        area = np.trapz(df.gain, x)
        auuc.append(dict(outcome=outcome, policy=name, auuc=area, above_random=area-df.gain.iloc[-1]/2))
    for name, rows in [('policy',curve), ('contrasts',pairs), ('sensitivity',checks),
                       ('deciles',deciles), ('positive_only',cap), ('heterogeneity',heterogeneity),
                       ('area',auuc)]:
        pd.DataFrame(rows).to_csv(out / f'{name}.csv', index=False)
    print(curve.query('budget == 20').round(2).to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--n', type=int, default=N)
    run(parser.parse_args().n)
