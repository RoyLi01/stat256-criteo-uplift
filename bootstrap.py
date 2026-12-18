"""Paired user bootstrap. Re-rank the sampled users to fill the same quotas."""
import argparse
import json
import numpy as np
import pandas as pd
from prepare import split, ROOT, N, SEED
from evaluate import load_scores, rank, aipw, SCALE


def resampled_gain(count, order, signal, k):
    # Use only the top ranks and trim duplicate draws at the cutoff to meet each quota exactly.
    freq = count[order]
    cumulative = np.cumsum(freq)
    if cumulative[-1] < k[-1]:
        raise ValueError('Insufficient rows in rank prefix')
    j = np.searchsorted(cumulative, k)
    total = np.cumsum(freq*signal)
    return (total[j] - (cumulative[j]-k)*signal[j])*SCALE/len(count)


def run(n=N, reps=499):
    out = ROOT / ('results' if n == N else f'run_{n}')
    name = json.loads((out/'selected.json').read_text())['model']
    _, valid, test = split(n)
    scores, models, _ = load_scores(out/'scores', slice(len(valid), None))
    phi = aipw(test[:, 12], test[:, 14], *models['visit'], .85)
    rng = np.random.default_rng(SEED+1)
    n = len(test)
    k = np.rint(np.array([.10,.20])*n).astype(int)
    orders = [np.argsort(rank(scores[key]))[:int(n*.25)] for key in [name, 'Response']]
    signals = [phi[idx] for idx in orders]
    draws = []
    for i in range(reps):
        count = np.bincount(rng.integers(n, size=n), minlength=n)
        vals = [resampled_gain(count, idx, y, k) for idx, y in zip(orders, signals)]
        draws.append(vals[0]-vals[1])
    a, b = np.quantile(draws, [.025,.975], axis=0)
    df = pd.DataFrame(dict(policy=name, baseline='Response', budget=[10,20], reps=reps, lower=a, upper=b))
    df.to_csv(out/'bootstrap.csv', index=False)
    print(df)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--n', type=int, default=N)
    parser.add_argument('--reps', type=int, default=499)
    args = parser.parse_args()
    run(args.n, args.reps)
