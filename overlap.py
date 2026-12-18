"""Assignment diagnostics and a sensitivity specification fitted without test labels."""
import argparse
import json
import numpy as np
from sklearn.metrics import roc_auc_score, log_loss
from prepare import split, ROOT, N
from train import lgb, SEED


def run(n=N):
    a, valid, test = split(n)
    out = ROOT / ('results' if n == N else f'run_{n}')
    model = lgb.LGBMClassifier(n_estimators=80, learning_rate=.06, num_leaves=15,
                               min_child_samples=1000, reg_lambda=10, n_jobs=4,
                               random_state=SEED, verbosity=-1, force_col_wise=True, deterministic=True)
    model.fit(a[:, :12], a[:, 12].astype(int))
    pv, pt = [model.booster_.predict(x[:, :12], num_threads=4) for x in [valid, test]]
    np.save(out / 'scores' / 'propensity.npy', np.concatenate([pv, pt]).astype('float32'))
    t = test[:, 12].astype(int)
    stats = dict(assignment_auc=roc_auc_score(t, pt), logloss=log_loss(t, pt),
                 constant_loss=log_loss(t, np.repeat(.85, len(t))),
                 quantiles=np.quantile(pt, [0, .01, .5, .99, 1]).tolist(),
                 fraction_clipped=float(np.mean((pt < .025) | (pt > .975))))
    print(stats)
    (out / 'overlap.json').write_text(json.dumps(stats, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--n', type=int, default=N)
    run(parser.parse_args().n)
