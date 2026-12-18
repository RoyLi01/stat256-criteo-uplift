"""Fit on training users only. Save scores in validation-then-test order."""
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parent / '.mpl'))
os.environ.setdefault('OMP_NUM_THREADS', '4')
import argparse
import time

import numpy as np
import torch
from torch import nn
import lightgbm as lgb
from econml.grf import CausalForest
from prepare import N, SEED, ROOT, split, describe


def t_learner(train, x, col, out):
    # Fit each arm separately. The treated model also supplies the response ranking.
    for z in [0, 1]:
        a = train[train[:, 12] == z]
        model = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.07, num_leaves=31,
                                    min_child_samples=200, reg_lambda=2, n_jobs=5,
                                    random_state=SEED, verbosity=-1, force_col_wise=True,
                                    deterministic=True)
        model.fit(a[:, :12], a[:, col].astype(int))
        p = model.booster_.predict(x, num_threads=5)
        label = 'visit' if col == 14 else 'conversion'
        np.save(out / f'{label}{z}.npy', p.astype('float32'))
        model.booster_.save_model(str(out / f'{label}{z}.txt'))
        print(label, z, len(a), 'users', flush=True)


def forest(train, x, out):
    # Fit honest trees in blocks to limit memory use when EconML samples without replacement.
    blocks = min(8, max(1, len(train)//500000))
    trees = 192 // blocks
    pred = np.zeros(len(x))
    for i, a in enumerate(np.array_split(train, blocks)):
        model = CausalForest(n_estimators=trees, max_depth=11, max_features=0.8,
                             min_samples_leaf=100, criterion='het', honest=True,
                             min_var_fraction_leaf=0.1, inference=False, n_jobs=5,
                             max_samples=min(80000, len(a)//2), random_state=SEED+i)
        model.fit(a[:, :12], a[:, 12], a[:, 14])
        for start in range(0, len(x), 200000):
            batch = x[start:start+200000]
            # Solve the 2x2 system for binary treatment and an intercept, then check against model.predict.
            b, j = model.predict_alpha_and_jac(batch)
            det = j[:, 0, 0]*j[:, 1, 1] - j[:, 0, 1]*j[:, 1, 0]
            if np.min(det) < 1e-10:
                raise ValueError('Insufficient overlap in forest leaves')
            tau = (b[:, 0]*j[:, 1, 1] - b[:, 1]*j[:, 0, 1]) / det
            if start == 0:
                np.testing.assert_allclose(tau[:100], model.predict(batch[:100]).ravel(), atol=1e-7)
            pred[start:start+len(batch)] += tau / blocks
        print('Forest block', i+1, '/', blocks, flush=True)
    np.save(out / 'forest.npy', pred.astype('float32'))


class TARNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(12, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU())
        self.heads = nn.ModuleList([nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))
                                    for _ in range(2)])

    def forward(self, x):
        h = self.shared(x)
        return torch.cat([head(h) for head in self.heads], dim=1)


def tarnet(train, x, out):
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    model = TARNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    loss_fn = nn.BCEWithLogitsLoss()
    mean = train[:, :12].mean(axis=0, dtype=float).astype('float32')
    std = train[:, :12].std(axis=0, dtype=float).astype('float32').clip(1e-6)
    features = torch.from_numpy(((train[:, :12]-mean)/std).clip(-8, 8))
    t = torch.tensor(train[:, 12:13], dtype=torch.long)
    y = torch.tensor(train[:, 14:15])
    for epoch in range(6):
        total = 0
        for idx in torch.randperm(len(y)).split(8192):
            # Only the head for the assigned treatment contributes to each user’s loss.
            logits = model(features[idx]).gather(1, t[idx])
            loss = loss_fn(logits, y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()*len(idx)
        print('TARNet epoch', epoch+1, 'BCE', round(total/len(y), 6), flush=True)
    model.eval()
    pred = []
    with torch.no_grad():
        for start in range(0, len(x), 65536):
            batch = ((x[start:start+65536]-mean)/std).clip(-8, 8)
            p = model(torch.from_numpy(batch)).sigmoid()
            pred.append((p[:, 1]-p[:, 0]).numpy())
    np.save(out / 'tarnet.npy', np.concatenate(pred))
    torch.save(dict(weights=model.state_dict(), mean=torch.tensor(mean), std=torch.tensor(std)),
               out / 'tarnet.pt')


def run(n=N, stage='all'):
    start = time.time()
    parts = split(n)
    train, valid, test = parts
    out = ROOT / ('results' if n == N else f'run_{n}')
    scores = out / 'scores'
    scores.mkdir(parents=True, exist_ok=True)
    x = np.ascontiguousarray(np.concatenate([valid[:, :12], test[:, :12]]))
    if stage in ['all', 'trees']:
        describe(parts, out)
        for j in [14, 13]:
            t_learner(train, x, j, scores)
    if stage in ['all', 'forest']:
        forest(train, x, scores)
    if stage in ['all', 'tarnet']:
        tarnet(train, x, scores)
    print(stage, 'seconds', round(time.time()-start, 2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--n', type=int, default=N)
    parser.add_argument('--stage', choices=['all','trees','forest','tarnet'], default='all')
    args = parser.parse_args()
    run(args.n, args.stage)
