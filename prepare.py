"""Download the public release, validate every row and shuffle before splitting."""
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as csv

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
URL = 'https://github.com/maks-sh/scikit-uplift-data/releases/download/criteo-v1/criteo.csv.gz'
MD5 = 'd2236769ef69e9be52556110102911ec'
N = 13_979_592
SEED = 256
FEATURES = [f'f{i}' for i in range(12)]
COLUMNS = FEATURES + ['treatment', 'conversion', 'visit', 'exposure']


def prepare():
    DATA.mkdir(exist_ok=True)
    archive = DATA / 'criteo.csv.gz'
    if not archive.exists():
        tmp = DATA / 'download.part'
        subprocess.run(['curl', '-fLsS', '--retry', '3', URL, '-o', str(tmp)], check=True)
        tmp.replace(archive)
    with archive.open('rb') as f:
        if hashlib.file_digest(f, 'md5').hexdigest() != MD5:
            raise ValueError('Wrong archive or incomplete download. Check data/criteo.csv.gz.')
    print('Release checksum OK', flush=True)
    reader = csv.open_csv(archive, read_options=csv.ReadOptions(block_size=8 << 20),
                          convert_options=csv.ConvertOptions(column_types={c: pa.float32() for c in COLUMNS}))
    assert reader.schema.names == COLUMNS
    # The source groups rows by treatment. Shuffle all row positions before writing each batch.
    order = np.random.default_rng(SEED).permutation(N).astype('int32')
    path = DATA / 'sample.npy'
    tmp = DATA / 'sample.tmp.npy'
    sample = np.lib.format.open_memmap(tmp, mode='w+', dtype='float32', shape=(N, 16))
    start = 0
    for batch in reader:
        x = np.column_stack([col.to_numpy() for col in batch.columns])
        if not np.isfinite(x).all() or not np.isin(x[:, 12:], [0, 1]).all():
            raise ValueError(f'Invalid data near row {start}')
        end = start + len(x)
        sample[order[start:end]] = x
        start = end
        if start // 2000000 > (start - len(x)) // 2000000:
            print(f'{start:,} rows checked', flush=True)
    assert start == N
    sample.flush()
    tmp.replace(path)
    print('Done', sample.shape, sample[:, 12:].mean(axis=0, dtype=float))


def split(n=N):
    if n < 50000 or n > N:
        raise ValueError(f'Use between 50000 and {N} rows')
    a = np.load(DATA / 'sample.npy', mmap_mode='r')
    if a.shape != (N, 16):
        raise ValueError('Run prepare.py again')
    return a[:3*n//5], a[3*n//5:4*n//5], a[4*n//5:n]


def describe(parts, out):
    stats, balance, effects = [], [], []
    for name, a in zip(['train', 'validation', 'test'], parts):
        t = a[:, 12] == 1
        for z in [0, 1]:
            group = a[t == z, 13:]
            stats.append(dict(split=name, treatment=z, users=len(group),
                              conversions=int(group[:, 0].sum()), visits=int(group[:, 1].sum()),
                              exposures=int(group[:, 2].sum())))
        for j, feature in enumerate(FEATURES):
            x = a[:, j].astype(float)
            v0, v1 = x[~t], x[t]
            sd = np.sqrt((v0.var() + v1.var()) / 2)
            balance.append(dict(split=name, feature=feature, control=v0.mean(), treated=v1.mean(),
                                smd=(v1.mean()-v0.mean()) / sd if sd else 0))
        for j in [14, 13]:
            y = a[:, j].astype(float)
            y0, y1 = y[~t], y[t]
            effect = y1.mean() - y0.mean()
            se = np.sqrt(y1.var(ddof=1)/len(y1) + y0.var(ddof=1)/len(y0))
            effects.append(dict(split=name, outcome=COLUMNS[j], control=y0.mean(), treated=y1.mean(),
                                ate=effect, se=se, lower=effect-1.96*se, upper=effect+1.96*se))
    for rows, name in [(stats,'groups'), (balance,'balance'), (effects,'ate')]:
        pd.DataFrame(rows).to_csv(out / f'{name}.csv', index=False)
    meta = dict(source=URL, md5=MD5, seed=SEED, columns=COLUMNS, sizes=[len(a) for a in parts],
                propensity=float(parts[0][:, 12].mean(dtype=float)))
    (out / 'design.json').write_text(json.dumps(meta, indent=2))


if __name__ == '__main__':
    prepare()
