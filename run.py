"""Run each stage in its own process to release model memory between stages."""
import argparse
import subprocess
import sys
from prepare import ROOT, DATA, N

parser = argparse.ArgumentParser()
parser.add_argument('--n', type=int, default=N, help='Rows after shuffling the complete archive')
parser.add_argument('--evaluate-only', action='store_true', help='Reuse training scores')
parser.add_argument('--reps', type=int, default=499, help='Paired bootstrap draws')
parser.add_argument('--prepare', action='store_true', help='Verify and unpack the archive again')
args = parser.parse_args()


def run(script, *options):
    print('Running', script, *options, flush=True)
    subprocess.run([sys.executable, '-u', script, *options], cwd=ROOT, check=True)


if args.prepare or not (DATA / 'sample.npy').exists():
    run('prepare.py')
n = str(args.n)
if not args.evaluate_only:
    run('train.py', '--n', n)
    run('overlap.py', '--n', n)
run('evaluate.py', '--n', n)
run('bootstrap.py', '--n', n, '--reps', str(args.reps))
run('figures.py', '--folder', 'results' if args.n == N else 'run_'+n)
if args.n == N:
    run('disagreement.py')
    run('paper_figures.py')
    run('test_project.py')
