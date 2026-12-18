import json
import unittest

import numpy as np
import pandas as pd

from bootstrap import resampled_gain
from evaluate import aipw, interval, rank, SCALE, load_scores
from prepare import ROOT, N, split


class Estimation(unittest.TestCase):
    def test_aipw_known_effect(self):
        t = np.array([0,0,1,1])
        y = np.array([0,1,1,1])
        for a,b in [(0,0),(.4,.7),(.5,1)]:
            self.assertAlmostEqual(aipw(t,y,a,b,.5).mean(), .5)

    def test_exact_quota_and_ties(self):
        r = rank(np.array([.4,.4,.4,.6,.3]))
        np.testing.assert_array_equal(r, [1,2,3,0,4])
        for k in range(6):
            self.assertEqual((r < k).sum(), k)

    def test_bootstrap_quota(self):
        count = np.array([2,0,3,1])
        order = np.array([1,2,0,3])
        v = np.array([1,2,-3,4])
        k = np.array([2,4])
        actual = resampled_gain(count, order, v[order], k)
        expanded = np.repeat(v[order],count[order])
        np.testing.assert_allclose(actual,[expanded[:i].sum()*SCALE/4 for i in k])

    def test_paired_identical(self):
        self.assertEqual(interval(np.zeros(100)), (0,0,0))


class FullRelease(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = ROOT/'results'
        cls.df = pd.read_csv(cls.out/'policy.csv')
        cls.name = json.loads((cls.out/'selected.json').read_text())['model']

    def test_groups(self):
        groups = pd.read_csv(self.out/'groups.csv')
        self.assertEqual(groups.users.sum(),N)
        self.assertEqual(groups.query('treatment==0').exposures.sum(),0)
        self.assertTrue((groups.users>0).all())
        self.assertTrue((groups.visits>=groups.conversions).all())

    def test_validation_choice(self):
        val = pd.read_csv(self.out/'validation.csv')
        self.assertEqual(val.loc[val.visits.idxmax(),'policy'], self.name)

    def test_budget_endpoints_and_counts(self):
        size = len(split()[-1])
        self.assertTrue((self.df.selected==np.rint(self.df.budget/100*size)).all())
        self.assertTrue((self.df.query('budget==0').gain==0).all())
        for _,a in self.df.query('budget==100').groupby('outcome'):
            np.testing.assert_allclose(a.gain,a.gain.iloc[0],atol=1e-5)

    def test_paired_differences(self):
        df = self.df.set_index(['outcome','policy','budget'])
        for row in pd.read_csv(self.out/'contrasts.csv').itertuples():
            a = df.loc[(row.outcome,row.policy,row.budget),'gain']
            b = df.loc[(row.outcome,row.baseline,row.budget),'gain']
            self.assertAlmostEqual(a-b,row.gain_diff,places=5)
            self.assertTrue(row.lower <= row.gain_diff <= row.upper)

    def test_disagreement_identity(self):
        df = pd.read_csv(self.out/'disagreement.csv')
        pairs = pd.read_csv(self.out/'contrasts.csv')
        a = pairs[(pairs.policy==self.name) & (pairs.baseline=='Response') & (pairs.outcome=='visit')]
        gap = []
        for q in [10,20]:
            group = df[df.quota==q].set_index('group')
            self.assertEqual(group.loc['Uplift only','users'],group.loc['Response only','users'])
            diff = group.loc['Uplift only','contribution']-group.loc['Response only','contribution']
            self.assertAlmostEqual(diff,a.loc[a.budget==q,'gain_diff'].iloc[0])
            gap.append(diff)
        ref = pd.read_csv(self.out/'quota_difference.csv').iloc[0].difference
        self.assertAlmostEqual(gap[0]-gap[1],ref)

    def test_independent_top20(self):
        _, valid, test = split()
        scores, _, _ = load_scores(self.out/'scores', slice(len(valid),None))
        for name,s in scores.items():
            k = round(len(test)*.20)
            a = test[rank(s)<k]
            raw = a[a[:,12]==1,14].mean(dtype=float)-a[a[:,12]==0,14].mean(dtype=float)
            ref = self.df.query('budget==20 and outcome=="visit" and policy==@name').iloc[0]
            self.assertAlmostEqual(raw*k/len(test)*SCALE,ref.raw,places=6)


if __name__ == '__main__':
    unittest.main()
