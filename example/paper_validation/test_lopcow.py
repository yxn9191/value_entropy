"""Independent arithmetic, reference fixture, and domain checks."""
import json
import math
import unittest
import numpy as np
from .lopcow_marcos import lopcow_marcos, lopcow_weights, marcos


class OperatorChecks(unittest.TestCase):
    def test_lopcow_hand_derived_weights(self):
        x = np.array([[1, 2], [2, 2], [3, 1], [4, 1]], float)
        w, _, _, _ = lopcow_weights(x, [True, False], ddof=1)
        first = math.log(2.1) / (math.log(2.1) + math.log(1.5))
        np.testing.assert_allclose(w, [first, 1 - first], rtol=1e-13)

    def test_pymcdm_published_marcos_fixture(self):
        # Official pymcdm MARCOS documentation example, not fitted to our runs.
        x = np.array([[660,1000,1600,18,1200], [800,1000,1600,24,900],
                      [980,1000,2500,24,900], [920,1500,1600,24,900],
                      [1380,1500,1500,24,1150], [1230,1000,1600,24,1150],
                      [680,1500,1600,18,1100], [960,2000,1600,12,1150]], float)
        score, _ = marcos(x, [False,True,True,True,True], [.1061,.3476,.3330,.1185,.0949])
        np.testing.assert_allclose(np.round(score,4), [.5649,.5543,.6410,.6174,.6016,.5453,.6282,.6543])

    def test_independent_scalar_pipeline(self):
        x = np.random.default_rng(65165).uniform(1, 10, (23,4))
        benefits = [True,False,True,False]
        pv = []
        columns = list(zip(*x.tolist()))
        for column, benefit in zip(columns, benefits):
            lo, hi = min(column), max(column)
            z = [(v-lo)/(hi-lo) if benefit else (hi-v)/(hi-lo) for v in column]
            mean = math.fsum(z)/len(z)
            sd = math.sqrt(math.fsum((v-mean)**2 for v in z)/(len(z)-1))
            rms = math.sqrt(math.fsum(v*v for v in z)/len(z))
            pv.append(abs(math.log(rms/sd))*100)
        w = [v/math.fsum(pv) for v in pv]
        ideal = [max(c) if b else min(c) for c,b in zip(columns,benefits)]
        anti = [min(c) if b else max(c) for c,b in zip(columns,benefits)]
        def total(row):
            return math.fsum(ww*(v/ii if b else ii/v) for v,ii,b,ww in zip(row,ideal,benefits,w))
        sa, si = total(anti), total(ideal)
        expected=[]
        for row in x.tolist():
            minus, plus = total(row)/sa, total(row)/si
            fplus, fminus = minus/(plus+minus), plus/(plus+minus)
            expected.append((plus+minus)/(1+(1-fplus)/fplus+(1-fminus)/fminus))
        actual = lopcow_marcos(x, benefits, floor=None)
        np.testing.assert_allclose(actual.weights,w,rtol=1e-13)
        np.testing.assert_allclose(actual.scores,expected,rtol=1e-13)

    def test_scaling_row_order_and_constant_column(self):
        x=np.random.default_rng(65).uniform(1,10,(23,3));b=[True,False,True]
        first=lopcow_marcos(x,b)
        scaled=lopcow_marcos(x*np.array([.01,100,7]),b)
        perm=np.random.default_rng(66).permutation(len(x))
        reordered=lopcow_marcos(x[perm],b)
        extra=lopcow_marcos(np.column_stack((x,np.zeros(len(x)))),b+[False])
        np.testing.assert_allclose(first.scores,scaled.scores,rtol=1e-13)
        np.testing.assert_allclose(first.scores[perm],reordered.scores,rtol=1e-13)
        np.testing.assert_allclose(first.scores,extra.scores,rtol=1e-13)
        self.assertEqual(extra.weights[-1],0)

    def test_zero_and_constant_domain_are_explicit(self):
        x=np.array([[1,0],[2,.5],[3,1],[4,.25]],float)
        strict=lopcow_marcos(x,[True,False],floor=None)
        regularized=lopcow_marcos(x,[True,False],floor=1e-8)
        self.assertTrue(np.isnan(strict.scores).all())
        self.assertTrue(np.isfinite(regularized.scores).all())
        self.assertEqual(len(regularized.diagnostics['floored_positions_active']),1)
        constant=lopcow_marcos(np.ones((4,2)),[True,False])
        self.assertEqual(len(np.unique(constant.scores)),1)
        negative=lopcow_marcos(np.array([[-1,1],[1,2],[2,3]],float),[True,False])
        self.assertTrue(np.isnan(negative.scores).all())


if __name__=='__main__':
    unittest.main()
