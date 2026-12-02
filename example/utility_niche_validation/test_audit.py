import unittest
import numpy as np
from audit import independent_composite, rank_rho
from evaluators import OPERATORS


class AuditTests(unittest.TestCase):
    def test_constant_correlations_are_undefined_not_zero(self):
        result=rank_rho(np.ones((6,1)),np.arange(6)[:,None])
        self.assertTrue(np.isnan(result[0,0]))

    def test_balanced_scale_replication_has_defined_zero_correlation(self):
        x=np.repeat([98.,100.,102.],3)[:,None]
        y=np.tile([.2,.6,.4],3)[:,None]
        self.assertEqual(rank_rho(x,y)[0,0],0.)
        self.assertEqual(len(np.unique(x)),3)

    def test_independent_equations_on_nondegenerate_inputs(self):
        x=np.array([[200,20,0],[250,35,1],[150,15,2],[260,40,3],[230,17,.5]],float)
        for method in ['EWM-TOPSIS','MEREC-CoCoSo','CRITIC-EDAS']:
            with self.subTest(method=method):
                scores,weights=independent_composite(x,[True,False,True],method)
                reference=OPERATORS[method](x,[True,False,True])
                np.testing.assert_allclose(scores,reference.scores,atol=1e-10)
                np.testing.assert_allclose(weights,reference.weights,atol=1e-10)


if __name__=='__main__':unittest.main()
