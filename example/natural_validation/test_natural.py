"""Leakage, undefined-rank and exogenous-pairing regression checks."""
import unittest
import numpy as np
import pandas as pd
from .run import workload
from .analyze import rho, score


class NaturalValidationTests(unittest.TestCase):
    def test_task_pairing_uses_actual_type_and_independent_reproducible_stream(self):
        low=workload(8802,.15,100,300)
        high=workload(8802,.5,100,300)
        self.assertEqual(high,workload(8802,.5,100,300))
        self.assertNotEqual(high,workload(8803,.5,100,300))
        for a,b in zip(low,high):self.assertEqual(a,b[:len(a)])
        for daily in high:
            for kind,bonus,*_ in daily:
                bounds={1:(100,300),2:(400,800),3:(1600,3200)}[len(kind)]
                self.assertTrue(bounds[0]<=bonus<=bounds[1])

    def test_undefined_rank_is_not_zero(self):
        self.assertTrue(np.isnan(rho(np.ones((5,1)),np.arange(5)[:,None])[0,0]))

    def test_external_labels_cannot_change_scores(self):
        runs=pd.DataFrame(dict(run_id=list('abcde'),P=[2.,8.,4.,7.,1.],
            H=[.1,.4,.3,.2,.5],H_best=[3.32]*5,Ours=[2.,7.,4.,6.,1.],
            current_booked_revenue=[30.,90.,40.,50.,20.],
            current_booked_processing=[5.,15.,9.,7.,6.],
            current_booked_movement=[2.,5.,1.,8.,4.],
            current_booked_operating=[1.,3.,5.,2.,7.],TCR=np.arange(5),ACT=np.arange(5),UTC=np.arange(5)))
        for regime in ['financial_only','financial_plus_H','financial_plus_reference_deviation']:
            before=score(runs,regime)[0]
            changed=runs.copy();changed[['TCR','ACT','UTC']]=-999
            pd.testing.assert_frame_equal(before,score(changed,regime)[0])


if __name__=='__main__':unittest.main()
