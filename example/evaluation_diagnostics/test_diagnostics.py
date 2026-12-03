import unittest
import numpy as np
import pandas as pd
from example.evaluation_diagnostics.run import candidates,weighted_summary,phase_valid,KINDS

class DiagnosticsTests(unittest.TestCase):
    def test_cross_seed_pairs_are_not_silently_discarded(self):
        runs=pd.DataFrame(dict(run_id=['a','b','c'],seed=[1,2,3],population=[100]*3,steps=[300]*3,
            arrival_count=[4000]*3,arrival_profile=['uniform']*3,P=[100,104,130]))
        demand=pd.DataFrame([dict(mean_bonus=300,**{k:1/7 for k in KINDS}) for _ in range(3)])
        cfg=dict(same_conditions=['population','steps','arrival_count','arrival_profile'],relative_productivity_gap_max=.05,
            task_type_proportion_absolute_gap_max=.02,relative_mean_bonus_gap_max=.05)
        pairs=candidates(runs,demand,cfg)
        self.assertEqual(len(pairs),1);self.assertEqual(pairs.iloc[0].scope,'cross_seed')
        demand.loc[1,'A']+=.03
        self.assertTrue(candidates(runs,demand,cfg).empty)

    def test_endpoint_phase_preserves_original_clock(self):
        frame=pd.DataFrame({'step':[299,300],'event':['completion','service_start']})
        self.assertTrue(phase_valid(frame,300,'event','service_start'))
        self.assertFalse(phase_valid(frame,300))
        frame.loc[1,'event']='completion'
        self.assertFalse(phase_valid(frame,300,'event','service_start'))

    def test_ties_and_empty_bootstrap_are_explicit(self):
        correct=np.array([[True]*7,[False]*7,[True]*7]);ties=np.array([[False]*7,[True]*7,[False]*7])
        outcome_ties=np.array([False,False,True]);weights=np.array([[1,1,1],[0,0,0],[3,1,0]])
        score,tie=weighted_summary(correct,ties,outcome_ties,weights)
        np.testing.assert_allclose(score[[0,2],0],[.5,.75]);np.testing.assert_allclose(tie[[0,2],0],[.5,.25])
        self.assertTrue(np.isnan(score[1]).all())

if __name__=='__main__':unittest.main()
