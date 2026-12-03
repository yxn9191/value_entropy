import unittest
from pathlib import Path
import numpy as np
from base.utils.env_reward import get_self_utility
from example.cohort_validation.candidate_budget_audit import load_native_and_order_counter,fixture
from .run import memoized_utility


class BudgetTests(unittest.TestCase):
    def test_more_eligible_relations_cannot_shrink_order_counter_fixture(self):
        root=Path(__file__).resolve().parents[2]
        old,new,_=load_native_and_order_counter(root/'example/cloudManufacturing_network/env.py')
        self.assertEqual([len(old(fixture(d))[0]) for d in [False,True]],[7,2])
        self.assertEqual([len(new(fixture(d))[0]) for d in [False,True]],[12,12])
        self.assertTrue(all(len(new(fixture(d))[1])<=10 for d in [False,True]))

    def test_exact_cache_handles_current_row_updates(self):
        cached=memoized_utility(get_self_utility)
        ledger={'0':{},'1':{'1':[7.,2.]}}
        self.assertEqual(cached(ledger,1,1),5.)
        ledger['1']['1']=[9.,2.]
        self.assertEqual(cached(ledger,1,1),7.)
        ledger['2']={'1':[2.,1.]}
        self.assertEqual(cached(ledger,1,2),4.)
        np.testing.assert_equal(cached(ledger,1,2,.5),get_self_utility(ledger,1,2,.5))
