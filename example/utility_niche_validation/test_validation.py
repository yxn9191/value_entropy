import importlib.util
from pathlib import Path
import unittest

import numpy as np

from run import utility_classes, entropy, deliver


class FormulaTests(unittest.TestCase):
    def test_classes_follow_measured_utility(self):
        u, groups = utility_classes([30, 30, 50, 50], [10]*4, 10, 1e-6)
        self.assertEqual(groups, [[0,1],[2,3]])
        self.assertEqual(entropy(groups), 1.)
        # Changing monetary returns changes classification, without team labels.
        _, changed = utility_classes([30]*4, [10]*4, 10, 1e-6)
        self.assertEqual(len(changed),1)

    def test_original_public_utility_and_entropy_formula(self):
        path = Path(__file__).resolve().parents[2]/'base/utils/env_reward.py'
        spec = importlib.util.spec_from_file_location('public_reward',path)
        public = importlib.util.module_from_spec(spec);spec.loader.exec_module(public)
        matrix={str(t):{'1':[3.,1.]} for t in range(301)}
        matrix['0']={'1':[0.,0.]}
        self.assertAlmostEqual(public.get_self_utility(matrix,1,300,gamma=1),2.)
        self.assertAlmostEqual(public.H_t([25]*4),2.)
        hb=np.log2(10)
        expected=np.exp(abs((.884-hb)/hb)-abs((2-hb)/hb))
        self.assertAlmostEqual(public.get_vge([25]*4),expected)

    def test_queue_conserves_work_and_preserves_unfinished(self):
        events, result=deliver([0,0],[0,0],[0,0],[1,1],[[0]],1,5,'serial')
        self.assertEqual(result['completed'],1)
        self.assertEqual(result['TCR'],.5)
        self.assertEqual(result['platform_cost'],5)
        self.assertFalse(events[-1][-1])


if __name__=='__main__':unittest.main()
