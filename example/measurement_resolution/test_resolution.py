import unittest
import numpy as np
from base.utils.env_reward import H_t
from .run import niche_counts

class MeasurementTests(unittest.TestCase):
    def test_native_partition_and_nested_information(self):
        u=np.array([.2,.4,.7,.9,1.1,1.3,1.6,1.8])
        native=niche_counts(u,1.)
        np.testing.assert_array_equal(native,[0,0,4,4,0,0])
        half=niche_counts(u,.5);quarter=niche_counts(u,.25)
        self.assertEqual(native.sum(),8)
        self.assertGreaterEqual(H_t(half),H_t(native))
        self.assertGreaterEqual(H_t(quarter),H_t(half))
    def test_zero_mean_not_replaced_with_arbitrary_groups(self):
        with self.assertRaises(ValueError):niche_counts([-1.,1.],.25)
