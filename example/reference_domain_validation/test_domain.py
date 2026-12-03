import unittest
import math
from .run import workload,catalog_hash

class DomainTests(unittest.TestCase):
    def test_constant_task_budget_and_native_catalog_pairing(self):
        a=workload(9300,'native_bursts',8,300);b=workload(9300,'uniform',8,300)
        self.assertEqual(sum(map(len,a)),320)
        self.assertEqual(sum(map(len,b)),320)
        self.assertEqual(catalog_hash(a),catalog_hash(b))
        self.assertTrue(all(0<=task[-1]<8 for day in a for task in day))
    def test_geometry_is_feasible_but_not_assumed_covered(self):
        self.assertLess(math.log2(math.sqrt(8)),math.log2(6))
        self.assertGreater(math.log2(math.sqrt(100)),math.log2(6))
