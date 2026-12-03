import unittest
from .run import workload,catalog_hash

class RoleDomainTests(unittest.TestCase):
    def test_same_task_catalog_for_two_clocks(self):
        a=workload(9500,'native_bursts',8,300);b=workload(9500,'uniform',8,300)
        self.assertEqual(sum(map(len,a)),320)
        self.assertEqual(catalog_hash(a),catalog_hash(b))
