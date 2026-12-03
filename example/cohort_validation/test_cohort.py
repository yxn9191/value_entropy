"""Prespecified task pairing and non-feedback checks."""
import unittest
from .run import workload,catalog_hash


class CohortTests(unittest.TestCase):
    def test_same_catalog_same_count_different_arrival_clocks(self):
        a=workload(9101,'native_bursts',100,300);b=workload(9101,'uniform',100,300)
        self.assertEqual(sum(map(len,a)),4016)
        self.assertEqual(sum(map(len,b)),4016)
        self.assertEqual(catalog_hash(a),catalog_hash(b))
        self.assertNotEqual(list(map(len,a)),list(map(len,b)))
        self.assertLessEqual(max(map(len,b))-min(map(len,b)),1)

    def test_new_seed_is_new_catalog(self):
        self.assertNotEqual(catalog_hash(workload(9101,'uniform',100,300)),
                            catalog_hash(workload(9102,'uniform',100,300)))
        self.assertEqual(workload(9101,'uniform',100,300),workload(9101,'uniform',100,300))


if __name__=='__main__':unittest.main()
