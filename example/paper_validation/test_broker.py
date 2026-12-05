"""Finite ingress must reject overload without inventing a discovery job."""
import unittest
from .broker import Broker


class BufferTests(unittest.TestCase):
    def test_rejection_and_slot_release(self):
        broker=Broker({0:[1]},{1:dict(kind='A',node=1)},rate=1000)
        parents={i:dict(status='searching') for i in range(10)}
        ids=[broker.enqueue_query(i,'A',0,0) for i in range(9)]
        self.assertTrue(all(q is not None for q in ids[:8]))
        self.assertIsNone(ids[-1]);self.assertEqual(broker.query_occupancy,8)
        self.assertEqual(sum(e['event']=='buffer_rejection' for e in broker.events),1)
        broker.tick(0,lambda a:dict(kind='A',node=1,idle=True,processing=1),
                    lambda a,b:abs(a-b),parents,lambda *args:None)
        self.assertEqual(broker.query_occupancy,0)
        self.assertIsNotNone(broker.enqueue_query(9,'A',0,1))
        self.assertEqual(sum(j['kind']=='query' for j in broker.jobs),8)


if __name__=='__main__':unittest.main()
