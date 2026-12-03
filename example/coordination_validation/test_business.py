import unittest
import networkx as nx
import pandas as pd
from .business import deliver

class BusinessTests(unittest.TestCase):
    def test_communication_and_sync_are_real_queued_work(self):
        orders=pd.DataFrame([dict(order_id=1,arrival_step=0,completion_step=2,assigned_providers='[1,2]',required_types='AB'),dict(order_id=2,arrival_step=0,completion_step=2,assigned_providers='[1,2]',required_types='AB')])
        tasks,msg,sync,cost=deliver(orders,nx.path_graph(3),{1:0,2:2},5,link_lanes=1,coordinators=1,tick_cost=10)
        self.assertEqual(msg.start.tolist(),[2,4]);self.assertEqual(tasks.delivery_complete.tolist(),[5,7])
        self.assertFalse(tasks.actually_delivered.any());self.assertEqual(cost,40)
    def test_single_task_and_unproduced_task(self):
        orders=pd.DataFrame([dict(order_id=1,arrival_step=0,completion_step=2,assigned_providers='[1]',required_types='A'),dict(order_id=2,arrival_step=0,completion_step=float('nan'),assigned_providers='[]',required_types='AB')])
        tasks,msg,sync,cost=deliver(orders,nx.path_graph(2),{1:0},5)
        self.assertEqual(tasks.actually_delivered.tolist(),[True,False]);self.assertEqual(cost,0);self.assertEqual(len(msg),0)

if __name__=='__main__':unittest.main()
