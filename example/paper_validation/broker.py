"""A finite ingress buffer on the unchanged actual ranking processor."""
from .ranking import Broker as UnlimitedBroker


class Broker(UnlimitedBroker):
    # One waiting-query slot per two providers; fixed before this pilot.
    query_capacity = 8

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.query_occupancy=0

    def enqueue_query(self,parent_id,kind,node,t):
        if self.query_occupancy>=self.query_capacity:
            self.events.append(dict(event='buffer_rejection',queued_at=t,
                parent_id=int(parent_id),query_occupancy=self.query_occupancy,
                query_capacity=self.query_capacity,required_type=kind,node=int(node)))
            return None
        query=super().enqueue_query(parent_id,kind,node,t)
        self.query_occupancy+=1
        return query

    def tick(self,*args,**kwargs):
        old=len(self.jobs)
        super().tick(*args,**kwargs)
        self.query_occupancy-=sum(j['kind']=='query' for j in self.jobs[old:])
        assert 0<=self.query_occupancy<=self.query_capacity
        assert self.query_occupancy==sum(j['kind']=='query' for j in self.queue)+(self.active is not None and self.active['kind']=='query')
