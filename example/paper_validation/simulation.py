"""Frozen physical scenario, with evaluator-independent discovery and work."""
import contextlib,gzip,json,math,os,random,time,traceback
from pathlib import Path
from unittest.mock import patch
import networkx as nx
import numpy as np
import pandas as pd
from base.utils.env_reward import get_self_utility
from . import native_export as prior, lifecycle as repaired
from .common import save_json,sha256
from .accounting import service_class
from .native_export import memoized_utility,extract,coverage
from .broker import Broker
REPO=prior.REPO

def streams(seed,cfg):
    n=cfg['population'];roles=list('A'*(n//4)+'B'*(n//4)+'C'*(n//2));random.Random(1800000+seed).shuffle(roles);rng=random.Random(1900000+seed);cal=[];target=[]
    for t in range(cfg['calibration_arrival_end']):
        kinds=['A','B','C','C'];rng.shuffle(kinds)
        for kind in kinds:
            node=rng.choice([i for i,role in enumerate(roles) if role!=kind]);cal.append(dict(arrival=t,kind=kind,node=node))
    count=round(cfg['future_arrival_end']*cfg['future_arrivals_per_tick'])
    for i in range(count):
        kind=rng.choices(list('ABC'),weights=[1,1,2])[0];node=rng.choice([i for i,role in enumerate(roles) if role!=kind]);arrival=cfg['calibration_ticks']+math.floor((i+.5)*cfg['future_arrival_end']/count);target.append(dict(parent_id=i,arrival=arrival,kind=kind,node=node,deadline=arrival+cfg['deadline'],status='pending',completed=None,order_id=None,retry_not_before=arrival,attempts=0))
    return roles,cal,target



def run_one(seed,grades,resource,cfg,output,mode='metered',ratio=1,calibration_only=False):
    import torch
    from example.cloudManufacturing_network import env as native
    from example.cloudManufacturing_network.orderAgent import OrderAgent
    torch.set_num_threads(1);run_id=f'seed-{seed}_grades-{grades}_resource-{resource:g}_{mode}_ratio-{ratio:g}';folder=Path(output)/run_id;folder.mkdir(exist_ok=False);old=Path.cwd();started=time.monotonic();n=cfg['population'];assert cfg['query_capacity']==Broker.query_capacity==n//2;cal_end=cfg['calibration_ticks'];steps=cal_end if calibration_only else cal_end+cfg['future_ticks'];roles,calibration,catalog=streams(seed,cfg);graph=nx.watts_strogatz_graph(n,4,.2,seed=1800000+seed);dist=dict(nx.all_pairs_shortest_path_length(graph));speeds=np.ones(n) if grades==1 else np.repeat(np.linspace(.25,1.75,grades),n//grades);random.Random(2000000+seed).shuffle(speeds);speeds=speeds*resource
    by_tick={}
    for q in calibration:by_tick.setdefault(q['arrival'],[]).append(q)
    class WorkService(repaired.AuditedService):
        def process_order(self):
            value,cost=super().process_order()
            if value:
                model=self.model;order=model._resource_lookup[str(self.order)];now=model.schedule.steps;duration=math.ceil(order.handling_time/float(speeds[self.pos]));change=self.arrive_pos_time+duration-self.order_end_time;self.order_end_time=int(self.arrive_pos_time+duration);self.daily_cost_total+=change*self.daily_cost;cost+=change*self.daily_cost;model.agent_matrix[str(now)][str(self.unique_id)]=[value,cost];record=model.booked_components[-1];record['cost']=cost;record['operating']+=change*self.daily_cost;model.processing_records.append(dict(order_id=int(order.unique_id),agent_id=int(self.unique_id),accepted=now,arrival=self.arrive_pos_time,finish=self.order_end_time,work=order.handling_time,equipment=float(speeds[self.pos]),duration=duration))
            return value,cost
    Service=service_class(WorkService)
    class StableService(Service):
        def __hash__(self):return int(self.unique_id)
    class StableOrder(OrderAgent):
        def __hash__(self):return int(self.unique_id)
    class Network(repaired.LifecycleRepairedNetwork):
        def __init__(self,*args,**kwargs):
            self.parents={q['parent_id']:dict(q) for q in catalog};self.processing_records=[];self.parent_events=[];self.broker=None;self.calibration_snapshot=None;self.releases=[];super().__init__(*args,**kwargs)
        def parent_event(self,pid,event,t,**kw):self.parent_events.append(dict(parent_id=pid,event=event,step=t,**kw))
        def state(self,aid):
            a=self._agent_lookup[str(aid)];return dict(kind=a.service_type,node=a.pos,idle=a.state==0 and a._contract_order is None and not a.order,processing=math.ceil(cfg['future_work']/float(speeds[a.pos])))
        def freeze(self):
            assert self.schedule.steps==cal_end and all(a.state==0 and a._contract_order is None for a in self.all_agents)
            rows=[dict(run_id=run_id,agent_id=a.unique_id,node=a.pos,service_type=a.service_type,U_i=get_self_utility(self.agent_matrix,a.unique_id,cal_end,gamma=1),equipment=float(speeds[a.pos])) for a in self.all_agents];agents=pd.DataFrame(rows);mean=sum(agents.U_i.tolist())/n;assert mean>0;bins=np.searchsorted(cfg['relative_grid_edges'],agents.U_i.to_numpy()/mean,side='right');agents['directory_id']=bins;registry={int(g):s.agent_id.tolist() for g,s in agents.groupby('directory_id')};metadata={int(a.agent_id):dict(kind=a.service_type,node=int(a.node)) for a in agents.itertuples()};self.broker=Broker(registry,metadata,cfg['broker_operations_per_tick']*resource,ratio,oracle=mode=='oracle');self.calibration_snapshot=agents;agents.to_csv(folder/'calibration_agents.csv',index=False)
            profiler=Broker(registry,metadata,cfg['broker_operations_per_tick']*resource,ratio,oracle=mode=='oracle')
            for aid in metadata:profiler.set_available(aid,True)
            prof=[]
            for kind in 'ABC':
                for node in range(n):
                    request=dict(kind='query',job_id=-1,parent_id=-1,required_type=kind,node=node,queued_at=cal_end)
                    measured=profiler._start(request,cal_end,self.state,lambda a,b:dist[a][b],{-1:dict(status='pending')})
                    prof.append(dict(kind=kind,node=node,directory_units=sum(ratio for op in measured['ops'] if op['level']=='directory'),provider_units=sum(1 for op in measured['ops'] if op['level']=='provider'),maintenance_units=sum(1 for op in measured['ops'] if op['level']=='maintenance')))
            pd.DataFrame(prof).to_csv(folder/'independent_operation_profile.csv',index=False)
            components={(int(r['step']),str(r['agent_id'])):r for r in self.booked_components};books=[]
            for t,entries in self.agent_matrix.items():
                if int(t)>cal_end:continue
                for aid,(reward,cost) in entries.items():
                    r=components[(int(t),str(aid))];assert r['reward']==reward and r['cost']==cost;books.append(dict(step=int(t),agent_id=int(aid),booked_reward=reward,booked_cost=cost,booked_processing=r['processing'],booked_movement=r['movement'],booked_operating=r['operating']))
            pd.DataFrame(books).to_csv(folder/'calibration_bookings.csv.gz',index=False);save_json(folder/'registry.json',dict(registry=registry,score_clock=cal_end,independent_future_start=cal_end,edges=cfg['relative_grid_edges'],mean=mean))
        def discovered(self,pid,aid,t,query):
            p=self.parents[pid]
            if aid is None:p.update(status='pending',retry_not_before=t+1);self.parent_event(pid,'discovery_no_available_provider',t,query_id=query)
            else:p.update(status='ready',provider=aid,query_id=query);self.releases.append(pid);self.parent_event(pid,'discovery_complete',t,query_id=query,provider_id=aid)
        def generate_orders(self):
            t=self.schedule.steps;descriptors=[];released=[]
            if t<cal_end:
                descriptors=[[q['kind'],cfg['calibration_price'],cfg['processing_fee'],2,q['node']] for q in by_tick.get(t,[])]
            else:
                assert self.broker is not None
                for pid,p in self.parents.items():
                    if p['status'] in ['delivered','cancelled']:continue
                    if t>=p['deadline']:
                        p['status']='cancelled';self.parent_event(pid,'parent_cancellation',t)
                        order=self._resource_lookup.get(str(p['order_id']))
                        if order is not None and not order.occupied:order.done=True;self.audit_event(order,'parent_cancellation',t)
                        if order is None or not order.occupied:
                            for aid,owner in list(self.broker.leases.items()):
                                if owner==pid:self.broker.release(aid,t)
                    elif p['status']=='released':
                        order=self._resource_lookup.get(str(p['order_id']))
                        if order is None or (not order.occupied and t-order.time_start>=2):
                            if order is not None:order.done=True;self.audit_event(order,'gateway_withdrawal',t)
                            self.broker.release(p['provider'],t);p.update(status='pending',order_id=None,retry_not_before=t+1);self.parent_event(pid,'unaccepted_discovery_retry',t)
                    if p['arrival']==t:self.parent_event(pid,'parent_arrival',t)
                    if p['status']=='pending' and p['arrival']<=t and p['retry_not_before']<=t:
                        p['attempts']+=1
                        query=self.broker.enqueue_query(pid,p['kind'],p['node'],t)
                        if query is None:
                            p['status']='cancelled'
                            assert not any(owner==pid for owner in self.broker.leases.values())
                            self.parent_event(pid,'buffer_rejection',t,query_occupancy=self.broker.query_occupancy,query_capacity=self.broker.query_capacity)
                            self.parent_event(pid,'parent_cancellation',t,reason='buffer_full')
                        else:
                            p['status']='searching'
                            self.parent_event(pid,'discovery_submitted',t,query_id=query)
                self.broker.tick(t,self.state,lambda a,b:dist[a][b],self.parents,self.discovered)
                for pid in self.releases:
                    p=self.parents[pid]
                    if p['status']=='ready' and t<p['deadline']:
                        descriptors.append([p['kind'],cfg['future_price'],cfg['processing_fee'],2,p['node']]);released.append(pid)
                self.releases=[]
            self.all_orders_list[t]=descriptors;super().generate_orders()
            for i,order in enumerate(self.new_orders):
                order.handling_time=cfg['calibration_work'] if t<cal_end else cfg['future_work']
                if t>=cal_end:
                    pid=released[i];p=self.parents[pid];p.update(status='released',order_id=int(order.unique_id));order.parent_id=pid;order.discovered_provider=p['provider'];self.parent_event(pid,'native_order_release',t,order_id=int(order.unique_id),provider_id=p['provider'])
        def sufficient_constraint(self,order,service):
            if hasattr(order,'discovered_provider') and service.unique_id!=order.discovered_provider:return 0
            if order.done:return 0
            return super().sufficient_constraint(order,service)
        def audit_service_completion(self,order,service):
            super().audit_service_completion(order,service)
            if hasattr(order,'parent_id'):
                t=self.schedule.steps;p=self.parents[order.parent_id]
                if p['status']!='cancelled' and t<p['deadline']:p.update(status='delivered',completed=int(t));self.parent_event(order.parent_id,'parent_delivery',t,order_id=int(order.unique_id),provider_id=service.unique_id)
                elif p['status']!='cancelled':p['status']='cancelled';self.parent_event(order.parent_id,'parent_cancellation',t)
                self.broker.release(service.unique_id,t)
    try:
        os.chdir(folder)
        with (folder/'simulation.log').open('w') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
            policy=prior.load_policy();random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);iterator=iter(roles);original_type=native.generate_service_type
            def kind():original_type();return next(iterator)
            energy=random.Random(300000+seed)
            with patch.object(native,'ServiceAgent',StableService),patch.object(native,'OrderAgent',StableOrder),patch.object(native,'generate_service_type',kind),patch.object(native,'generate_energy',lambda:energy.uniform(*cfg['initial_cash'])),patch.object(native,'all_orders_list',lambda *a:[[] for _ in range(steps)]),patch.object(native.nx,'erdos_renyi_graph',lambda **kw:graph.copy()),patch.object(native,'get_self_utility',memoized_utility(native.get_self_utility)):
                model=Network(num_nodes=n,avg_node_degree=4,ratio_low=0,ratio_medium=0,ratio_imitate=0,is_training=True,reset_random=True,episode_length=steps,network_type='ER');model.is_training=False;model.trainer=prior.PolicyDriver(policy);model.random.seed(seed);model.audit_run_id=run_id;save_json(folder/'exogenous.json',dict(seed=seed,grades=grades,resource=resource,mode=mode,ratio=ratio,roles=roles,equipment=speeds.tolist(),graph_edges=sorted(map(sorted,graph.edges())),calibration_catalog=calibration,future_catalog=catalog))
                for _ in range(steps):
                    model.step();assert len(model.all_agents)==n and not any(a.done for a in model.all_agents)
                    if model.schedule.steps==cal_end:model.freeze()
                native_row=extract(model,run_id,seed,dict(grades=grades,resource_class=resource,gateway=mode,directory_ratio=ratio),steps,folder);contracts,checks=coverage(model,steps);contracts.to_csv(folder/'coverage_contracts.csv',index=False);checks.to_csv(folder/'coverage_checks.csv',index=False);pd.DataFrame(model.processing_records).to_csv(folder/'processing_records.csv',index=False)
                parents=pd.DataFrame(model.parents.values());parents.insert(0,'run_id',run_id);parents.to_csv(folder/'parents.csv',index=False);pd.DataFrame(model.parent_events).to_csv(folder/'parent_events.csv.gz',index=False);pd.DataFrame(model.broker.jobs).to_csv(folder/'broker_jobs.csv.gz',index=False);pd.DataFrame(model.broker.operations).to_json(folder/'broker_operations.jsonl.gz',orient='records',lines=True,compression='gzip');pd.DataFrame(model.broker.events).to_json(folder/'broker_queue_events.jsonl.gz',orient='records',lines=True,compression='gzip');pd.DataFrame(model.broker.execution).to_csv(folder/'broker_execution.csv.gz',index=False)
                done=parents.status.eq('delivered');count=int(done.sum());cash=pd.DataFrame(model.operating_cost_events);future_cash=cash.loc[cash.step.ge(cal_end),'amount'].sum();units=model.broker.units_consumed;u=model.calibration_snapshot;row=dict(native_row,calibration_only=calibration_only,calibration_P=sum(u.U_i.tolist()),parent_arrivals=len(parents),parent_completed=count,parent_TCR=count/len(parents) if not calibration_only else None,parent_ACT=float((parents.loc[done,'completed']-parents.loc[done,'arrival']).mean()) if count else None,parent_UTC=(future_cash+units*cfg['broker_cash_per_operation_unit'])/count if count else None,broker_units=units,broker_cash=units*cfg['broker_cash_per_operation_unit'],elapsed_seconds=time.monotonic()-started);save_json(folder/'run.json',row)
                if not calibration_only:
                    assert parents.status.isin(['delivered','cancelled']).all();assert model.broker.active is None and not model.broker.queue;np.testing.assert_allclose(units,sum(q['units'] for q in model.broker.operations),atol=1e-9)
        with gzip.open(folder/'simulation.log.gz','wt',encoding='ascii') as stream:stream.write((folder/'simulation.log').read_text().encode('ascii','backslashreplace').decode())
        (folder/'simulation.log').unlink();return row
    except Exception:save_json(folder/'failure.json',dict(traceback=traceback.format_exc()));raise
    finally:os.chdir(old)
