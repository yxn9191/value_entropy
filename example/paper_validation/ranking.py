"""Real two-level candidate ranking and a finite, operation-metered processor.

This module has no access to H, H_best, value entropy or evaluator scores.
Directory IDs are supplied registrations, not evaluation results.
"""
from collections import deque
import math


class Meter:
    def __init__(self):self.operations=[]
    def rank(self,records,level,key):
        keyed=[]
        for record in records:
            value=key(record);self.operations.append(dict(level=level,operation='read_key',record=record['id'],key=list(value)));keyed.append((value,record))
        def sort(a):
            if len(a)<2:return a
            half=len(a)//2;left=sort(a[:half]);right=sort(a[half:]);i=j=0;out=[]
            while i<len(left) and j<len(right):
                before=left[i][0]<=right[j][0];self.operations.append(dict(level=level,operation='compare',left=left[i][1]['id'],right=right[j][1]['id'],left_key=list(left[i][0]),right_key=list(right[j][0]),left_precedes=bool(before)))
                if before:out.append(left[i]);i+=1
                else:out.append(right[j]);j+=1
            return out+left[i:]+right[j:]
        return [r for _,r in sort(keyed)]


class Broker:
    def __init__(self,registry,provider_metadata,rate,directory_ratio=1,oracle=False):
        self.registry=registry;self.providers=provider_metadata;self.rate=rate;self.ratio=directory_ratio;self.oracle=oracle
        self.queue=deque();self.active=None;self.leases={};self.available={a:False for a in provider_metadata};self.groups=[];self.worker_group={};self.idle_counts={}
        for group,ids in sorted(registry.items()):
            types={k:sum(provider_metadata[a]['kind']==k for a in ids) for k in 'ABC'}
            self.groups.append(dict(id=int(group),members=list(ids),type_counts=types,centroid=provider_metadata[ids[0]]['node']));self.idle_counts[int(group)]={k:0 for k in 'ABC'}
            for aid in ids:self.worker_group[aid]=int(group)
        self.jobs=[];self.operations=[];self.execution=[];self.events=[];self.next_id=0;self.units_consumed=0.
        for aid in sorted(self.providers):self.enqueue_update(aid,0)

    def set_available(self,aid,value):
        old=self.available[aid];self.available[aid]=bool(value)
        self.idle_counts[self.worker_group[aid]][self.providers[aid]['kind']]+=int(bool(value))-int(old)

    def enqueue_update(self,aid,t):
        self._enqueue(dict(kind='update',provider_id=int(aid),queued_at=t))

    def enqueue_query(self,parent_id,kind,node,t):
        return self._enqueue(dict(kind='query',parent_id=int(parent_id),required_type=kind,node=int(node),queued_at=t))

    def _enqueue(self,job):
        job=dict(job,job_id=self.next_id);self.next_id+=1;self.queue.append(job);self.events.append(dict(event='queued',**job));return job['job_id']

    def release(self,aid,t):
        self.leases.pop(int(aid),None);self.enqueue_update(aid,t)

    def _start(self,job,t,state,distance,parents):
        job=dict(job,started_at=t,executed_units=0.,cursor=0,operation_left=0.)
        if job['kind']=='update':
            job['ops']=[dict(level='maintenance',operation='availability_update',record=job['provider_id'])];job['candidates']=[]
        elif parents[job['parent_id']]['status'] in ['delivered','cancelled']:
            job['ops']=[dict(level='maintenance',operation='cancelled_query_check',record=job['parent_id'])];job['candidates']=[];job['cancelled_before_start']=True
        else:
            meter=Meter();kind=job['required_type'];node=job['node']
            def group_key(g):
                idle=self.idle_counts[g['id']][kind]
                return (g['type_counts'][kind]==0,idle==0,-idle,distance(g['centroid'],node),g['id'])
            directories=meter.rank(self.groups,'directory',group_key);chosen=next((g for g in directories if g['type_counts'][kind]),None)
            candidates=[]
            if chosen is not None:
                rows=[dict(id=a,**state(a)) for a in chosen['members']]
                def provider_key(p):
                    p['feasible']=bool(p['kind']==kind and p['idle'] and p['id'] not in self.leases and distance(p['node'],node)>0)
                    return (p['kind']!=kind,not p['idle'] or p['id'] in self.leases,distance(p['node'],node)==0,distance(p['node'],node)+p['processing'],p['id'])
                ranked_providers=meter.rank(rows,'provider',provider_key);candidates=[p['id'] for p in ranked_providers if p['feasible']]
                job['selected_directory']=chosen['id']
            job['ops']=meter.operations+[dict(level='provider',operation='lease_validation',record=job['parent_id'])];job['candidates']=candidates
            if self.oracle:
                job['unbilled_operations']=len(job['ops']);job['ops']=[]
        job['required_units']=sum(self.ratio if op['level']=='directory' else 1 for op in job['ops']);return job

    def tick(self,t,state,distance,parents,on_discovery):
        budget=float(self.rate)
        while budget>1e-12 and (self.active is not None or self.queue):
            if self.active is None:self.active=self._start(self.queue.popleft(),t,state,distance,parents)
            j=self.active
            while j['cursor']<len(j['ops']) and budget>1e-12:
                op=j['ops'][j['cursor']]
                if j['operation_left']==0:j['operation_left']=self.ratio if op['level']=='directory' else 1
                consumed=min(budget,j['operation_left']);budget-=consumed;j['operation_left']-=consumed;j['executed_units']+=consumed;self.units_consumed+=consumed
                self.execution.append(dict(job_id=j['job_id'],operation_index=j['cursor'],step=t,units=consumed))
                if j['operation_left']<1e-12:
                    self.operations.append(dict(job_id=j['job_id'],parent_id=j.get('parent_id'),step=t,operation_index=j['cursor'],units=self.ratio if op['level']=='directory' else 1,**op));j['cursor']+=1;j['operation_left']=0.
            if j['cursor']<len(j['ops']):break
            if j['kind']=='update':
                aid=j['provider_id'];self.set_available(aid,bool(state(aid)['idle'] and aid not in self.leases))
            else:
                pid=j['parent_id'];selected=None
                if parents[pid]['status'] not in ['delivered','cancelled']:
                    for aid in j['candidates']:
                        s=state(aid)
                        if s['kind']==j['required_type'] and s['idle'] and aid not in self.leases and distance(s['node'],j['node'])>0:
                            selected=aid;self.leases[aid]=pid;self.set_available(aid,False);break
                    if j['candidates']:assert selected==j['candidates'][0], 'Snapshot candidate changed without an intervening lease'
                    on_discovery(pid,selected,t,j['job_id'])
                j['selected_provider']=selected
            assert math.isclose(j['executed_units'],j['required_units'],rel_tol=1e-12,abs_tol=1e-10)
            j['finished_at']=t;self.jobs.append({k:v for k,v in j.items() if k not in ['ops','operation_left','cursor']});self.active=None
