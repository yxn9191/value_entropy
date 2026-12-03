"""Score-blind external communication and final-delivery discrete-event layer."""
import heapq
import itertools
import json
import math
import networkx as nx
import pandas as pd


def deliver(orders,graph,positions,horizon,link_lanes=8,coordinators=4,tick_cost=10.):
    links=[(0.,i) for i in range(link_lanes)];heapq.heapify(links)
    coordinators_heap=[(0.,i) for i in range(coordinators)];heapq.heapify(coordinators_heap)
    distances=dict(nx.all_pairs_shortest_path_length(graph));messages=[];jobs=[];rows=[];sessions=[]
    ready=orders.loc[orders.completion_step.notna()].sort_values(['completion_step','order_id'])
    for o in ready.itertuples():
        members=list(map(int,json.loads(o.assigned_providers)));release=float(o.completion_step)
        ends=[release]
        for a,b in itertools.combinations(members,2):
            duration=distances[positions[a]][positions[b]]
            free,lane=heapq.heappop(links);start=max(release,free);finish=start+duration
            heapq.heappush(links,(finish,lane));ends.append(finish)
            messages.append(dict(order_id=o.order_id,first_agent=a,second_agent=b,ready=release,start=start,finish=finish,lane=lane,
                hop_work=duration,spent_before_cutoff=max(0.,min(finish,horizon)-min(start,horizon))))
        jobs.append((max(ends),int(o.order_id),release,len(members)))
    finishes={}
    for release,oid,production_end,members in sorted(jobs):
        if members==1:finish=release;start=release;lane=-1;work=0
        else:
            work=members-1
            free,lane=heapq.heappop(coordinators_heap);start=max(release,free);finish=start+work
            heapq.heappush(coordinators_heap,(finish,lane))
        finishes[oid]=finish
        sessions.append(dict(order_id=oid,production_end=production_end,ready=release,start=start,finish=finish,coordinator=lane,
            synchronization_work=work,spent_before_cutoff=max(0.,min(finish,horizon)-min(start,horizon))))
    for o in orders.itertuples():
        finish=finishes.get(int(o.order_id),math.nan)
        rows.append(dict(order_id=o.order_id,arrival=o.arrival_step,production_complete=o.completion_step,delivery_complete=finish,
            actually_delivered=bool(math.isfinite(finish) and finish<horizon),required_types=o.required_types))
    tasks=pd.DataFrame(rows)
    messagecols=['order_id','first_agent','second_agent','ready','start','finish','lane','hop_work','spent_before_cutoff']
    sessioncols=['order_id','production_end','ready','start','finish','coordinator','synchronization_work','spent_before_cutoff']
    messages=pd.DataFrame(messages,columns=messagecols);sessions=pd.DataFrame(sessions,columns=sessioncols)
    coordination_cost=tick_cost*(messages.spent_before_cutoff.sum()+sessions.spent_before_cutoff.sum())
    return tasks,messages,sessions,float(coordination_cost)
