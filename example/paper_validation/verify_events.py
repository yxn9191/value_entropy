"""Independent reconstruction of actual costs, CPU work and fulfillment labels."""
import json,math
from pathlib import Path
import networkx as nx
import numpy as np
import pandas as pd
from .common import sha256


def verify_case(folder,row,cfg):
    folder=Path(folder);ex=json.loads((folder/'exogenous.json').read_text());snap=pd.read_csv(folder/'calibration_agents.csv',float_precision='round_trip');prefix=pd.read_csv(folder/'calibration_bookings.csv.gz',float_precision='round_trip');books=pd.read_csv(folder/'bookings.csv.gz',float_precision='round_trip');cash=pd.read_csv(folder/'operating_cost_events.csv.gz');revenue=pd.read_csv(folder/'realized_revenues.csv.gz');orders=pd.read_csv(folder/'orders.csv.gz');events=pd.read_csv(folder/'lifecycle_events.csv.gz');processing=pd.read_csv(folder/'processing_records.csv');parents=pd.read_csv(folder/'parents.csv');cal_end=cfg['calibration_ticks'];steps=row.steps;agents=pd.read_csv(folder/'agents.csv',float_precision='round_trip');distance=dict(nx.all_pairs_shortest_path_length(nx.Graph(ex['graph_edges'])));node=dict(zip(snap.agent_id,snap.node));equipment=dict(zip(snap.agent_id,snap.equipment));by=prefix.groupby('agent_id')[['booked_reward','booked_cost']].sum();ui=(by.booked_reward-by.booked_cost)/cal_end;np.testing.assert_allclose(snap.U_i,snap.agent_id.map(ui),rtol=1e-12,atol=1e-12)
    cols=list(prefix);pd.testing.assert_frame_equal(prefix[prefix.step.lt(cal_end)].sort_values(['step','agent_id']).reset_index(drop=True),books.loc[books.step.lt(cal_end),cols].sort_values(['step','agent_id']).reset_index(drop=True),check_exact=True)
    mean=sum(snap.U_i.tolist())/len(snap);expected_bins=np.searchsorted(cfg['relative_grid_edges'],snap.U_i/mean,side='right');np.testing.assert_array_equal(snap.directory_id,expected_bins);assert mean>0
    # All calibration contracts have actually completed or expired before freeze.
    early=cash[cash.step.lt(cal_end)];earned=revenue[revenue.step.lt(cal_end)].amount.sum();np.testing.assert_allclose(sum(snap.U_i)*cal_end,earned-early.amount.sum(),rtol=1e-12,atol=1e-8)
    actual=events[events.event.eq('service_completion')].set_index(['order_id','agent_id']).step;completion=events[events.event.eq('completion')].set_index('order_id').step;paid=revenue.groupby('order_id').amount.sum();indexed_orders=orders.set_index('order_id');positive=books[books.booked_reward.gt(0)].set_index(['order_id','agent_id']);assert len(processing)==len(positive)==len(actual);assert set(paid.index)==set(completion.index)
    sites={};cal_by={}
    for q in ex['calibration_catalog']:cal_by.setdefault(q['arrival'],[]).append(q)
    for t,g in orders[orders.arrival_step.lt(cal_end)].groupby('arrival_step'):
        desc=cal_by[int(t)];ordered=g.sort_values('order_id');assert len(desc)==len(ordered)
        for order,q in zip(ordered.itertuples(),desc):assert order.required_types==q['kind'];sites[int(order.order_id)]=q['node']
    if not row.calibration_only:
        pe0=pd.read_csv(folder/'parent_events.csv.gz');catalog0={q['parent_id']:q for q in ex['future_catalog']}
        for release in pe0[pe0.event.eq('native_order_release')].itertuples():sites[int(release.order_id)]=catalog0[int(release.parent_id)]['node']
    for r in processing.itertuples():
        assert r.arrival==r.accepted+distance[node[r.agent_id]][sites[int(r.order_id)]]
        assert r.duration==math.ceil(r.work/equipment[r.agent_id])
        # Original providers remain at fixed home nodes; the actual order site is
        # reconstructed from its calibration descriptor or parent release event.
        assert actual.loc[(r.order_id,r.agent_id)]==r.finish==r.arrival+r.duration
        b=positive.loc[(r.order_id,r.agent_id)];np.testing.assert_allclose([b.booked_processing,b.booked_operating],[cfg['processing_fee'],(r.finish-r.accepted)*10],atol=1e-9)
        np.testing.assert_allclose(b.booked_movement,(r.arrival-r.accepted)*30,atol=1e-9);np.testing.assert_allclose(paid.loc[r.order_id],indexed_orders.loc[r.order_id,'bonus'],atol=1e-9)
    net=revenue.groupby('agent_id').amount.sum().sub(cash.groupby('agent_id').amount.sum(),fill_value=0)/steps;np.testing.assert_allclose(agents.U_i,agents.agent_id.map(net),rtol=1e-12,atol=1e-10);assert pd.read_csv(folder/'coverage_checks.csv').all_days_covered_once.all()
    result=dict(run_id=row.run_id,calibration_utility_reproduced=True,calibration_cash_realized=True,original_model_utility_cash_identity=True,all_component_prices_and_processing_verified=True)
    if not row.calibration_only:
        jobs=pd.read_csv(folder/'broker_jobs.csv.gz');ops=pd.read_json(folder/'broker_operations.jsonl.gz',lines=True);slices=pd.read_csv(folder/'broker_execution.csv.gz');pe=pd.read_csv(folder/'parent_events.csv.gz');assert not jobs.job_id.duplicated().any();np.testing.assert_allclose(slices.groupby('step').units.sum().max()<=cfg['broker_operations_per_tick']*row.resource_class+1e-9,True);np.testing.assert_allclose(slices.units.sum(),row.broker_units,atol=1e-8);np.testing.assert_allclose(ops.units.sum(),row.broker_units,atol=1e-8)
        for j in jobs.itertuples():
            selected=slices[slices.job_id.eq(j.job_id)];np.testing.assert_allclose(selected.units.sum(),j.required_units,atol=1e-9)
            if len(selected):assert selected.step.min()>=j.started_at and selected.step.max()==j.finished_at
        for o in ops[ops.operation.eq('compare')].itertuples():assert o.left_precedes==(tuple(o.left_key)<=tuple(o.right_key))
        # Replay ingress capacity from accepted query lifetimes, not from outcome labels.
        ingress=pd.read_json(folder/'broker_queue_events.jsonl.gz',lines=True)
        query_jobs=jobs[jobs.kind.eq('query')].set_index('job_id')
        pending=[];rejected=[]
        for event in ingress.to_dict('records'):
            if not (event['event']=='buffer_rejection' or (event['event']=='queued' and event.get('kind')=='query')):continue
            t=int(event['queued_at']);pending=[q for q in pending if query_jobs.loc[q,'finished_at']>=t]
            if event['event']=='buffer_rejection':
                assert len(pending)==cfg['query_capacity']==int(event['query_occupancy'])
                rejected.append((int(event['parent_id']),t))
            else:
                assert len(pending)<cfg['query_capacity'];pending.append(int(event['job_id']))
        expected=pe[pe.event.eq('buffer_rejection')]
        assert sorted(rejected)==sorted((int(r.parent_id),int(r.step)) for r in expected.itertuples())
        result['finite_query_admission_independently_replayed']=True
        jindex=jobs.set_index('job_id');releases=pe[pe.event.eq('native_order_release')].set_index('order_id');discovered=pe[pe.event.eq('discovery_complete')].set_index('query_id');catalog={r['parent_id']:r for r in ex['future_catalog']};deliveries=pe[pe.event.eq('parent_delivery')].set_index('parent_id');cancel=pe[pe.event.eq('parent_cancellation')].set_index('parent_id');assert not deliveries.index.duplicated().any() and not cancel.index.duplicated().any()
        done=[]
        for p in parents.itertuples():
            c=catalog[p.parent_id];assert p.arrival==c['arrival'] and p.deadline==c['deadline'];links=pe[pe.parent_id.eq(p.parent_id)&pe.event.eq('native_order_release')];actual_done=[]
            for release in links.itertuples():
                q=pe[pe.parent_id.eq(p.parent_id)&pe.event.eq('discovery_complete')&pe.provider_id.eq(release.provider_id)&pe.step.le(release.step)];assert len(q);last=q.sort_values('step').iloc[-1];job=jindex.loc[int(last.query_id)];assert job.finished_at==last.step<=release.step;assert int(job.selected_provider)==int(release.provider_id)
                if int(release.order_id) in completion.index:actual_done.append((int(release.order_id),int(completion.loc[int(release.order_id)])))
            timely=[(oid,t) for oid,t in actual_done if t<p.deadline]
            if timely:
                assert len(timely)==1 and p.status=='delivered' and p.parent_id in deliveries.index;oid,t=timely[0];assert t==p.completed==deliveries.loc[p.parent_id].step and t>=p.arrival;done.append(t-p.arrival)
            else:
                assert p.status=='cancelled'
                rejection=pe[pe.parent_id.eq(p.parent_id)&pe.event.eq('buffer_rejection')]
                if len(rejection):
                    assert len(rejection)==1
                    assert cancel.loc[p.parent_id].step==rejection.step.iloc[0]<p.deadline
                    assert p.arrival<=rejection.step.iloc[0]
                    assert int(rejection.query_occupancy.iloc[0])==int(rejection.query_capacity.iloc[0])==cfg['query_capacity']
                else:assert cancel.loc[p.parent_id].step==p.deadline
        D=len(done);A=len(parents);cost=cash.loc[cash.step.ge(cal_end),'amount'].sum()+slices.units.sum()*cfg['broker_cash_per_operation_unit'];values=[D/A,np.mean(done) if D else np.nan,cost/D if D else np.nan];np.testing.assert_allclose(values,[row.parent_TCR,row.parent_ACT,row.parent_UTC],rtol=1e-12,equal_nan=True);result.update(all_CPU_work_accounted=True,all_parent_chronology_reconstructed=True,actual_TCR=values[0],actual_ACT=values[1],actual_UTC=values[2])
    hashes={str(p):sha256(p) for p in folder.iterdir() if p.is_file()};return result,snap,hashes
