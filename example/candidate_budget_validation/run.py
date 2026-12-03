"""Unique-order budget variant; original agent policy and utility are retained."""
from contextlib import ExitStack
from collections import Counter
import json
from pathlib import Path
import os
from unittest.mock import patch

import networkx as nx
import pandas as pd

from example.cohort_validation import run as cohort
from example.cohort_validation.candidate_budget_audit import load_native_and_order_counter
from example.natural_validation.common import save_json,sha256

REPO=cohort.REPO
BASE_RUN_ONE=cohort.run_one


def memoized_utility(original):
    state=[None,None,{}]
    def compute(matrix,agent_id,t,gamma=1):
        if (id(matrix),t)!=(state[0],state[1]):state[:]=[id(matrix),t,{}]
        raw=matrix.get(str(t),{}).get(str(agent_id))
        key=(str(agent_id),gamma,tuple(raw) if raw is not None else None)
        if key not in state[2]:state[2][key]=original(matrix,agent_id,t,gamma=gamma)
        return state[2][key]
    return compute


def implementation_hashes():
    paths=list(Path(__file__).parent.glob('*'))
    for folder in ['cohort_validation','natural_validation']:
        paths+=list((REPO/'example'/folder).glob('*.py'))
    return {str(p.relative_to(REPO)):sha256(p) for p in paths if p.is_file()}


def run_one(seed,condition,steps,output):
    from example.natural_validation import repaired
    from example.cloudManufacturing_network import env as original_env
    native,orders,_=load_native_and_order_counter(REPO/'example/cloudManufacturing_network/env.py')
    mode=os.environ.get('VE_CANDIDATE_BUDGET_MODE',condition['budget_mode'])
    use_cache=os.environ.get('VE_DISABLE_UTILITY_CACHE','0')!='1'
    assert mode in ['unique_orders','legacy_pairs']
    created=[]
    class OrderBudgetNetwork(repaired.LifecycleRepairedNetwork):
        def __init__(self,*args,**kwargs):
            self.candidate_budget_log=[]
            super().__init__(*args,**kwargs);created.append(self)

        def distance(self,agent_pos,order_pos):
            if not hasattr(self,'_static_distances'):
                self._static_distances=dict(nx.all_pairs_shortest_path_length(self.G))
                self._initial_edges=sorted(sorted(edge) for edge in self.G.edges())
            return self._static_distances.get(agent_pos,{}).get(order_pos,-1)

        def matching_service_order(self):
            old_t,old_w=native(self);new_t,new_w=orders(self)
            selected=(new_t,new_w) if mode=='unique_orders' else (old_t,old_w)
            assert len(selected[0])<=self.M and len(selected[1])<=self.N
            self.candidate_budget_log.append(dict(step=self.schedule.steps,mode=mode,
                native_candidate_orders=len(old_t),unique_counter_orders=len(new_t),
                native_candidate_workers=len(old_w),unique_counter_workers=len(new_w),
                selected_candidate_orders=len(selected[0]),selected_candidate_workers=len(selected[1]),
                selected_role_counts=json.dumps(Counter(a.service_type for a in selected[1]),sort_keys=True),
                type_covered_orders=sum(set(o.order_type).issubset({a.service_type for a in selected[1]}) for o in selected[0])))
            return selected

    with ExitStack() as stack:
        stack.enter_context(patch.object(repaired,'LifecycleRepairedNetwork',OrderBudgetNetwork))
        if use_cache:
            stack.enter_context(patch.object(original_env,'get_self_utility',memoized_utility(original_env.get_self_utility)))
        row=BASE_RUN_ONE(seed,condition,steps,output)
    assert len(created)==1
    model=created[0]
    assert sorted(sorted(edge) for edge in model.G.edges())==model._initial_edges
    folder=Path(output)/row['run_id'];pool=pd.DataFrame(model.candidate_budget_log)
    assert len(pool)==steps
    pool.to_csv(folder/'candidate_pool.csv',index=False)
    row.update(platform_budget_mode=mode,utility_cache_enabled=use_cache,
        mean_native_candidate_orders=pool.native_candidate_orders.mean(),
        mean_unique_candidate_orders=pool.unique_counter_orders.mean(),
        maximum_selected_orders=int(pool.selected_candidate_orders.max()))
    save_json(folder/'run.json',row)
    return row


def main():
    original_save=cohort.save_json
    def record(path,value):
        if Path(path).name=='manifest.json':
            value=dict(value,platform_change='Only k and its bound count distinct orders once, not eligible pairs',
                unchanged='Original Ui, six bins, VE, trained policy, agent actions, simplified constraints, worker-cap selection',
                no_new_provider_sampler=True,budget_mode_override=os.environ.get('VE_CANDIDATE_BUDGET_MODE','none'),
                utility_cache_disabled=os.environ.get('VE_DISABLE_UTILITY_CACHE','0')=='1',
                performance_cache='Static integer distances; exact repeated utility evaluations memoized; technical equivalence required')
        return original_save(path,value)
    with patch.object(cohort,'run_one',run_one),patch.object(cohort,'implementation_hashes',implementation_hashes),patch.object(cohort,'save_json',record):
        cohort.main()


if __name__=='__main__':main()
