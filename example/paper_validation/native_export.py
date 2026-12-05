"""Frozen inference driver and unchanged native-order export adapters."""
import json,pickle
from pathlib import Path
import numpy as np
import pandas as pd
REPO=Path(__file__).resolve().parents[2]
CHECKPOINT='example/cloudManufacturing_network/rl/phase/ckpts/checkpoint_000100/policies/a'
WEIGHTS='example/cloudManufacturing_network/rl/phase/ckpts/torch.weights.global-step-30000'

class PolicyDriver:
    """Original RLlib inference path and checkpoint; no training."""
    def __init__(self, policy):
        from types import SimpleNamespace
        from ray.rllib.models import ModelCatalog
        from ray.rllib.utils.filter import NoFilter
        self.policy, self.config = policy, policy.config
        if self.config.get('observation_filter') != 'NoFilter':
            raise ValueError('Unrestored observation filter')
        space = getattr(policy.observation_space, 'original_space', policy.observation_space)
        preprocessor = ModelCatalog.get_preprocessor_for_space(space, self.config['model'])
        local = SimpleNamespace(preprocessors={'a': preprocessor}, filters={'a': NoFilter()})
        self.workers = SimpleNamespace(local_worker=lambda: local)

    def get_policy(self, policy_id):
        return self.policy if policy_id == 'a' else None

    def compute_single_action(self, observation, policy_id='a', full_fetch=False):
        from ray.rllib.algorithms.algorithm import Algorithm
        return Algorithm.compute_single_action(self, observation, policy_id=policy_id, full_fetch=full_fetch)



def load_policy():
    import example.cloudManufacturing_network.rl.policy_model  # noqa
    from ray.rllib.policy.policy import Policy
    policy = Policy.from_checkpoint(str(REPO / CHECKPOINT))
    with (REPO / WEIGHTS).open('rb') as stream:
        policy.set_weights(pickle.load(stream)['a'])
    return policy



def extract(model, run_id, seed, condition, steps, directory):
    from base.utils.env_reward import get_self_utility, H_t, H_b, get_vge
    from example.cloudManufacturing_network.orderAgent import OrderAgent
    retained = [a for group in model.agents_.values() for a in group]
    orders = [a for a in retained if isinstance(a, OrderAgent)]
    events = pd.DataFrame(model.lifecycle_events)
    completed = {str(r.order_id): int(r.step) for r in events.itertuples() if r.event == 'completion'}
    matches = {str(r.order_id): int(r.step) for r in events.itertuples() if r.event == 'match'}
    records = []
    for order in orders:
        oid = str(order.unique_id)
        records.append(dict(run_id=run_id, order_id=oid, arrival_step=order.time_start,
            match_step=matches.get(oid), completion_step=completed.get(oid),
            required_types=order.order_type, assigned_providers=json.dumps(list(order.services)),
            fulfilled_provider_count=len(model._completed_services.get(oid, set())),
            bonus=order.bonus, processing_cost=order.cost))
        if oid in completed:
            assert order.process_times == len(order.order_type)
            assert completed[oid] >= order.time_start
            assert oid in matches
    tasks = pd.DataFrame(records)
    assert len(tasks) == sum(map(len, model.all_orders_list[:steps]))
    assert not tasks.duplicated('order_id').any()
    done = tasks.completion_step.notna() & tasks.completion_step.le(steps)
    ledger = pd.DataFrame(model.operating_cost_events)
    revenues = pd.DataFrame(model.realized_revenues)
    flows = []
    order_lookup = {str(o.unique_id):o for o in orders}
    components = {(int(r['step']),str(r['agent_id'])):r for r in model.booked_components}
    starts = {(int(r.step),str(r.agent_id)):str(r.order_id) for r in events.itertuples()
              if r.event=='service_start'}
    for t, agents in model.agent_matrix.items():
        for aid, (reward, cost) in agents.items():
            oid=starts.get((int(t),str(aid)))
            component=components[(int(t),str(aid))]
            np.testing.assert_allclose([reward,cost],[component['reward'],component['cost']],rtol=1e-12)
            processing,movement=component['processing'],component['movement']
            if reward:
                assert oid is not None
                order=order_lookup[oid]
                assert np.isclose(reward,order.bonus/len(order.services))
            daily=cost-processing-movement
            assert daily>=-1e-8
            flows.append(dict(run_id=run_id, step=int(t), agent_id=aid,
                              order_id=oid,booked_reward=reward, booked_cost=cost,
                              booked_processing=processing,booked_movement=movement,booked_operating=daily))
    flows = pd.DataFrame(flows)
    utilities = []
    for agent in model.all_agents:
        ui = get_self_utility(model.agent_matrix, agent.unique_id, steps, gamma=1)
        utilities.append(dict(run_id=run_id, agent_id=str(agent.unique_id), U_i=ui,
            service_type=agent.service_type, energy=agent.energy, node=agent.pos,
            booked_reward=flows.loc[flows.agent_id.eq(str(agent.unique_id)), 'booked_reward'].sum(),
            booked_cost=flows.loc[flows.agent_id.eq(str(agent.unique_id)), 'booked_cost'].sum()))
    agents = pd.DataFrame(utilities)
    current=flows.loc[flows.agent_id.isin(agents.agent_id)]
    p = agents.U_i.sum()
    mean = sum(agents.U_i.tolist()) / len(agents)
    niches = np.bincount(np.searchsorted([-1, 0, 1, 2, 3], agents.U_i.to_numpy() / mean,
                                         side='right'), minlength=6).tolist() if mean != 0 else [0]*6
    h, hb, ve = H_t(niches), H_b(sum(niches)), get_vge(niches)
    assert np.isclose(model.datacollector.model_vars['ht'][-1], h)
    assert np.isclose(model.datacollector.model_vars['sys_utility'][-1], p * ve)
    assert np.isclose(agents.U_i.sum(), (agents.booked_reward.sum()-agents.booked_cost.sum())/steps)
    tasks.to_csv(directory / 'orders.csv.gz', index=False)
    agents.to_csv(directory / 'agents.csv', index=False)
    flows.to_csv(directory / 'bookings.csv.gz', index=False)
    for frame, name in [(events, 'lifecycle_events'), (ledger, 'operating_cost_events'), (revenues, 'realized_revenues')]:
        frame.to_csv(directory / (name + '.csv.gz'), index=False)
    count = int(done.sum())
    return dict(run_id=run_id, seed=seed, **condition, steps=steps, population=len(agents),
        arrival_count=len(tasks), matched_count=int(tasks.match_step.notna().sum()), completed_count=count,
        TCR=count/len(tasks) if len(tasks) else np.nan,
        ACT=float((tasks.loc[done, 'completion_step']-tasks.loc[done, 'arrival_step']).mean()),
        UTC=ledger.amount.sum()/count if count else np.nan,
        P=p, H=h, H_best=hb, VE=ve, Ours=p*ve, niche_counts=json.dumps(niches),
        realized_revenue=revenues.amount.sum() if len(revenues) else 0.,
        booked_revenue=flows.booked_reward.sum(), booked_cost=flows.booked_cost.sum(),
        current_booked_revenue=current.booked_reward.sum(),current_booked_cost=current.booked_cost.sum(),
        current_booked_processing=current.booked_processing.sum(),
        current_booked_movement=current.booked_movement.sum(),current_booked_operating=current.booked_operating.sum(),
        processing_cost=ledger.loc[ledger.category.eq('processing'), 'amount'].sum(),
        movement_cost=ledger.loc[ledger.category.eq('movement'), 'amount'].sum(),
        operating_cost=ledger.loc[ledger.category.str.startswith('operating'), 'amount'].sum(),
        total_operating_cost=ledger.amount.sum(),
        actual_average_degree=sum(d for _,d in model.G.degree())/len(model.G))



def memoized_utility(original):
    state=[None,None,{}]
    def compute(matrix,agent_id,t,gamma=1):
        if (id(matrix),t)!=(state[0],state[1]):state[:]=[id(matrix),t,{}]
        raw=matrix.get(str(t),{}).get(str(agent_id))
        key=(str(agent_id),gamma,tuple(raw) if raw is not None else None)
        if key not in state[2]:state[2][key]=original(matrix,agent_id,t,gamma=gamma)
        return state[2][key]
    return compute



def coverage(model,steps):
    contracts=pd.DataFrame(model.uniform_contracts);costs=pd.DataFrame(model.operating_cost_events);checks=[]
    for a in model.all_agents:
        c=contracts[contracts.agent_id.astype(int).eq(a.unique_id)] if len(contracts) else contracts;busy=np.zeros(steps,int);future=0
        for r in c.itertuples():
            busy[max(0,r.start):min(steps,r.end)]+=1;future+=max(0,r.end-max(steps,r.start));np.testing.assert_allclose(r.forecast_operating,(r.end-r.start)*10)
        idle=costs[costs.agent_id.astype(int).eq(a.unique_id)&costs.category.eq('operating_idle')];assert not idle.step.duplicated().any()
        covered=busy.copy()
        for t in idle.step:covered[int(t)]+=1
        np.testing.assert_array_equal(covered,np.ones(steps,int));booked=sum(r['operating'] for r in model.booked_components if int(r['agent_id'])==a.unique_id);np.testing.assert_allclose(booked,(steps+future)*10,atol=1e-8)
        checks.append(dict(agent_id=a.unique_id,elapsed_days=steps,busy_days=int(busy.sum()),idle_days=len(idle),future_forecast_days=future,all_days_covered_once=True))
    return contracts,pd.DataFrame(checks)
