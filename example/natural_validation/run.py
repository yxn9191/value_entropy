"""Frozen factorial design using actual original-policy service lifecycles."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import contextlib
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import subprocess
import sys
import time
import traceback
from unittest.mock import patch

import networkx as nx
import numpy as np
import pandas as pd

from .common import save_json, sha256

REPO = Path(__file__).resolve().parents[2]
CHECKPOINT = 'example/cloudManufacturing_network/rl/phase/ckpts/checkpoint_000100/policies/a'
WEIGHTS = 'example/cloudManufacturing_network/rl/phase/ckpts/torch.weights.global-step-30000'


def workload(seed, demand, population, steps):
    """Exogenous task stream: neither scores nor model metrics are accessible."""
    from example.cloudManufacturing_network.generateOrders import fitting_dist
    rng = random.Random(100000 + seed)
    daily = []
    types = ['A', 'B', 'C', 'AB', 'AC', 'BC', 'ABC']
    for t in range(steps):
        # A common maximum stream makes low-demand tasks a prefix each day.
        candidates = []
        count = int(0.5 * int(fitting_dist(((t + 1) % 150) * 3)))
        for _ in range(count):
            kind = rng.choices(types, weights=[.2, .2, .2, .1, .1, .1, .1])[0]
            bounds = {1: (100, 300), 2: (400, 800), 3: (1600, 3200)}[len(kind)]
            candidates.append([kind, rng.uniform(*bounds), rng.randint(20, 50),
                               rng.randint(1, 3), rng.randrange(population)])
        daily.append(candidates[:int(demand * int(fitting_dist(((t + 1) % 150) * 3)))])
    return daily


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


def source_inventory():
    paths = []
    for folder in ['base', 'algorithm', 'example/cloudManufacturing_network']:
        paths.extend((REPO / folder).rglob('*.py'))
    paths += [REPO / CHECKPOINT / 'policy_state.pkl', REPO / WEIGHTS,
              REPO / 'example/utility_niche_validation/evaluators.py',
              REPO / 'catfish.csv', REPO / 'matthew.csv', REPO / 'involution.csv']
    return {str(p.relative_to(REPO)): sha256(p) for p in paths}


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
    mean = agents.U_i.mean()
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


def run_one(seed, condition, steps, output):
    import torch
    from example.cloudManufacturing_network import env as original_env
    from example.cloudManufacturing_network.orderAgent import OrderAgent
    from .repaired import AuditedService, LifecycleRepairedNetwork
    torch.set_num_threads(1)
    run_id = f"seed-{seed}_d-{condition['degree']}_q-{condition['demand']}_r-{condition['resource_scale']}"
    directory = Path(output) / run_id
    directory.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    previous=Path.cwd()
    try:
        os.chdir(directory)
        with (directory / 'simulation.log').open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            policy = load_policy()
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            graph = nx.erdos_renyi_graph(100, condition['degree']/100, seed=200000+seed)
            tasks = workload(seed, condition['demand'], 100, steps)
            energy_rng = random.Random(300000+seed)
            # Stable identity hashing removes address-dependent set iteration.
            # It preserves the original matching rules, with an explicit stable tie order.
            class StableService(AuditedService):
                def __hash__(self): return int(self.unique_id)
            class StableOrder(OrderAgent):
                def __hash__(self): return int(self.unique_id)
            energy = lambda: energy_rng.uniform(100,200)*condition['resource_scale']
            with patch.object(original_env,'ServiceAgent',StableService), \
                 patch.object(original_env,'OrderAgent',StableOrder), \
                 patch.object(original_env,'all_orders_list',lambda *args: copy.deepcopy(tasks)), \
                 patch.object(original_env,'generate_energy',energy), \
                 patch.object(original_env.nx,'erdos_renyi_graph',lambda **kwargs: graph.copy()):
                # Avoid the legacy reset's duplicate initial arrival batch. No
                # training step occurs; inference is enabled before the first step.
                model = LifecycleRepairedNetwork(num_nodes=100,avg_node_degree=condition['degree'],
                    ratio_low=0,ratio_medium=0,ratio_imitate=0, is_training=True,
                    reset_random=True, episode_length=steps, network_type='ER')
                model.is_training=False; model.trainer=PolicyDriver(policy)
                model.random.seed(seed); model.audit_run_id=run_id
                save_json(directory/'exogenous.json',dict(seed=seed,condition=condition,
                    tasks_sha256=hashlib.sha256(json.dumps(tasks).encode()).hexdigest(),
                    graph_edges=sorted(map(sorted,graph.edges())),
                    initial_services=[dict(id=a.unique_id,kind=a.service_type,energy=a.energy,node=a.pos)
                                      for a in model.all_agents]))
                for _ in range(steps): model.step()
                row=extract(model,run_id,seed,condition,steps,directory)
            row['elapsed_seconds']=time.monotonic()-started
            save_json(directory/'run.json',row)
        # Preserve an ASCII-escaped copy of unchanged original stdout.
        log_path=directory/'simulation.log'
        import gzip
        with gzip.open(directory/'simulation.log.gz','wt',encoding='ascii') as stream:
            stream.write(log_path.read_text().encode('ascii','backslashreplace').decode())
        log_path.unlink()
        return row
    except Exception:
        save_json(directory/'failure.json',dict(run_id=run_id,traceback=traceback.format_exc()))
        raise
    finally:
        os.chdir(previous)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--mode',choices=['smoke','run'],default='run')
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args(); config=json.loads(args.config.read_text())
    output=args.output.resolve(); output.mkdir(parents=True,exist_ok=False)
    inventory=source_inventory()
    save_json(output/'frozen_config.json',config)
    manifest=dict(status='running',mode=args.mode,created_utc=datetime.now(timezone.utc).isoformat(),
        config_sha256=sha256(args.config),source_hashes=inventory,
        implementation_hashes={p.name:sha256(p) for p in Path(__file__).parent.glob('*.py')},
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
        policy_changed=False,agent_decision_formula_changed=False,
        explicit_runtime_fixes=['Previously authorized stale-action and in-flight-contract guards',
            'Task price follows its actual type', 'Independent seeded exogenous streams',
            'Stable unique-ID hashing for candidate set tie order', 'No duplicate reset arrivals'],
        interpretation='New natural-dynamics scenario, not an untouched original reproduction',
        all_planned_conditions_retained=True)
    save_json(output/'manifest.json',manifest)
    if args.mode=='smoke':
        seeds=config['smoke_seeds'];conditions=[config['conditions'][0],config['conditions'][-1]]
    else: seeds=config['seeds'];conditions=config['conditions']
    jobs=[(s,c,config['steps'],str(output)) for s in seeds for c in conditions]
    rows=[]; failures=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending={pool.submit(run_one,*job):job for job in jobs}
        for future in as_completed(pending):
            job=pending[future]
            try:
                row=future.result();rows.append(row)
                pd.DataFrame(rows).sort_values(['seed','degree','demand','resource_scale']).to_csv(output/'runs.csv',index=False)
                print(f"Completed {len(rows)}/{len(jobs)}: {row['run_id']} ({row['elapsed_seconds']:.1f}s)",flush=True)
            except Exception:
                failures.append(dict(seed=job[0],condition=job[1],traceback=traceback.format_exc()))
                print(f"FAILED seed={job[0]} condition={job[1]}",flush=True)
            save_json(output/'failures.json',failures)
    assert source_inventory()==inventory, 'Original implementation or checkpoint changed'
    manifest.update(status='complete' if len(rows)==len(jobs) and not failures else 'failed',
        expected_runs=len(jobs),completed_runs=len(rows),failure_count=len(failures),source_files_unchanged=True)
    save_json(output/'manifest.json',manifest)
    if failures: raise SystemExit(1)


if __name__=='__main__': main()
