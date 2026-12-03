"""Exploratory fixed-graph role-placement experiment; all layouts retained."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import contextlib
import copy
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import time
import traceback
from unittest.mock import patch

import networkx as nx
import numpy as np
import pandas as pd

from example.natural_validation import run as prior
from example.natural_validation.common import save_json,sha256
from example.role_layout_validation.layout import construct

REPO=prior.REPO


def workload(seed,profile,population,steps,share):
    """Common exogenous draws; exact predeclared cooperation counts."""
    assert profile=='uniform'
    rng=random.Random(800000+seed);total=4016
    priorities=[rng.random() for _ in range(total)]
    cooperative=set(sorted(range(total),key=lambda i:priorities[i])[:round(share*total)])
    catalog=[]
    for i in range(total):
        types=['AB','AC','BC','ABC'] if i in cooperative else ['A','B','C']
        kind=types[int(rng.random()*len(types))]
        lo,hi={1:(100,300),2:(400,800),3:(1600,3200)}[len(kind)]
        catalog.append([kind,rng.uniform(lo,hi),rng.randint(20,50),rng.randint(1,3),rng.randrange(population)])
    return [catalog[t*total//steps:(t+1)*total//steps] for t in range(steps)]


def catalog_hash(tasks):
    return hashlib.sha256(json.dumps([task for day in tasks for task in day]).encode()).hexdigest()


def physical_run_one(seed,condition,steps,output):
    import torch
    from example.cloudManufacturing_network import env as original_env
    from example.cloudManufacturing_network.orderAgent import OrderAgent
    from example.natural_validation.repaired import AuditedService,LifecycleRepairedNetwork
    torch.set_num_threads(1)
    run_id=f"seed-{seed}_mix-{condition['cooperation_share']}_layout-{condition['role_layout']}"
    directory=Path(output)/run_id;directory.mkdir(parents=True,exist_ok=False)
    previous=Path.cwd();started=time.monotonic()
    try:
        os.chdir(directory)
        with (directory/'simulation.log').open('w') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
            policy=prior.load_policy()
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
            graph,roles,layout_stats=construct(seed,condition['role_layout'])
            role_iter=iter(roles)
            original_type_draw=original_env.generate_service_type
            def controlled_type():
                original_type_draw()
                return next(role_iter)
            tasks=workload(seed,condition['arrival_profile'],100,steps,condition['cooperation_share'])
            energy_rng=random.Random(300000+seed)
            class StableService(AuditedService):
                def __hash__(self):return int(self.unique_id)
            class StableOrder(OrderAgent):
                def __hash__(self):return int(self.unique_id)
            with patch.object(original_env,'generate_service_type',controlled_type), \
                 patch.object(original_env,'ServiceAgent',StableService), \
                 patch.object(original_env,'OrderAgent',StableOrder), \
                 patch.object(original_env,'all_orders_list',lambda *args:copy.deepcopy(tasks)), \
                 patch.object(original_env,'generate_energy',lambda:energy_rng.uniform(100,200)*condition['resource_scale']), \
                 patch.object(original_env.nx,'erdos_renyi_graph',lambda **kwargs:graph.copy()):
                model=LifecycleRepairedNetwork(num_nodes=100,avg_node_degree=condition['degree'],
                    ratio_low=0,ratio_medium=0,ratio_imitate=0,is_training=True,
                    reset_random=True,episode_length=steps,network_type='ER')
                model.is_training=False;model.trainer=prior.PolicyDriver(policy)
                model.random.seed(seed);model.audit_run_id=run_id
                initial_ids={str(a.unique_id) for a in model.all_agents}
                assert all(a.service_type==roles[a.pos] for a in model.all_agents)
                save_json(directory/'role_layout.json',layout_stats)
                save_json(directory/'exogenous.json',dict(seed=seed,condition=condition,
                    tasks_sha256=hashlib.sha256(json.dumps(tasks).encode()).hexdigest(),
                    catalog_sha256=catalog_hash(tasks),arrival_counts=list(map(len,tasks)),
                    graph_edges=sorted(map(sorted,graph.edges())),
                    initial_services=[dict(id=a.unique_id,kind=a.service_type,energy=a.energy,node=a.pos)
                                      for a in model.all_agents]))
                # Fixed stocks prevent attrition without changing bankruptcy rules.
                for _ in range(steps):
                    model.step()
                    if {str(a.unique_id) for a in model.all_agents}!=initial_ids or any(a.done for a in model.all_agents):
                        raise RuntimeError('Closed-cohort technical invariant failed; retain and report this run')
                row=prior.extract(model,run_id,seed,condition,steps,directory)
                np.testing.assert_allclose(row['current_booked_revenue'],row['booked_revenue'],rtol=1e-12)
                np.testing.assert_allclose(row['current_booked_cost'],row['booked_cost'],rtol=1e-12)
                row.update(closed_cohort=True,initial_provider_count=len(initial_ids),
                    ever_provider_count=sum(len(group) for cls,group in model.agents_.items() if issubclass(cls,StableService)),
                    catalog_sha256=catalog_hash(tasks),minimum_final_energy=min(a.energy for a in model.all_agents))
                assert row['ever_provider_count']==row['initial_provider_count']==100
                assert row['arrival_count']==sum(map(len,tasks))
            row.update(cross_role_edge_fraction=layout_stats['cross_role_edge_fraction'])
            row['elapsed_seconds']=time.monotonic()-started
            save_json(directory/'run.json',row)
        import gzip
        with gzip.open(directory/'simulation.log.gz','wt',encoding='ascii') as stream:
            stream.write((directory/'simulation.log').read_text().encode('ascii','backslashreplace').decode())
        (directory/'simulation.log').unlink()
        return row
    except Exception:
        save_json(directory/'failure.json',dict(run_id=run_id,traceback=traceback.format_exc()))
        raise
    finally:os.chdir(previous)


def run_one(seed,condition,steps,output):
    from example.candidate_budget_validation import run as candidate
    with patch.object(candidate,'BASE_RUN_ONE',physical_run_one):
        return candidate.run_one(seed,condition,steps,output)


def implementation_hashes():
    paths=list(Path(__file__).parent.glob('*'))
    for folder in ['cohort_validation','natural_validation','candidate_budget_validation']:
        paths+=list((REPO/'example'/folder).glob('*.py'))
    return {str(p.relative_to(REPO)):sha256(p) for p in paths if p.is_file()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--mode',choices=['smoke','run'],default='run');parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();config=json.loads(args.config.read_text());out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    inventory=prior.source_inventory();impl=implementation_hashes()
    save_json(out/'frozen_config.json',config)
    manifest=dict(status='running',mode=args.mode,created_utc=datetime.now(timezone.utc).isoformat(),
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
        config_sha256=sha256(args.config),source_hashes=inventory,implementation_hashes=impl,
        interpretation='Exploratory cooperation-demand and role-placement simulation with an external score-blind final-delivery stage',
        unchanged='Public Ui, gamma, six bins, VE, checkpoint, action/constraint formulas',
        scenario_changes='Same200-edge graphs and34A33B33C roles; cooperation shares0.1/0.4/0.7;4016 uniform arrivals; external post-production communication and synchronization resources; no delivery feedback to provider policy',
        inherited_runtime_repairs='Same audited lifecycle guards, stable identity hashing and reset isolation as v1')
    save_json(out/'manifest.json',manifest)
    seeds=config['smoke_seeds'] if args.mode=='smoke' else config['seeds']
    conditions=[config['conditions'][0],config['conditions'][-1]] if args.mode=='smoke' else config['conditions']
    jobs=[(s,c,config['steps'],str(out)) for s in seeds for c in conditions];rows=[];failures=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending={pool.submit(run_one,*job):job for job in jobs}
        for future in as_completed(pending):
            job=pending[future]
            try:
                row=future.result();rows.append(row)
                pd.DataFrame(rows).sort_values('run_id').to_csv(out/'runs.csv',index=False)
                print(f"Completed {len(rows)}/{len(jobs)}: {row['run_id']} ({row['elapsed_seconds']:.1f}s)",flush=True)
            except Exception:
                failures.append(dict(seed=job[0],condition=job[1],traceback=traceback.format_exc()))
                print(f"FAILED seed={job[0]} condition={job[1]}",flush=True)
            save_json(out/'failures.json',failures)
    assert prior.source_inventory()==inventory
    assert implementation_hashes()==impl
    if rows:
        data=pd.DataFrame(rows)
        assert data.arrival_count.nunique()==1
        assert data.groupby(['seed','cooperation_share']).catalog_sha256.nunique().eq(1).all()
    manifest.update(status='complete' if len(rows)==len(jobs) and not failures else 'failed',
        expected_runs=len(jobs),completed_runs=len(rows),failure_count=len(failures),source_files_unchanged=True)
    save_json(out/'manifest.json',manifest)
    if failures:raise SystemExit(1)


if __name__=='__main__':main()
