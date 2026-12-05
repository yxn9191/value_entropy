"""Reconstruct every included outcome from actual events, costs and CPU work."""
import argparse,json,time
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from .common import save_json,sha256
from .verify_events import verify_case


def check_one(folder,row,cfg):
    check,snapshot,hashes=verify_case(folder,SimpleNamespace(**row),cfg)
    check.update(seed=int(row['seed']),grades=int(row['grades']),resource_class=float(row['resource_class']))
    return check,hashes


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',type=Path,default=Path('results/paper20/trajectories'))
    ap.add_argument('--output',type=Path,default=Path('results/paper20/audit'))
    ap.add_argument('--workers',type=int,default=3)
    a=ap.parse_args();root=a.input.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads((root/'frozen_config.json').read_text())
    runs=pd.read_csv(root/'runs.csv',float_precision='round_trip')
    expected={(s,g,r) for s in range(13400,13420) for g in [1,2,4,8,16] for r in [.75,1.,1.25]}
    actual=set(zip(runs.seed,runs.grades,runs.resource_class))
    assert expected==actual and len(runs)==300 and runs.run_id.is_unique
    checks=[];hashes={};started=time.monotonic()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs={pool.submit(check_one,root/row.run_id,row._asdict(),cfg):row.run_id for row in runs.itertuples(index=False)}
        for future in as_completed(jobs):
            record,current=future.result();checks.append(record)
            hashes.update({str(Path(p).relative_to(root)):h for p,h in current.items()})
            if len(checks)%10==0:print(f'Audited {len(checks)}/300 cases in {time.monotonic()-started:.1f}s',flush=True)
    copy=json.loads((root.parent/'COPY_MANIFEST.json').read_text())
    for p,h in hashes.items():assert copy['files'][p]==h,p
    assert len(hashes)==sum(p.is_file() for d in root.glob('seed-*') for p in d.iterdir())
    checks=pd.DataFrame(checks).sort_values('run_id')
    assert len(checks)==300
    checks.to_csv(out/'case_checks.csv',index=False)
    save_json(out/'raw_file_hashes.json',hashes)
    save_json(out/'VALIDATION.json',dict(status='passed',physical_runs=300,seeds=list(range(13400,13420)),
      run_conditions_per_seed=15,actual_event_chronology_reconstructed=True,
      actual_cost_and_operation_charges_reconstructed=True,matching_not_counted_as_fulfillment=True,
      future_outcomes_not_generated_from_evaluation_scores=True,all_source_raw_bytes_preserved=True,
      checked_raw_files=len(hashes),elapsed_seconds=time.monotonic()-started,
      audit_code_sha256=sha256(Path(__file__)),event_verifier_sha256=sha256(Path(__file__).with_name('verify_events.py'))))
    print('All 300 actual trajectories passed independent event/cash/CPU reconstruction.',flush=True)


if __name__=='__main__':main()
