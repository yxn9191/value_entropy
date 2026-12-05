"""Re-run the frozen physical scenario; offline evaluators are never imported."""
import argparse,json
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import pandas as pd
from .common import save_json,sha256
from .simulation import run_one,REPO


def inventory():
    files=list(Path(__file__).parent.glob('*.py'))
    for folder in ['base','algorithm','example/cloudManufacturing_network']:
        files+=list((REPO/folder).rglob('*.py'))
    files+=[REPO/'example/cloudManufacturing_network/rl/phase/ckpts/checkpoint_000100/policies/a/policy_state.pkl',
            REPO/'example/cloudManufacturing_network/rl/phase/ckpts/torch.weights.global-step-30000']
    return {str(p.relative_to(REPO)):sha256(p) for p in files}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--config',type=Path,default=Path(__file__).with_name('scenario.json'))
    ap.add_argument('--seeds',nargs='+',type=int)
    ap.add_argument('--grades',nargs='+',type=int)
    ap.add_argument('--resources',nargs='+',type=float)
    ap.add_argument('--workers',type=int,default=3)
    a=ap.parse_args();cfg=json.loads(a.config.read_text());out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    seeds=a.seeds or cfg['seeds'];grades=a.grades or cfg['equipment_grade_counts'];resources=a.resources or cfg['resource_classes']
    before=inventory();save_json(out/'frozen_config.json',cfg)
    jobs=[(s,g,r,cfg,str(out),'metered',1,False) for s in seeds for g in grades for r in resources]
    rows=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        pending=[pool.submit(run_one,*j) for j in jobs]
        for future in as_completed(pending):
            row=future.result();rows.append(row)
            pd.DataFrame(rows).sort_values('run_id').to_csv(out/'runs.csv',index=False)
            print(f'Completed {len(rows)}/{len(jobs)}: {row["run_id"]}',flush=True)
    assert before==inventory()
    save_json(out/'manifest.json',dict(status='complete',physical_runs=len(rows),seeds=seeds,
      code_sha256=before,config_sha256=sha256(a.config),evaluation_methods_do_not_control_simulation=True))


if __name__=='__main__':main()
