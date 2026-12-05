"""Deterministic replay of three fixed cases across seeds/resources/grades."""
import argparse,gzip,json
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
from .simulation import run_one
from .common import save_json,sha256

CASES=[(13400,1,.75),(13409,4,1.),(13419,16,1.25)]


def payload(path):
    return gzip.decompress(path.read_bytes()) if path.suffix=='.gz' else path.read_bytes()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',type=Path,default=Path('results/paper20/trajectories'))
    ap.add_argument('--work',type=Path,required=True)
    ap.add_argument('--report',type=Path,default=Path('results/paper20/audit/replay.json'))
    a=ap.parse_args();root=a.input.resolve();work=a.work.resolve();work.mkdir(parents=True,exist_ok=False)
    cfg=json.loads((root/'frozen_config.json').read_text());reports=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs=[pool.submit(run_one,s,g,r,cfg,str(work),'metered',1,False) for s,g,r in CASES]
        for future in as_completed(jobs):
            row=future.result();name=row['run_id'];original=root/name;new=work/name
            first=json.loads((original/'run.json').read_text());last=json.loads((new/'run.json').read_text())
            first.pop('elapsed_seconds');last.pop('elapsed_seconds');assert first==last,name
            files=[]
            for p in original.iterdir():
                if not p.is_file() or p.name in ['simulation.log.gz','run.json']:continue
                assert (new/p.name).is_file(),p.name
                assert payload(p)==payload(new/p.name),(name,p.name)
                files.append(p.name)
            reports.append(dict(run_id=name,semantic_run_summary_identical=True,
              identical_decompressed_artifacts=sorted(files),artifact_count=len(files)))
            print('Exact physical replay:',name,flush=True)
    save_json(a.report,dict(status='passed',selection_fixed_before_replay=CASES,cases=reports,
      excluded_comparisons=['elapsed wall time','runtime warning log','gzip header timestamps'],
      replay_code_sha256=sha256(Path(__file__))))


if __name__=='__main__':main()
