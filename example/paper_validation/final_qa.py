"""Release checks independent of the analysis aggregation path."""
import argparse,json,subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from .common import save_json,sha256
from .analyze import METHODS


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--results',type=Path,default=Path('results/paper20'))
    a=ap.parse_args();root=a.results.resolve();repo=Path(__file__).resolve().parents[2]
    raw=root/'trajectories';analysis=root/'analysis';audit=root/'audit'
    assert json.loads((audit/'VALIDATION.json').read_text())['status']=='passed'
    replay=json.loads((audit/'replay.json').read_text());assert replay['status']=='passed' and len(replay['cases'])==3
    assert json.loads((analysis/'VALIDATION.json').read_text())['status']=='passed'
    samples=pd.read_csv(analysis/'primary_samples_and_scores.csv',float_precision='round_trip')
    frozen=pd.read_csv(root/'provenance/frozen_retained_scores.csv',float_precision='round_trip')
    assert samples.run_id.is_unique and set(samples.run_id)==set(frozen.run_id)
    assert sorted(samples.seed.unique())==list(range(13400,13420))
    frozen=frozen.set_index('run_id').loc[samples.run_id]
    errors={}
    for col in METHODS+['TCR','ACT','UTC']:
        x=samples[col].to_numpy();y=frozen[col].to_numpy()
        np.testing.assert_allclose(x,y,rtol=1e-12,atol=1e-12)
        errors[col]=float(np.max(abs(x-y)))
    table=pd.read_csv(analysis/'paper_table.csv',float_precision='round_trip').set_index('method')
    independent=[]
    for method in METHODS:
        for metric,sign in [('TCR',1),('ACT',-1),('UTC',-1)]:
            values=[]
            for seed,g in samples.groupby('seed'):
                assert len(g)==15
                x=rankdata(g[method],method='average');y=rankdata(sign*g[metric],method='average')
                rho=np.corrcoef(x,y)[0,1];assert np.isfinite(rho);values.append(rho)
            expected=[np.mean(values),np.std(values,ddof=1)]
            actual=table.loc[method,[metric+'_mean',metric+'_std']].to_numpy(float)
            np.testing.assert_allclose(expected,actual,rtol=1e-12,atol=1e-12)
            independent.append(dict(method=method,metric=metric,mean=expected[0],std=expected[1]))
    protected=[]
    for folder in ['base','algorithm','example/cloudManufacturing_network']:
        protected+=list((repo/folder).rglob('*.py'))
    protected+=[repo/'example/cloudManufacturing_network/rl/phase/ckpts/checkpoint_000100/policies/a/policy_state.pkl',
                repo/'example/cloudManufacturing_network/rl/phase/ckpts/torch.weights.global-step-30000']
    for p in protected:
        original=subprocess.check_output(['git','show','0c211ccf44a3cf6d86bd9cde1cfabf85c881afd2:'+str(p.relative_to(repo))],cwd=repo)
        assert p.read_bytes()==original,p
    forbidden=('ewm'+'_topsis','EWM'+'-TOPSIS')
    for p in Path(__file__).parent.glob('*.py'):
        assert p.read_text().isascii()
        assert all(value not in p.read_text() for value in forbidden)
    copied=json.loads((root/'COPY_MANIFEST.json').read_text())['files']
    for p,h in copied.items():assert sha256(raw/p)==h,p
    pd.DataFrame(independent).to_csv(audit/'independent_rank_calculations.csv',index=False)
    save_json(audit/'FINAL_QA.json',dict(status='passed',physical_runs=300,
      seeds=list(range(13400,13420)),retained_methods=METHODS,
      all_retained_scores_and_targets_match_before_cleanup=True,max_absolute_differences=errors,
      independent_average_rank_pearson_matches_spearman=True,
      source_original_python_files_and_checkpoint_unchanged=len(protected),
      original_trajectories_preserved=True,three_exact_physical_replays_passed=True,
      excluded_evaluator_absent_from_new_code=True,all_new_code_ascii=True))
    files={}
    for folder in [repo/'example/paper_validation',root]:
        for p in folder.rglob('*'):
            if p.is_file() and p.name!='INTEGRITY.json' and '__pycache__' not in p.parts:
                files[str(p.relative_to(repo))]=sha256(p)
    save_json(root/'INTEGRITY.json',dict(status='passed',algorithm='SHA-256',files=files,
      note='Run this release check after a fresh audit and analysis; this file does not hash itself.'))
    print('FINAL QA PASSED: 300 raw runs, seven retained scorers, twenty seeds, three exact replays.',flush=True)


if __name__=='__main__':main()
