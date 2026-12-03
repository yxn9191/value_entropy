"""All fixed observation resolutions; no candidate is picked by its correlation."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata,spearmanr

from base.utils.env_reward import H_t,get_vge
from example.natural_validation import analyze as prior
from example.natural_validation.common import save_json,sha256


def niche_counts(utilities,width):
    u=np.asarray(utilities,float)
    if not np.isfinite(u).all() or u.mean()==0:raise ValueError('Undefined relative utility measurement')
    cuts=np.arange(-1,3+width/10,width)
    return np.bincount(np.searchsorted(cuts,u/u.mean(),side='right'),minlength=len(cuts)+1)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,required=True)
    args=parser.parse_args();root=args.input.resolve();source=root/'analysis'
    assert json.loads((source/'independent_verification.json').read_text())['status']=='passed'
    plan_path=Path(__file__).with_name('plan.json');plan=json.loads(plan_path.read_text())
    cfg=json.loads((root/'frozen_config.json').read_text())
    runs=pd.read_csv(source/'sample_raw.csv',float_precision='round_trip')
    dest=root/'measurement_sensitivity';dest.mkdir(exist_ok=False)
    save_json(dest/'registered_plan.json',plan)
    all_scores={};tables=[];coverage=[];count_rows=[];adjusted=[]
    for variant in plan['variants']:
        label=variant['name'];width=variant['relative_band_width'];scoped=runs.copy();h=[];ve=[]
        for row in runs.itertuples():
            agents=pd.read_csv(root/row.run_id/'agents.csv',float_precision='round_trip')
            counts=niche_counts(agents.U_i,width);assert counts.sum()==row.population
            h.append(H_t(counts));ve.append(get_vge(counts))
            count_rows.append(dict(measurement=label,run_id=row.run_id,width=width,niche_counts=json.dumps(counts.tolist()),H=h[-1],VE=ve[-1]))
        if width==1:
            np.testing.assert_allclose(h,runs.H,rtol=1e-12,atol=1e-12)
            np.testing.assert_allclose(ve,runs.VE,rtol=1e-12,atol=1e-12)
        else:assert (np.array(h)>=runs.H.to_numpy()-1e-12).all()
        scoped['H']=h;scoped['VE']=ve;scoped['Ours']=scoped.P*scoped.VE
        coverage.append(dict(measurement=label,H_min=min(h),H_max=max(h),below_reference=int((scoped.H<scoped.H_best).sum()),above_reference=int((scoped.H>scoped.H_best).sum()),n=len(runs)))
        vdest=dest/label;vdest.mkdir();scoped.to_csv(vdest/'sample_observations.csv',index=False)
        for regime in plan['information_controls']:
            path=vdest/regime;path.mkdir();scores,features,weights=prior.score(scoped,regime)
            assert scores.run_id.tolist()==runs.run_id.tolist()
            scores.to_csv(path/'scores.csv',index=False);features.insert(0,'run_id',runs.run_id)
            features.to_csv(path/'inputs.csv',index=False);weights.to_csv(path/'weights.csv',index=False)
            if width==1:
                # Reuse the already verified native confidence calculation.
                stat=pd.read_csv(source/regime/'statistics.csv',float_precision='round_trip')
                native=pd.read_csv(source/regime/'scores.csv',float_precision='round_trip')
                np.testing.assert_allclose(scores[prior.METHODS],native[prior.METHODS],rtol=1e-10,atol=1e-10)
                for file in ['statistics.csv','comparison.csv','paired_differences.csv','bootstrap_seed_draws.csv']:
                    (path/file).write_bytes((source/regime/file).read_bytes())
            else:stat=prior.inference(scoped,scores,regime,cfg,path)
            point=stat.pivot(index='method',columns='target',values='rho').reindex(prior.METHODS)
            point.insert(0,'regime',regime);point.insert(0,'measurement',label);tables.append(point.reset_index())
            all_scores[(label,regime)]=scores
            for method in prior.METHODS:
                for target,direction in [('TCR',1),('ACT',-1),('UTC',-1)]:
                    expected=spearmanr(scores[method],runs[target]*direction).statistic
                    actual=stat.loc[stat.method.eq(method)&stat.target.eq(target),'rho'].iloc[0]
                    np.testing.assert_allclose(actual,expected,rtol=1e-12,atol=1e-14,equal_nan=True)
    pd.concat(tables,ignore_index=True).to_csv(dest/'comparison_all_resolutions.csv',index=False)
    pd.DataFrame(coverage).to_csv(dest/'entropy_coverage.csv',index=False)
    pd.DataFrame(count_rows).to_csv(dest/'measurement_niche_counts.csv',index=False)
    # Shared seed draws keep comparisons between observation versions paired.
    draws=pd.read_csv(source/'financial_plus_H/bootstrap_seed_draws.csv').to_numpy()
    native=all_scores[('native_six_bins','financial_plus_H')]
    for label in ['half_width_bins','quarter_width_bins']:
        scores=all_scores[(label,'financial_plus_H')]
        for target,direction in [('TCR',1),('ACT',-1)]:
            for baseline in ['Linear','Shannon-P','native Ours']:
                x=scores.Ours.to_numpy();b=native.Ours.to_numpy() if baseline=='native Ours' else scores[baseline].to_numpy()
                y=runs[target].to_numpy()*direction
                point=spearmanr(x,y).statistic-spearmanr(b,y).statistic;boot=[]
                for draw in draws:
                    ix=np.concatenate([np.flatnonzero(runs.seed.to_numpy()==s) for s in draw])
                    boot.append(spearmanr(x[ix],y[ix]).statistic-spearmanr(b[ix],y[ix]).statistic)
                boot=np.asarray(boot);boot=boot[np.isfinite(boot)]
                marginal=np.quantile(boot,[.025,.975]) if len(boot) else [np.nan,np.nan]
                simultaneous=np.quantile(boot,[.05/24,1-.05/24]) if len(boot) else [np.nan,np.nan]
                adjusted.append(dict(measurement=label,target=target,comparison='Ours - '+baseline,delta_rho=point,
                    ci_low=marginal[0],ci_high=marginal[1],bonferroni_ci_low=simultaneous[0],bonferroni_ci_high=simultaneous[1],family_size=12))
    pd.DataFrame(adjusted).to_csv(dest/'paired_multiplicity_adjusted_differences.csv',index=False)
    save_json(dest/'VALIDATION.json',dict(status='passed',sample_count=len(runs),seed_clusters=int(runs.seed.nunique()),
        original_implementation_preserved=True,all_variants_reported=True,interpretation='Exploratory observation variants, not original-model replacements',
        plan_sha256=sha256(plan_path),analysis_source_sha256=sha256(Path(__file__))))
    (dest/'README.md').write_text('# Observation-resolution sensitivity\n\nNative six bins are the original implementation. Half-width and quarter-width bands are explicitly different observation configurations, applied to the same individual Ui values and physical run IDs. Ui, P, original VE equation, H0, reference formula, prices, policy and outcomes are unchanged. Every method receives the same H within each observation version. All versions and the reference-deviation information controls are reported. No version is selected as a winner or renamed as the original implementation.\n\nThis outcome-blind diagnostic was specified after seeing coarse utility-bin information loss, not from evaluator/target correlations. It is exploratory, and observations at different resolutions are not independent simulations. Paired whole-seed uncertainty and approximate Bonferroni percentile bounds for all12 incremental comparisons are provided. A favorable measurement version requires independent operational justification and replication before strong thesis claims.\n')
    print(pd.concat(tables,ignore_index=True).to_string(index=False),flush=True)


if __name__=='__main__':main()
