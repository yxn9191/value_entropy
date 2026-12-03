"""Full-reference analysis, preserving negative results and all input controls."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr,kendalltau

from example.natural_validation import analyze as prior
from example.natural_validation.common import save_json,sha256
from .run import REPO


def prepare_scope(runs,regime):
    scoped=runs.copy();mapping={};evaluation_regime=regime
    if regime=='whole_system_realized_plus_H':
        mapping={'current_booked_revenue':'realized_revenue',
                 'current_booked_processing':'processing_cost',
                 'current_booked_movement':'movement_cost',
                 'current_booked_operating':'operating_cost'}
        for dst,src in mapping.items():scoped[dst]=runs[src]
        evaluation_regime='financial_plus_H'
    return scoped,evaluation_regime,mapping


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,required=True)
    args=parser.parse_args();root=args.input.resolve()
    manifest=json.loads((root/'manifest.json').read_text());config=json.loads((root/'frozen_config.json').read_text())
    assert manifest['status']=='complete' and manifest['mode']=='run'
    for name,h in manifest['source_hashes'].items():assert sha256(REPO/name)==h,name
    for name,h in manifest['implementation_hashes'].items():assert sha256(REPO/name)==h,name
    runs=pd.read_csv(root/'runs.csv',float_precision='round_trip').sort_values('run_id').reset_index(drop=True)
    assert not runs.run_id.duplicated().any()
    assert len(runs)==len(config['seeds'])*len(config['conditions'])
    assert set(runs.seed)==set(config['seeds'])
    assert runs.groupby('seed').size().eq(len(config['conditions'])).all()
    assert runs.closed_cohort.all() and runs.ever_provider_count.eq(config['population']).all()
    assert runs.arrival_count.nunique()==1 and runs.groupby('seed').catalog_sha256.nunique().eq(1).all()
    np.testing.assert_allclose(runs.current_booked_revenue,runs.booked_revenue,rtol=1e-12)
    np.testing.assert_allclose(runs.current_booked_cost,runs.booked_cost,rtol=1e-12)
    out=root/'analysis';out.mkdir(exist_ok=False)
    prior.verify_files(root,runs).to_csv(out/'file_integrity_checks.csv',index=False)
    runs.to_csv(out/'sample_raw.csv',index=False)
    descriptive=[]
    for col in runs.select_dtypes(include=np.number):
        x=runs[col];descriptive.append(dict(field=col,minimum=x.min(),maximum=x.max(),mean=x.mean(),sample_std=x.std(),unique_values=x.nunique()))
    pd.DataFrame(descriptive).to_csv(out/'sample_descriptive_statistics.csv',index=False)
    point_checks=[];descriptors=[];all_regime=[]
    for regime in config['fairness_regimes']:
        print('Analyzing '+regime,flush=True)
        scoped,eval_regime,mapping=prepare_scope(runs,regime)
        scores,features,weights=prior.score(scoped,eval_regime)
        assert scores.run_id.tolist()==runs.run_id.tolist()
        dest=out/regime;dest.mkdir()
        scores.to_csv(dest/'scores.csv',index=False)
        features=features.rename(columns=mapping);features.insert(0,'run_id',runs.run_id)
        features.to_csv(dest/'inputs.csv',index=False)
        weights.criterion=weights.criterion.replace(mapping);weights.to_csv(dest/'weights.csv',index=False)
        scores[prior.METHODS].corr(method='spearman').to_csv(dest/'score_rank_correlations.csv')
        stat=prior.inference(scoped,scores,eval_regime,config,dest)
        stat.insert(0,'regime',regime);all_regime.append(stat)
        stratified=[]
        for factor in ['arrival_profile','degree']:
            for level,subset in runs.groupby(factor):
                for method in prior.METHODS:
                    for target,direction in [('TCR',1),('ACT',-1),('UTC',-1)]:
                        x=scores.loc[subset.index,method];y=subset[target]*direction
                        stratified.append(dict(factor=factor,level=level,method=method,target=target,
                            rho=spearmanr(x,y).statistic,tau_b=kendalltau(x,y,variant='b').statistic,
                            n=len(subset),note='Prespecified descriptive stratum; global reference weights retained'))
        pd.DataFrame(stratified).to_csv(dest/'all_strata_correlations.csv',index=False)
        for method in prior.METHODS:
            x=scores[method]
            descriptors.append(dict(regime=regime,method=method,n=len(x),minimum=x.min(),maximum=x.max(),
                mean=x.mean(),sample_std=x.std(),unique_values=x.nunique()))
            for target,direction in [('TCR',1),('ACT',-1),('UTC',-1)]:
                expected=spearmanr(x,runs[target]*direction).statistic
                row=stat.loc[stat.method.eq(method)&stat.target.eq(target)].iloc[0]
                np.testing.assert_allclose(expected,row.rho,rtol=1e-12,atol=1e-14,equal_nan=True)
                point_checks.append(dict(regime=regime,method=method,target=target,independent_scipy_rho=expected))
        if regime==config['primary_information_regime']:primary_scores=scores;primary_stat=stat
    pd.concat(all_regime,ignore_index=True).to_csv(out/'all_information_regimes.csv',index=False)
    pd.DataFrame(descriptors).to_csv(out/'score_descriptive_statistics.csv',index=False)
    pd.DataFrame(point_checks).to_csv(out/'independent_point_checks.csv',index=False)
    pairs=prior.matched_pairs(runs.assign(demand=runs.arrival_profile),primary_scores,config['productivity_pair_threshold'])
    pairs.to_csv(out/'similar_productivity_pairs.csv',index=False)
    if len(pairs):
        grouped=pairs.groupby(['method','target']).agg(pairs=('correct','size'),correct=('correct','sum'),
            prediction_ties=('prediction_tie','sum'),outcome_ties=('outcome_tie','sum'))
        grouped['correct_fraction']=grouped.correct/(grouped.pairs-grouped.outcome_ties)
        grouped.to_csv(out/'similar_productivity_summary.csv')
    summary=dict(status='passed',run_count=len(runs),seed_clusters=int(runs.seed.nunique()),
        arrivals_per_run=int(runs.arrival_count.iloc[0]),closed_cohort=True,history_retention_fraction=1.,
        independent_point_checks=len(point_checks),eligible_productivity_pairs=len(pairs[['first','second']].drop_duplicates()),
        H_min=runs.H.min(),H_max=runs.H.max(),H_best=runs.H_best.iloc[0],
        below_reference=int((runs.H<runs.H_best).sum()),above_reference=int((runs.H>runs.H_best).sum()),
        original_source_and_frozen_implementation_unchanged=True,
        claims='Restricted fixed-demand-volume closed-cohort evidence; no desired ranking is assumed')
    save_json(out/'VALIDATION.json',summary)
    table=primary_stat.pivot(index='method',columns='target',values='rho').reindex(prior.METHODS)
    lines=['# Fixed-volume closed-cohort validation','',
        f"All {len(runs)} runs from {runs.seed.nunique()} new paired seeds are retained. Each has{config['population']} original providers,300 steps and {summary['arrivals_per_run']} identical-catalog arrivals per seed.",
        'Initial stocks10000..20000 keep the original bankruptcy rule inactive. Provider identity was checked every step; all original booking history remains in the endpoint population. The task catalog is identical across graph and arrival-clock conditions.',
        'The two arrival clocks and three degrees were frozen before formal execution. This restricted scenario does not replace natural_v1 or establish general superiority.',
        '', '| Method | TCR rho | negative ACT rho | negative UTC rho |','|---|---:|---:|---:|']
    for method,row in table.iterrows():lines.append(f"| {method} | {row.TCR:.6f} | {row.ACT:.6f} | {row.UTC:.6f} |")
    lines+=['','The statistics files contain Spearman and Kendall tau-b,2000 whole-seed confidence intervals, paired Ours-minus-baseline differences, and refitted-weight sensitivity. All prespecified strata and financial input regimes are retained.',
        'Original Ui still follows booking accounting and does not include every unmatched idle debit. Actual expense overlaps UTC. Whole-system actual-financial inputs are a prespecified fairness control; they share fulfillment events with TCR and are not independent ground truth.',
        f"H ranges from{summary['H_min']:.6f} to{summary['H_max']:.6f}; reference{summary['H_best']:.6f}. Full nonmonotonic validation requires observed samples on both sides, not merely a feasible theoretical bound.",
        f"Eligible same-seed, same-arrival-profile, near-productivity pairs: {summary['eligible_productivity_pairs']}. They share runs and must not be treated as independent trials.",
        'TCR is physical last-member completion, not matching success. ACT is completed-only duration and must be read alongside TCR. The score formulas, trained policy and simplified business constraints remain the frozen public implementation; no target or score is used by workload generation.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    hashes={str(p.relative_to(root)):sha256(p) for p in root.rglob('*') if p.is_file() and p.name!='delivery_manifest.json'}
    save_json(root/'delivery_manifest.json',dict(status='complete',run_count=len(runs),seed_clusters=int(runs.seed.nunique()),file_sha256=hashes))
    print(table.to_string(),flush=True)


if __name__=='__main__':main()
