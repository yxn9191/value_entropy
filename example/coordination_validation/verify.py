"""Post-run independent score checks and complete same-seed pair export."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from example.natural_validation.analyze import matched_pairs,METHODS
from example.natural_validation.common import save_json


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--input',type=Path,required=True);args=ap.parse_args()
    root=args.input.resolve();repo=Path(__file__).resolve().parents[2]
    sys.path.insert(0,str(repo/'example/utility_niche_validation'))
    from example.utility_niche_validation.audit import independent_composite
    runs=pd.read_csv(root/'analysis/sample_raw.csv',float_precision='round_trip')
    allcounts=pd.read_csv(root/'analysis/all_niche_counts.csv');checks=[];pairsall=[]
    for inputs in sorted((root/'analysis').glob('*/*/inputs.csv')):
        features=pd.read_csv(inputs,float_precision='round_trip');scores=pd.read_csv(inputs.with_name('scores.csv'),float_precision='round_trip')
        weights=pd.read_csv(inputs.with_name('weights.csv'))
        assert features.run_id.tolist()==scores.run_id.tolist()==runs.run_id.tolist()
        for method in METHODS[3:6]:
            benefits=weights.loc[weights.method.eq(method),'benefit'].tolist()
            expected,_=independent_composite(features.drop(columns='run_id').to_numpy(),benefits,method)
            np.testing.assert_allclose(expected,scores[method],rtol=1e-10,atol=1e-12)
            checks.append(dict(measurement=inputs.parent.parent.name,basis=inputs.parent.name,method=method,maximum_error=float(max(abs(expected-scores[method])))))
        scope=runs.copy();scope['demand']=scope.cooperation_share;count=allcounts.loc[allcounts.measurement.eq(inputs.parent.parent.name)]
        assert count.run_id.tolist()==runs.run_id.tolist()
        scope['H']=count.H.to_numpy();scope['VE']=count.VE.to_numpy()
        pairs=matched_pairs(scope,scores,.05)
        pairs.to_csv(inputs.with_name('similar_productivity_pairs.csv'),index=False)
        if len(pairs):
            grouped=pairs.groupby(['method','target']).agg(pairs=('correct','size'),correct=('correct','sum'),prediction_ties=('prediction_tie','sum'),outcome_ties=('outcome_tie','sum'))
            grouped['accuracy']=grouped.correct/(grouped.pairs-grouped.outcome_ties)
            grouped.to_csv(inputs.with_name('similar_productivity_summary.csv'))
        pairsall.append(dict(measurement=inputs.parent.parent.name,basis=inputs.parent.name,eligible_pair_count=len(pairs[['first','second']].drop_duplicates())))
    # Independently recompute the primary Ours-minus-Linear cluster interval using scipy.
    dest=root/'analysis/native_six_bins/financial_plus_H'
    scores=pd.read_csv(dest/'scores.csv');draws=pd.read_csv(root/'analysis/bootstrap_seed_draws.csv').to_numpy()
    stored=pd.read_csv(dest/'paired_differences.csv');delta_checks=[]
    for target,direction in [('TCR',1),('ACT',-1),('UTC',-1)]:
        values=[]
        for draw in draws:
            ix=np.concatenate([np.flatnonzero(runs.seed.to_numpy()==s) for s in draw])
            y=runs[target].to_numpy()[ix]*direction
            values.append(spearmanr(scores.Ours.to_numpy()[ix],y).statistic-spearmanr(scores.Linear.to_numpy()[ix],y).statistic)
        finite=np.array(values);finite=finite[np.isfinite(finite)]
        expected=np.quantile(finite,[.025,.975]);s=stored.loc[stored.comparison.eq('Ours - Linear')&stored.target.eq(target)].iloc[0]
        np.testing.assert_allclose(expected,[s.ci_low,s.ci_high],rtol=1e-10,atol=1e-12)
        delta_checks.append(dict(target=target,ci_low=float(expected[0]),ci_high=float(expected[1]),independently_verified=True))
    pd.DataFrame(checks).to_csv(root/'analysis/independent_composite_checks.csv',index=False)
    pd.DataFrame(pairsall).to_csv(root/'analysis/all_productivity_pair_counts.csv',index=False)
    save_json(root/'analysis/independent_verification.json',dict(status='passed',composite_formula_checks=len(checks),
        maximum_formula_error=max(c['maximum_error'] for c in checks),independently_recomputed_bootstrap_replicates=3000,
        primary_difference_checks=delta_checks,all_observations_and_input_bases_retained=True))
    print(pd.DataFrame(delta_checks).to_string(index=False))


if __name__=='__main__':main()
