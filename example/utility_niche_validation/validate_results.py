"""Independently validate utilities and H, and export all equal-productivity pairs."""
import argparse,itertools,json
from pathlib import Path
import numpy as np
import pandas as pd

def validate(root):
    f=pd.read_csv(root/'runs.csv',float_precision='round_trip')
    contracts=pd.read_csv(root/'production_contracts.csv.gz')
    np.testing.assert_allclose((contracts.total_reward-contracts.total_cost)/300,contracts.U_i,atol=1e-12)
    for case,g in contracts.groupby('case'):
        counts=g.groupby(np.rint(g.U_i/1e-6).astype('int64')).size().to_numpy()
        probabilities=counts/counts.sum()
        np.testing.assert_allclose(f.loc[f.case.eq(case),'H'],-np.sum(probabilities*np.log2(probabilities)),atol=1e-12)
    assert f.groupby(['seed','scale','protocol']).P.nunique().eq(1).all()
    rows=[]
    for (protocol,seed,scale),group in f.groupby(['protocol','seed','scale']):
        for a,b in itertools.combinations(group.itertuples(),2):
            if abs(a.VE-b.VE)<1e-12: continue
            for target,sign in [('TCR',1),('ACT',-1)]:
                actual=np.sign(sign*(getattr(a,target)-getattr(b,target)))
                predicted=np.sign(a.P*a.VE-b.P*b.VE)
                rows.append(dict(protocol=protocol,seed=seed,scale=scale,levels_a=a.levels,levels_b=b.levels,target=target,ours='target_tie' if actual==0 else 'correct' if actual==predicted else 'wrong',linear='score_tie'))
    pairs=pd.DataFrame(rows)
    pairs.to_csv(root/'matched_productivity_pairs.csv.gz',index=False,compression='gzip')
    pairs.groupby(['protocol','target']).ours.value_counts().unstack(fill_value=0).reset_index().to_csv(root/'matched_productivity_summary.csv',index=False)
    primary=pd.read_csv(root/'serial/financial_plus_H/comparison.csv').set_index('Method')
    report=dict(status='passed',utility_ledger_rows=len(contracts),all_H_values_recomputed_from_individual_utilities=True,all_productivity_blocks_constant=True,primary_TCR_rho=float(primary.loc['Ours','TCR_rho']),primary_minus_ACT_rho=float(primary.loc['Ours','ACT_rho']),DEA_status='All efficiency values tied; correlation undefined, not zero',new_classification='Fixed monetary precision 1e-6; replaces original six ratio bins',evidence_scope='Conditional synthetic mechanism experiment, with all strong input controls and cached-directory counterexample retained')
    (root/'validation.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--input',type=Path,required=True)
    validate(parser.parse_args().input)
