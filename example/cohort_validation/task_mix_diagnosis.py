"""Post-hoc goal-alignment diagnosis, never a replacement for primary TCR."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from example.natural_validation.common import save_json,sha256
from example.natural_validation.analyze import METHODS

KINDS=['A','B','C','AB','AC','BC','ABC']


def aggregate(orders,cutoff):
    complete=orders.completion_step.notna() & orders.completion_step.le(cutoff)
    done=orders.loc[complete];work=orders.required_types.str.len()
    result=dict(TCR=complete.mean(),value_completion_rate=done.bonus.sum()/orders.bonus.sum(),
        component_completion_rate=work.loc[complete].sum()/work.sum(),
        completed_count=int(complete.sum()),mean_completed_bonus=done.bonus.mean(),
        mean_completed_components=done.required_types.str.len().mean(),
        completed_nominal_value=done.bonus.sum(),completed_component_units=work.loc[complete].sum())
    for kind in KINDS:
        arrived=orders.required_types.eq(kind);count=int((arrived&complete).sum())
        result['TCR_'+kind]=count/arrived.sum() if arrived.any() else np.nan
        result['completed_share_'+kind]=count/len(done) if len(done) else np.nan
    return result


def correlations(x,y):
    a=rankdata(x,axis=0);b=rankdata(y,axis=0);a-=a.mean(axis=0);b-=b.mean(axis=0)
    den=np.sqrt((a*a).sum(axis=0)[:,None]*(b*b).sum(axis=0)[None,:])
    return np.divide(a.T@b,den,out=np.full((a.shape[1],b.shape[1]),np.nan),where=den>0)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,required=True)
    args=parser.parse_args();root=args.input.resolve();out=root/'task_mix_diagnosis';out.mkdir(exist_ok=False)
    runs=pd.read_csv(root/'analysis/sample_raw.csv',float_precision='round_trip')
    scores=pd.read_csv(root/'analysis/financial_plus_H/scores.csv',float_precision='round_trip')
    assert runs.run_id.tolist()==scores.run_id.tolist()
    rows=[]
    for row in runs.itertuples():
        orders=pd.read_csv(root/row.run_id/'orders.csv.gz')
        values=aggregate(orders,row.steps)
        np.testing.assert_allclose(values['TCR'],row.TCR,rtol=1e-12)
        rows.append(dict(run_id=row.run_id,seed=row.seed,degree=row.degree,arrival_profile=row.arrival_profile,**values))
    diag=pd.DataFrame(rows);diag.to_csv(out/'sample_task_mix.csv',index=False)
    diag.groupby(['arrival_profile','degree']).mean(numeric_only=True).to_csv(out/'all_condition_means.csv')
    targets=['TCR']+['TCR_'+k for k in KINDS]+['component_completion_rate','value_completion_rate']
    x=scores[METHODS].to_numpy();y=diag[targets].to_numpy()
    # A type with no arrivals is undefined and is explicitly retained as N/A.
    finite=np.isfinite(y).all(axis=0);valid_targets=[t for t,f in zip(targets,finite) if f]
    yc=y[:,finite];point=correlations(x,yc)
    groups=[np.flatnonzero(runs.seed.to_numpy()==s) for s in sorted(runs.seed.unique())]
    draws=np.random.default_rng(37003).integers(len(groups),size=(2000,len(groups)))
    boot=[]
    for draw in draws:
        ix=np.concatenate([groups[j] for j in draw]);boot.append(correlations(x[ix],yc[ix]))
    boot=np.array(boot);stats=[]
    for i,method in enumerate(METHODS):
        for target in targets:
            if target in valid_targets:
                j=valid_targets.index(target);v=boot[:,i,j];v=v[np.isfinite(v)]
                lo,hi=np.quantile(v,[.025,.975]) if len(v) else [np.nan,np.nan];rho=point[i,j]
            else:lo=hi=rho=np.nan
            stats.append(dict(method=method,target=target,rho=rho,ci_low=lo,ci_high=hi,n=len(runs),seed_clusters=len(groups),
                diagnostic_only=True,post_hoc=True,note='Value-rate shares monetary inputs; all types reported; not a new primary outcome'))
    stats=pd.DataFrame(stats);stats.to_csv(out/'all_type_and_value_correlations.csv',index=False)
    stats.pivot(index='method',columns='target',values='rho').reindex(METHODS).to_csv(out/'comparison_diagnostic_only.csv')
    save_json(out/'VALIDATION.json',dict(status='passed',sample_count=len(runs),original_TCR_reproduced=True,
        original_primary_table_unchanged=True,all_seven_types_reported=True,post_hoc_diagnostic=True,
        not_independent_value_label='Task bonus also generates financial evaluator inputs',source_sha256=sha256(Path(__file__))))
    (out/'README.md').write_text('# Task-mix and goal alignment diagnosis\n\nAll original primary TCR results remain unchanged. This post-hoc diagnostic reports all seven task types, component-weighted completion and nominal-value-weighted completion. Neither auxiliary metric is substituted for primary unweighted TCR. Value completion shares task bonuses with financial inputs and cannot serve as an independent proof of validity. Higher monetary profit and higher unweighted fulfilled-order counts are different objectives when the completed service mix changes; conditional type results are exploratory, not a selected favorable main table.\n')
    print(diag.groupby(['arrival_profile','degree'])[['completed_count','mean_completed_bonus','mean_completed_components','completed_nominal_value']].mean().to_string())


if __name__=='__main__':main()
