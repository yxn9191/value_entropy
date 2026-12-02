"""Independent file-based validation and seven-method paired inference."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, kendalltau

from .common import save_json, sha256
from example.utility_niche_validation.evaluators import OPERATORS

METHODS=['Linear','Shannon','Shannon-P','EWM-TOPSIS','MEREC-CoCoSo','CRITIC-EDAS','Ours']
TARGETS=['TCR','ACT','UTC']


def rho(x,y):
    a=rankdata(np.asarray(x,float),axis=0);b=rankdata(np.asarray(y,float),axis=0)
    a-=a.mean(axis=0);b-=b.mean(axis=0)
    den=np.sqrt((a*a).sum(axis=0)[:,None]*(b*b).sum(axis=0)[None,:])
    return np.divide(a.T@b,den,out=np.full((a.shape[1],b.shape[1]),np.nan),where=den>0)


def score(runs,regime):
    cols=['current_booked_revenue','current_booked_processing','current_booked_movement','current_booked_operating']
    benefits=[True,False,False,False]
    features=runs[cols].copy()
    if regime=='financial_plus_H':
        features['H']=runs.H;benefits.append(True)
    if regime=='financial_plus_reference_deviation':
        features['reference_deviation']=abs(runs.H-runs.H_best)/runs.H_best;benefits.append(False)
    result=pd.DataFrame({'run_id':runs.run_id,'Linear':runs.P,'Shannon':runs.H,
        'Shannon-P':runs.P*runs.H/np.log2(6),'Ours':runs.Ours})
    weights=[]
    for method in METHODS[3:6]:
        evaluated=OPERATORS[method](features.to_numpy(),benefits)
        result[method]=evaluated.scores
        for col,benefit,w in zip(features,benefits,evaluated.weights):
            weights.append(dict(method=method,criterion=col,benefit=benefit,weight=w))
    return result[['run_id']+METHODS],features,pd.DataFrame(weights)


def verify_files(source,runs):
    evidence=[]
    for run in runs.itertuples():
        folder=source/run.run_id
        orders=pd.read_csv(folder/'orders.csv.gz')
        events=pd.read_csv(folder/'lifecycle_events.csv.gz')
        costs=pd.read_csv(folder/'operating_cost_events.csv.gz')
        agents=pd.read_csv(folder/'agents.csv')
        bookings=pd.read_csv(folder/'bookings.csv.gz')
        assert not orders.duplicated('order_id').any()
        fulfillment=events.loc[events.event.eq('service_completion')]
        assert not fulfillment.duplicated(['order_id','agent_id']).any()
        finish=events.loc[events.event.eq('completion')]
        assert not finish.duplicated('order_id').any()
        assert set(finish.order_id)==set(orders.loc[orders.completion_step.notna(),'order_id'])
        for order in orders.itertuples():
            if pd.notna(order.completion_step):
                members=fulfillment.loc[fulfillment.order_id.eq(order.order_id)]
                assert set(members.agent_id.astype(int))==set(map(int,json.loads(order.assigned_providers)))
                assert len(members)==len(order.required_types)
                assert members.step.max()==order.completion_step
        complete=orders.completion_step.notna() & orders.completion_step.le(run.steps)
        target=[complete.mean(),(orders.loc[complete,'completion_step']-orders.loc[complete,'arrival_step']).mean(),
                costs.amount.sum()/complete.sum() if complete.any() else np.nan]
        np.testing.assert_allclose(target,[run.TCR,run.ACT,run.UTC],rtol=1e-10,equal_nan=True)
        alive=bookings.loc[bookings.agent_id.isin(agents.agent_id)]
        np.testing.assert_allclose((alive.booked_reward.sum()-alive.booked_cost.sum())/run.steps,run.P,rtol=1e-10)
        np.testing.assert_allclose(alive[['booked_processing','booked_movement','booked_operating']].sum().sum(),
                                   alive.booked_cost.sum(),rtol=1e-10)
        np.testing.assert_allclose(agents.U_i.sum(),run.P,rtol=1e-10)
        assert ((orders.arrival_step>=0)&(orders.arrival_step<run.steps)).all()
        evidence.append(dict(run_id=run.run_id,arrivals=len(orders),completed=int(complete.sum()),
            unique_provider_completions=len(fulfillment),cost_events=len(costs),
            independently_recomputed=True,orders_sha256=sha256(folder/'orders.csv.gz'),
            costs_sha256=sha256(folder/'operating_cost_events.csv.gz')))
    return pd.DataFrame(evidence)


def inference(runs,scores,regime,config,output):
    x=scores[METHODS].to_numpy();y=runs[TARGETS].to_numpy()*[1,-1,-1]
    # A shared complete set is mandatory; do not silently drop unfavorable runs.
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Undefined scores/outcomes; retain runs and report missingness before inference')
    groups=[np.flatnonzero(runs.seed.to_numpy()==s) for s in sorted(runs.seed.unique())]
    seeds=np.array(sorted(runs.seed.unique()))
    draws=np.random.default_rng(config['bootstrap_seed']).integers(len(groups),size=(config['bootstrap_replicates'],len(groups)))
    boot=[];refitted=[];tau=[]
    for draw in draws:
        idx=np.concatenate([groups[j] for j in draw]);boot.append(rho(x[idx],y[idx]))
        tau.append([[kendalltau(x[idx,i],y[idx,j],variant='b').statistic for j in range(3)] for i in range(7)])
        sx=score(runs.iloc[idx].reset_index(drop=True),regime)[0][METHODS].to_numpy()
        refitted.append(rho(sx,y[idx]))
    boot=np.array(boot);tau=np.array(tau);refitted=np.array(refitted)
    point=rho(x,y);rows=[];differences=[]
    for i,method in enumerate(METHODS):
        for j,target in enumerate(TARGETS):
            def bounds(a):
                valid=a[np.isfinite(a)]
                return np.quantile(valid,[.025,.975]) if len(valid) else (np.nan,np.nan)
            lo,hi=bounds(boot[:,i,j]);tl,th=bounds(tau[:,i,j]);rl,rh=bounds(refitted[:,i,j])
            rows.append(dict(method=method,target=target,rho=point[i,j],ci_low=lo,ci_high=hi,
                tau_b=kendalltau(x[:,i],y[:,j],variant='b').statistic,tau_ci_low=tl,tau_ci_high=th,
                refit_weight_ci_low=rl,refit_weight_ci_high=rh,n=len(runs),seed_clusters=len(groups),
                undefined=not np.isfinite(point[i,j])))
            if method!='Ours':
                dl,dh=bounds(boot[:,-1,j]-boot[:,i,j])
                differences.append(dict(comparison='Ours - '+method,target=target,
                    delta_rho=point[-1,j]-point[i,j],ci_low=dl,ci_high=dh))
    statistics=pd.DataFrame(rows)
    statistics.to_csv(output/'statistics.csv',index=False)
    pd.DataFrame(differences).to_csv(output/'paired_differences.csv',index=False)
    pd.DataFrame(seeds[draws]).to_csv(output/'bootstrap_seed_draws.csv',index=False)
    table=statistics.pivot(index='method',columns='target',values='rho').reindex(METHODS)
    table[TARGETS].to_csv(output/'comparison.csv')
    return statistics


def matched_pairs(runs,scores,threshold):
    rows=[]
    for _,group in runs.groupby(['seed','demand']):
        for i in range(len(group)):
            for j in range(i+1,len(group)):
                a,b=group.iloc[i],group.iloc[j]
                gap=abs(a.P-b.P)/max(abs(a.P),abs(b.P),1e-12)
                if gap>threshold or abs(a.VE-b.VE)<1e-12:continue
                for method in METHODS:
                    sign=np.sign(scores.loc[a.name,method]-scores.loc[b.name,method])
                    for target,orientation in [('TCR',1),('ACT',-1),('UTC',-1)]:
                        truth=np.sign((a[target]-b[target])*orientation)
                        rows.append(dict(first=a.run_id,second=b.run_id,method=method,target=target,
                            relative_P_gap=gap,prediction_tie=sign==0,outcome_tie=truth==0,
                            correct=sign==truth if sign and truth else False))
    return pd.DataFrame(rows,columns=['first','second','method','target','relative_P_gap','prediction_tie','outcome_tie','correct'])


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,required=True)
    args=parser.parse_args();source=args.input.resolve()
    manifest=json.loads((source/'manifest.json').read_text());config=json.loads((source/'frozen_config.json').read_text())
    assert manifest['status']=='complete' and manifest['mode']=='run'
    runs=pd.read_csv(source/'runs.csv',float_precision='round_trip').sort_values('run_id').reset_index(drop=True)
    assert not runs.duplicated('run_id').any()
    assert set(runs.seed)==set(config['seeds']) and len(runs)==len(config['seeds'])*len(config['conditions'])
    output=source/'analysis';output.mkdir(exist_ok=False)
    verify_files(source,runs).to_csv(output/'file_integrity_checks.csv',index=False)
    runs.to_csv(output/'sample_raw.csv',index=False)
    runs.describe().to_csv(output/'sample_descriptive_statistics.csv')
    primary=None
    for regime in config['fairness_regimes']:
        dest=output/regime;dest.mkdir()
        scores,features,weights=score(runs,regime)
        assert scores.run_id.tolist()==runs.run_id.tolist()
        scores.to_csv(dest/'scores.csv',index=False)
        features.insert(0,'run_id',runs.run_id);features.to_csv(dest/'inputs.csv',index=False)
        weights.to_csv(dest/'weights.csv',index=False)
        scores[METHODS].describe().to_csv(dest/'score_descriptive_statistics.csv')
        scores[METHODS].corr(method='spearman').to_csv(dest/'score_rank_correlations.csv')
        stratified=[]
        for factor in ['demand','degree','resource_scale']:
            for level,subset in runs.groupby(factor):
                ix=subset.index.to_numpy()
                correlations=rho(scores.loc[ix,METHODS].to_numpy(),subset[TARGETS].to_numpy()*[1,-1,-1])
                for i,method in enumerate(METHODS):
                    for j,target in enumerate(TARGETS):
                        stratified.append(dict(factor=factor,level=level,method=method,target=target,
                            rho=correlations[i,j],n=len(ix),interpretation='Descriptive sensitivity, all strata retained'))
        pd.DataFrame(stratified).to_csv(dest/'all_strata_correlations.csv',index=False)
        statistics=inference(runs,scores,regime,config,dest)
        if regime==config['primary_information_regime']:
            primary=statistics;scores_primary=scores
    pairs=matched_pairs(runs,scores_primary,config['productivity_pair_threshold'])
    pairs.to_csv(output/'similar_productivity_pairs.csv',index=False)
    if len(pairs):
        pairs.groupby(['method','target']).agg(pairs=('correct','size'),correct=('correct','sum'),
            prediction_ties=('prediction_tie','sum'),outcome_ties=('outcome_tie','sum')).to_csv(output/'similar_productivity_summary.csv')
    report=dict(status='complete',runs=len(runs),seed_clusters=int(runs.seed.nunique()),
        input_matrix_rank=int(np.linalg.matrix_rank(runs[['current_booked_revenue','current_booked_processing','current_booked_movement','current_booked_operating']].to_numpy())),
        unique_P=int(runs.P.nunique()),P_min=runs.P.min(),P_max=runs.P.max(),H_min=runs.H.min(),H_max=runs.H.max(),
        below_reference=int((runs.H<runs.H_best).sum()),above_reference=int((runs.H>runs.H_best).sum()),
        supports_two_sided_nonmonotonic_validation=False,all_runs_retained=True,
        primary_results=primary.to_dict('records'),
        claims='Report observed method differences; no desired staircase or Ours superiority assumed')
    save_json(output/'VALIDATION.json',report)
    print(primary.pivot(index='method',columns='target',values='rho').reindex(METHODS).to_string(),flush=True)


if __name__=='__main__':main()
