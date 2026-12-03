"""All pilot runs and all frozen information/observation controls."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import kendalltau,spearmanr
from base.utils.env_reward import H_t,get_vge
from example.measurement_resolution.run import niche_counts
from example.natural_validation import analyze as prior
from example.natural_validation.common import save_json,sha256
from example.evaluation_diagnostics.run import physical_audit
from .business import deliver
import networkx as nx
from example.utility_niche_validation.evaluators import OPERATORS


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--input',type=Path,required=True)
    args=ap.parse_args();root=args.input.resolve();out=root/'analysis';out.mkdir(exist_ok=False)
    cfg=json.loads((root/'frozen_config.json').read_text());manifest=json.loads((root/'manifest.json').read_text())
    repo=Path(__file__).resolve().parents[2]
    assert manifest['status']=='complete' and manifest['mode']=='run'
    for section in ['source_hashes','implementation_hashes']:
        for name,digest in manifest[section].items():assert sha256(repo/name)==digest,name
    runs=pd.read_csv(root/'runs.csv',float_precision='round_trip').sort_values('run_id').reset_index(drop=True)
    assert len(runs)==45 and runs.seed.nunique()==5 and runs.groupby('seed').size().eq(9).all()
    assert runs.closed_cohort.all() and runs.population.eq(100).all()
    assert runs.arrival_count.eq(4016).all() and runs.groupby(['seed','cooperation_share']).catalog_sha256.nunique().eq(1).all()
    structure=[]
    for (seed,share),group in runs.groupby(['seed','cooperation_share']):
        ex=[json.loads((root/r.run_id/'exogenous.json').read_text()) for r in group.itertuples()]
        assert all(e['graph_edges']==ex[0]['graph_edges'] for e in ex)
        assert all(e['tasks_sha256']==ex[0]['tasks_sha256'] for e in ex)
        identity=lambda e:[{k:a[k] for k in ['id','energy','node']} for a in e['initial_services']]
        assert all(identity(e)==identity(ex[0]) for e in ex)
        fractions={r.role_layout:r.cross_role_edge_fraction for r in group.itertuples()}
        assert fractions['mixed']>fractions['random']>fractions['segregated']
        for r,e in zip(group.itertuples(),ex):
            s=json.loads((root/r.run_id/'role_layout.json').read_text())
            assert s['role_counts']=={'A':34,'B':33,'C':33} and s['edge_count']==200
            structure.append(dict(run_id=r.run_id,seed=seed,role_layout=r.role_layout,**s))
    pd.DataFrame(structure).to_csv(out/'structural_checks.csv',index=False)
    prior.verify_files(root,runs).to_csv(out/'independent_event_checks.csv',index=False)
    cash,demand=physical_audit(root,runs);assert cash.violations.eq('').all()
    cash.to_csv(out/'cash_and_phase_checks.csv',index=False);demand.to_csv(out/'demand_composition.csv',index=False)
    runs.to_csv(out/'production_sample_raw.csv',index=False)
    delivery=[]
    for r in runs.itertuples():
        folder=root/r.run_id
        ex=json.loads((folder/'exogenous.json').read_text())
        graph=nx.Graph();graph.add_nodes_from(range(100));graph.add_edges_from(ex['graph_edges'])
        positions={int(a['id']):a['node'] for a in ex['initial_services']}
        orders=pd.read_csv(folder/'orders.csv.gz')
        tasks,messages,sessions,extra=deliver(orders,graph,positions,r.steps,**{k:v for k,v in cfg['coordination'].items() if k in ['link_lanes','coordinators','tick_cost']})
        tasks.to_csv(folder/'final_delivery_tasks.csv.gz',index=False)
        messages.to_csv(folder/'communication_events.csv.gz',index=False)
        sessions.to_csv(folder/'synchronization_events.csv.gz',index=False)
        actual=tasks.actually_delivered
        delivery.append(dict(run_id=r.run_id,production_TCR=r.TCR,production_ACT=r.ACT,production_UTC=r.UTC,
            delivered_count=int(actual.sum()),coordination_cost=extra,TCR=actual.mean(),
            ACT=(tasks.loc[actual,'delivery_complete']-tasks.loc[actual,'arrival']).mean(),
            UTC=(r.total_operating_cost+extra)/actual.sum() if actual.any() else np.nan))
    final=pd.DataFrame(delivery)
    assert final.run_id.tolist()==runs.run_id.tolist()
    for c in final.columns:
        if c!='run_id':runs[c]=final[c].to_numpy()
    final.to_csv(out/'delivery_business_metrics.csv',index=False)
    runs.to_csv(out/'sample_raw.csv',index=False);runs.describe().to_csv(out/'sample_descriptive_statistics.csv')
    seeds=np.sort(runs.seed.unique());rng=np.random.default_rng(cfg['bootstrap_seed'])
    draws=seeds[rng.integers(len(seeds),size=(cfg['bootstrap_replicates'],len(seeds)))]
    pd.DataFrame(draws).to_csv(out/'bootstrap_seed_draws.csv',index=False)
    indices=[np.concatenate([np.flatnonzero(runs.seed.to_numpy()==s) for s in d]) for d in draws]
    y=runs[['TCR','ACT','UTC']].to_numpy()*[1,-1,-1]
    statsall=[];diffall=[];desc=[];countsall=[]
    for label,width in [('native_six_bins',1),('half_width_bins',.5),('quarter_width_bins',.25)]:
        scoped=runs.copy();hs=[];vs=[]
        for r in runs.itertuples():
            u=pd.read_csv(root/r.run_id/'agents.csv',float_precision='round_trip').U_i
            counts=niche_counts(u,width);assert sum(counts)==100
            hs.append(H_t(counts));vs.append(get_vge(counts))
            countsall.append(dict(measurement=label,run_id=r.run_id,niche_counts=json.dumps(counts.tolist()),H=hs[-1],VE=vs[-1],H_best=r.H_best))
        if width==1:
            np.testing.assert_allclose(hs,runs.H,rtol=1e-12);np.testing.assert_allclose(vs,runs.VE,rtol=1e-12)
        scoped['H']=hs;scoped['VE']=vs;scoped['Ours']=scoped.P*scoped.VE
        for basis in ['financial_plus_H','P_plus_H','P_plus_reference_deviation']:
            dest=out/label/basis;dest.mkdir(parents=True)
            scores,features,weights=prior.score(scoped,'financial_plus_H')
            if basis!='financial_plus_H':
                features=pd.DataFrame({'P':scoped.P})
                if basis=='P_plus_H':features['H']=scoped.H;benefits=[True,True]
                else:features['reference_deviation']=abs(scoped.H-scoped.H_best)/scoped.H_best;benefits=[True,False]
                w=[]
                for method in prior.METHODS[3:6]:
                    result=OPERATORS[method](features.to_numpy(),benefits);scores[method]=result.scores
                    for name,benefit,weight in zip(features,benefits,result.weights):w.append(dict(method=method,criterion=name,benefit=benefit,weight=weight))
                weights=pd.DataFrame(w)
            scores.to_csv(dest/'scores.csv',index=False);features.insert(0,'run_id',runs.run_id)
            features.to_csv(dest/'inputs.csv',index=False);weights.to_csv(dest/'weights.csv',index=False)
            x=scores[prior.METHODS].to_numpy();point=prior.rho(x,y)
            boot=np.array([prior.rho(x[ix],y[ix]) for ix in indices])
            for i,method in enumerate(prior.METHODS):
                vals=x[:,i];desc.append(dict(measurement=label,basis=basis,method=method,minimum=min(vals),maximum=max(vals),mean=vals.mean(),sample_std=vals.std(ddof=1),unique_values=len(np.unique(vals))))
                for j,target in enumerate(prior.TARGETS):
                    expected=spearmanr(x[:,i],y[:,j]).statistic
                    np.testing.assert_allclose(point[i,j],expected,rtol=1e-12,atol=1e-14,equal_nan=True)
                    v=boot[:,i,j];v=v[np.isfinite(v)];lo,hi=np.quantile(v,[.025,.975]) if len(v) else [np.nan,np.nan]
                    statsall.append(dict(measurement=label,basis=basis,method=method,target=target,rho=point[i,j],tau_b=kendalltau(x[:,i],y[:,j],variant='b').statistic,
                        fixed_weight_ci_low=lo,fixed_weight_ci_high=hi,n=45,seed_clusters=5,valid_bootstrap_replicates=len(v),exploratory=True))
                    if method!='Ours':
                        v=boot[:,-1,j]-boot[:,i,j];v=v[np.isfinite(v)];lo,hi=np.quantile(v,[.025,.975]) if len(v) else [np.nan,np.nan]
                        diffall.append(dict(measurement=label,basis=basis,target=target,comparison='Ours - '+method,delta_rho=point[-1,j]-point[i,j],ci_low=lo,ci_high=hi))
            strata=[]
            for factor in ['cooperation_share','role_layout']:
                for level,group in runs.groupby(factor):
                    ix=group.index.to_numpy();pt=prior.rho(x[ix],y[ix])
                    for i,method in enumerate(prior.METHODS):
                        for j,target in enumerate(prior.TARGETS):
                            strata.append(dict(factor=factor,level=level,method=method,target=target,rho=pt[i,j],n=len(ix),exploratory=True))
            pd.DataFrame(strata).to_csv(dest/'all_strata_correlations.csv',index=False)
            pd.DataFrame(statsall[-21:]).to_csv(dest/'statistics.csv',index=False)
            pd.DataFrame(diffall[-18:]).to_csv(dest/'paired_differences.csv',index=False)
            table=pd.DataFrame(point,index=prior.METHODS,columns=prior.TARGETS);table.index.name='method';table.to_csv(dest/'comparison.csv')
    pd.DataFrame(statsall).to_csv(out/'all_statistics.csv',index=False);pd.DataFrame(diffall).to_csv(out/'all_paired_differences.csv',index=False)
    pd.DataFrame(desc).to_csv(out/'score_descriptive_statistics.csv',index=False);pd.DataFrame(countsall).to_csv(out/'all_niche_counts.csv',index=False)
    agg=runs.groupby('role_layout')[['cross_role_edge_fraction','P','H','VE','TCR','ACT','UTC']].agg(['mean','std'])
    agg.to_csv(out/'all_layout_business_summary.csv')
    save_json(out/'VALIDATION.json',dict(status='passed',run_count=45,seed_clusters=5,structural_ordering_valid=True,
        identical_graph_and_tasks_within_seed=True,original_formulas_and_policy_preserved=True,
        independent_point_correlations=189,maximum_cash_balance_error=float(cash.max_cash_balance_error.max()),
        exploratory=True,independent_holdout_run=False,bootstrap='1000 whole-seed draws, conditional on fixed-reference scores and fitted weights',
        limitation='External final-delivery stage has no provider feedback; only5 independent seeds; intervals are unstable and do not adjust for exploratory scenario/measurement comparisons'))
    print(pd.DataFrame(statsall).query("measurement=='native_six_bins' and basis=='P_plus_H'").pivot(index='method',columns='target',values='rho').to_string())


if __name__=='__main__':main()
