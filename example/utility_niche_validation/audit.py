"""Read-only audit of frozen synthetic results; no model or scenario optimization."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr, kendalltau

from evaluators import OPERATORS

METHODS=['Linear','Shannon','Shannon-P','EWM-TOPSIS','MEREC-CoCoSo','CRITIC-EDAS','Ours']


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def independent_composite(x, benefits, method):
    """Independent transcription of the specified equations, not operator calls."""
    x=np.asarray(x,float); benefits=np.asarray(benefits,bool)
    active=np.ptp(x,axis=0)>0; a=x[:,active]; b=benefits[active]
    if not active.any(): return np.full(len(x),.5),np.zeros(x.shape[1])
    z=np.column_stack([(a[:,j]-min(a[:,j]))/np.ptp(a[:,j]) if b[j] else
        (max(a[:,j])-a[:,j])/np.ptp(a[:,j]) for j in range(a.shape[1])])
    if method=='EWM-TOPSIS':
        info=[]
        for column in z.T:
            p=column/column.sum()
            info.append(1+sum(t*math.log(t) for t in p if t>0)/math.log(len(x)))
        info=np.maximum(info,0);w=info/info.sum() if info.sum() else np.ones(len(info))/len(info)
        v=z/np.sqrt((z*z).sum(axis=0))*w
        good=np.sqrt(((v-v.max(axis=0))**2).sum(axis=1));bad=np.sqrt(((v-v.min(axis=0))**2).sum(axis=1))
        score=bad/(good+bad)
    elif method=='MEREC-CoCoSo':
        raw=np.maximum(a,1e-8*a.max(axis=0))
        norm=np.column_stack([raw[:,j].min()/raw[:,j] if b[j] else raw[:,j]/raw[:,j].max() for j in range(a.shape[1])])
        log=np.abs(np.log(norm));d=a.shape[1];whole=np.log1p(log.sum(axis=1)/d)
        effects=np.array([np.abs(whole-np.log1p(np.delete(log,j,axis=1).sum(axis=1)/d)).sum() for j in range(d)])
        w=effects/effects.sum() if effects.sum() else np.ones(d)/d
        positive=w>0;v=z[:,positive];weights=w[positive]
        s=v@weights;p=(v**weights).sum(axis=1)
        if min(s)==0 or min(p)==0:
            v=np.maximum(v,1e-8);s=v@weights;p=(v**weights).sum(axis=1)
        ka=(s+p)/sum(s+p);kb=s/min(s)+p/min(p);kc=(s+p)/(max(s)+max(p))
        score=np.cbrt(ka*kb*kc)+(ka+kb+kc)/3
    elif method=='CRITIC-EDAS':
        d=a.shape[1]
        info=z.std(axis=0)*np.array([sum(1-np.corrcoef(z[:,j],z[:,k])[0,1] for k in range(d)) for j in range(d)]) if d>1 else np.zeros(1)
        w=info/info.sum() if info.sum()>1e-15 else np.ones(d)/d
        avg=a.mean(axis=0)
        pos=np.column_stack([np.maximum(0,a[:,j]-avg[j])/avg[j] if b[j] else np.maximum(0,avg[j]-a[:,j])/avg[j] for j in range(d)])
        neg=np.column_stack([np.maximum(0,avg[j]-a[:,j])/avg[j] if b[j] else np.maximum(0,a[:,j]-avg[j])/avg[j] for j in range(d)])
        sp=pos@w;sn=neg@w
        score=((sp/max(sp) if max(sp)>0 else np.zeros(len(x)))+(1-sn/max(sn) if max(sn)>0 else np.ones(len(x))))/2
    else: raise ValueError(method)
    full=np.zeros(x.shape[1]);full[active]=w
    return score,full


def rank_rho(x,y):
    a=rankdata(np.asarray(x,float),axis=0);b=rankdata(np.asarray(y,float),axis=0)
    a-=a.mean(axis=0);b-=b.mean(axis=0)
    den=np.sqrt((a*a).sum(axis=0)[:,None]*(b*b).sum(axis=0)[None,:])
    return np.divide(a.T@b,den,out=np.full((a.shape[1],b.shape[1]),np.nan),where=den>0)


def infer(scores,targets,seeds,reps,random_seed,tau_intervals=False):
    x=scores[METHODS].to_numpy();y=targets[['TCR','ACT','UTC']].to_numpy()
    clusters=np.unique(seeds);groups=[np.flatnonzero(seeds==s) for s in clusters]
    draws=np.random.default_rng(random_seed).integers(len(groups),size=(reps,len(groups)))
    boot=[];tb=[]
    for draw in draws:
        idx=np.concatenate([groups[j] for j in draw]);boot.append(rank_rho(x[idx],y[idx]))
        if tau_intervals:tb.append([[kendalltau(x[idx,i],y[idx,j]).statistic for j in range(3)] for i in range(len(METHODS))])
    boot=np.array(boot);tb=np.array(tb);point=rank_rho(x,y);rows=[];deltas=[]
    for i,method in enumerate(METHODS):
        for j,target in enumerate(['TCR','ACT','UTC']):
            valid=boot[:,i,j][np.isfinite(boot[:,i,j])]
            lo,hi=np.quantile(valid,[.025,.975]) if len(valid) else (np.nan,np.nan)
            row=dict(Method=method,target=target,rho=point[i,j],rho_ci_low=lo,rho_ci_high=hi,
                tau_b=kendalltau(x[:,i],y[:,j]).statistic,n=len(x),seed_clusters=len(clusters),
                valid_bootstrap_replicates=len(valid),reason='' if np.isfinite(point[i,j]) else 'Undefined: constant score or target')
            if tau_intervals:
                v=tb[:,i,j];v=v[np.isfinite(v)];tlo,thi=np.quantile(v,[.025,.975]) if len(v) else (np.nan,np.nan)
                row.update(tau_ci_low=tlo,tau_ci_high=thi)
            rows.append(row)
            if method!='Ours':
                difference=boot[:,-1,j]-boot[:,i,j];difference=difference[np.isfinite(difference)]
                dl,dh=np.quantile(difference,[.025,.975]) if len(difference) else (np.nan,np.nan)
                deltas.append(dict(comparison='Ours - '+method,target=target,delta_rho=point[-1,j]-point[i,j],ci_low=dl,ci_high=dh,valid_replicates=len(difference)))
    return pd.DataFrame(rows),pd.DataFrame(deltas),draws,boot


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--input',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--natural',type=Path)
    args=parser.parse_args();src=args.input.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    code=Path(__file__).parent;files=list(src.rglob('*.csv'))+list(src.rglob('*.gz'))+[src/'config.json',code/'run.py',code/'evaluators.py']
    hashes={str(p):digest(p) for p in files}
    c=json.loads((src/'config.json').read_text());data=pd.read_csv(src/'runs.csv',float_precision='round_trip')
    contracts=pd.read_csv(src/'production_contracts.csv.gz',float_precision='round_trip')
    events=pd.read_csv(src/'task_events.csv.gz',float_precision='round_trip')
    assert len(data)==1080 and not data.duplicated(['case','protocol']).any()
    assert not events.duplicated(['case','protocol','task']).any()
    assert not contracts.duplicated(['case','agent']).any()
    np.testing.assert_allclose((contracts.total_reward-contracts.total_cost)/c['steps'],contracts.U_i,atol=1e-12)
    inputs={};complete=[];alignment=[];signatures=[];ledger_check=[]
    for seed in c['seeds']:
        rng=np.random.default_rng(seed);arr=np.arange(c['steps']);ready=arr+rng.integers(2,5,c['steps']);coord=rng.integers(0,c['population'],c['steps']);components=rng.choice([1,2,3],c['steps'],p=[.2,.4,.4]);rng.permutation(c['population'])
        inputs[seed]=(arr,ready,coord,components)
    eventgroups={k:v.set_index('task') for k,v in events.groupby(['case','protocol'])}
    contractgroups={k:v.sort_values('agent') for k,v in contracts.groupby('case')}
    records=[]
    for row in data.itertuples():
        money=contractgroups[row.case];u=money.U_i.to_numpy();keys=np.rint(u/c['classification_precision']).astype('int64')
        groups=[np.flatnonzero(keys==key) for key in sorted(set(keys))];counts=np.array([len(g) for g in groups]);p=counts/counts.sum();h=-sum(p*np.log2(p));hb=math.log2(math.sqrt(len(u)))
        assert abs(h-row.H)<1e-12 and len(groups)==row.levels
        np.testing.assert_allclose(sum(u),row.P,atol=1e-9)
        legacy=np.bincount(np.searchsorted([-1,0,1,2,3],u/u.mean(),side='right'),minlength=6);lp=legacy[legacy>0]/len(u);legacy_h=-sum(lp*np.log2(lp))
        position={int(agent):(g,i) for g,members in enumerate(groups) for i,agent in enumerate(members)}
        arr,ready,coord,components=inputs[row.seed];observed=eventgroups[(row.case,row.protocol)];availability=np.zeros(c['channels'],dtype=int);replayed={}
        for task in sorted(range(len(arr)),key=lambda t:(ready[t],t)):
            if ready[task]>c['steps']:continue
            g,i=position[int(coord[task])];work=(g+1 if row.protocol=='serial' else 1)+i+1+int(components[task]);channel=int(np.argmin(availability));start=max(int(ready[task]),int(availability[channel]));finish=start+work;availability[channel]=finish
            expected=[int(arr[task]),int(ready[task]),g,i,channel,work,start,finish,max(0,min(finish,c['steps'])-start),finish<=c['steps']]
            actual=observed.loc[task,['arrival','ready','utility_class','member','channel','checks','start','finish','spent','completed']].tolist()
            assert actual==expected,(row.case,row.protocol,task)
            replayed[task]=expected
        assert len(replayed)==len(observed)
        finished=[v for v in replayed.values() if v[-1]];completed=len(finished);act=sum(v[7]-v[0] for v in finished)/completed;spent=sum(v[8] for v in replayed.values());cost=money.total_cost.sum();utc=(cost+spent)/completed
        np.testing.assert_allclose([completed/len(arr),act,utc,spent],[row.TCR,row.ACT,row.UTC,row.platform_cost],atol=1e-12)
        signature=hashlib.sha256(json.dumps(sorted(replayed.items())).encode()).hexdigest()
        signatures.append({'sample_id':row.protocol+':'+row.case,'protocol':row.protocol,'case':row.case,'seed':row.seed,'scale':row.scale,'levels':row.levels,'queue_signature':signature})
        records.append({**row._asdict(),'sample_id':row.protocol+':'+row.case,'workload_id':f'seed_{row.seed}',
            'original_ABM_run':False,'synthetic_queue_execution':True,'queue_signature':signature,'arrivals':len(arr),
            'component_ready_count':len(replayed),'unfinished':len(arr)-completed,'total_cost_numerator':float(cost+spent),
            'original_six_bin_H':legacy_h,'Hbest':hb,'H_side':'below' if h<hb-1e-12 else 'above' if h>hb+1e-12 else 'equal'})
        for task in range(len(arr)):
            v=replayed.get(task)
            complete.append({'sample_id':row.protocol+':'+row.case,'task':task,'arrival':int(arr[task]),'synthetic_ready':int(ready[task]),'coordinator':int(coord[task]),'components':int(components[task]),
                'original_agent_match_event':False,'original_agent_cooperation_event':False,'queue_assigned':v is not None,
                'channel':v[4] if v else np.nan,'checks':v[5] if v else np.nan,'start':v[6] if v else np.nan,'scheduled_finish':v[7] if v else np.nan,
                'completed':v[-1] if v else False,'operations_spent':v[8] if v else 0})
    samples=pd.DataFrame(records);samples.to_csv(out/'all_sample_raw.csv',index=False)
    samples[samples.protocol.eq('serial')].to_csv(out/'primary_sample_raw_540.csv',index=False)
    pd.DataFrame(complete).to_csv(out/'complete_task_journal.csv.gz',index=False,compression='gzip')
    contracts.to_csv(out/'individual_utility_raw.csv',index=False)
    pd.DataFrame(signatures).to_csv(out/'sample_lineage_and_duplicates.csv',index=False)
    metrics=['P','H','TCR','ACT','UTC','revenue','production_cost'];samples.groupby('protocol')[metrics].agg(['min','max','mean','std','nunique']).to_csv(out/'input_outcome_descriptive_statistics.csv')
    samples.groupby(['protocol','H_side']).size().rename('samples').reset_index().to_csv(out/'H_reference_coverage.csv',index=False)
    long_scores=[];weights=[];verifications=[];allstats=[];fairness=[];correlation_matrices=[]
    for protocol in c['protocols']:
        f=samples[samples.protocol.eq(protocol)].reset_index(drop=True);targets=f[['TCR','ACT','UTC']].copy();targets[['ACT','UTC']]*=-1
        for regime in [c['primary_input_regime'],*c['other_input_regimes']]:
            print('Auditing',protocol,regime,flush=True)
            saved=pd.read_csv(src/protocol/regime/'scores.csv',float_precision='round_trip')
            assert not saved.case.duplicated().any() and set(saved.case)==set(f.case)
            scores=saved.set_index('case').loc[f.case,METHODS].reset_index(drop=True)
            alignment.append({'protocol':protocol,'regime':regime,'samples':len(f),'unique_case_ids':saved.case.nunique(),'same_set':True,'id_join_used':True,'ACT_direction':-1,'UTC_direction':-1})
            matrix=f[['revenue','production_cost']].to_numpy();directions=[True,False];names=['revenue','production_cost']
            if regime!='financial_only':
                field,benefit={'financial_plus_H':('H',True),'financial_plus_reference_deviation':('deviation',False),'financial_plus_expected_work':('expected_work',False)}[regime]
                matrix=np.column_stack([matrix,f[field]]);directions.append(benefit);names.append(field)
            for method in ['EWM-TOPSIS','MEREC-CoCoSo','CRITIC-EDAS']:
                computed,w=independent_composite(matrix,directions,method);operator=OPERATORS[method](matrix,directions)
                error=float(np.max(np.abs(computed-scores[method])))
                np.testing.assert_allclose(computed,scores[method],atol=1e-10,rtol=1e-10)
                np.testing.assert_allclose(w,operator.weights,atol=1e-10,rtol=1e-10)
                verifications.append({'protocol':protocol,'regime':regime,'method':method,'max_score_error':error,'raw_feature_rank':np.linalg.matrix_rank(matrix),'unique_feature_rows':len(np.unique(matrix,axis=0))})
                weights.extend({'protocol':protocol,'regime':regime,'method':method,'feature':name,'benefit':benefit,'weight':float(weight)} for name,benefit,weight in zip(names,directions,w))
            np.testing.assert_allclose(scores.Linear,f.P)
            np.testing.assert_allclose(scores.Shannon,f.H)
            np.testing.assert_allclose(scores['Shannon-P'],f.P*f.H/math.log2(100))
            ve=np.exp(abs((.884-f.Hbest)/f.Hbest)-np.abs((f.H-f.Hbest)/f.Hbest))
            np.testing.assert_allclose(scores.Ours,f.P*ve,atol=1e-9)
            for target in targets:
                for method in METHODS:
                    value=spearmanr(scores[method],targets[target]).statistic
                    fairness.append({'protocol':protocol,'regime':regime,'method':method,'target':target,'rho':value,'tau_b':kendalltau(scores[method],targets[target]).statistic})
            for method in METHODS:
                values=scores[method];long_scores.append(pd.DataFrame({'sample_id':f.sample_id,'seed':f.seed,'protocol':protocol,'regime':regime,'method':method,'score':values}))
            if regime==c['primary_input_regime']:
                stats,delta,draws,boot=infer(scores,targets,f.seed.to_numpy(),c['bootstrap_replicates'],c['bootstrap_seed'],tau_intervals=(protocol=='serial'))
                stats['protocol']=protocol;allstats.append(stats);stats.to_csv(out/(protocol+'_seven_method_statistics.csv'),index=False)
                delta.to_csv(out/(protocol+'_paired_correlation_differences.csv'),index=False)
                scores.assign(sample_id=f.sample_id,seed=f.seed).to_csv(out/(protocol+'_seven_method_scores.csv'),index=False)
                pd.DataFrame(np.array(c['seeds'])[draws]).to_csv(out/(protocol+'_bootstrap_seed_draws.csv'),index=False)
                if protocol=='serial':
                    assert np.max(np.abs(boot[:,0,:2]))<1e-12
                    pd.DataFrame({'replicate':range(len(boot)),'Linear_TCR_rho':boot[:,0,0],'Linear_minus_ACT_rho':boot[:,0,1],
                        'Ours_TCR_rho':boot[:,-1,0],'Ours_minus_ACT_rho':boot[:,-1,1]}).to_csv(out/'primary_bootstrap_replicates.csv',index=False)
                scores.corr(method='spearman').to_csv(out/(protocol+'_score_rank_correlations.csv'))
                scores.corr(method='pearson').to_csv(out/(protocol+'_score_value_correlations.csv'))
            # Retain DEA raw efficiency as exclusion evidence, never turn N/A into zero.
            dea=pd.read_csv(src/protocol/regime/'scores.csv',float_precision='round_trip').set_index('case').loc[f.case,'DEA'].to_numpy()
            assert np.all(dea==1.)
    long=pd.concat(long_scores);long.to_csv(out/'all_method_raw_scores.csv',index=False)
    long.groupby(['protocol','regime','method']).score.agg(['count','min','max','mean','std','nunique']).to_csv(out/'score_descriptive_statistics.csv')
    pd.DataFrame(weights).to_csv(out/'baseline_features_and_weights.csv',index=False)
    pd.DataFrame(verifications).to_csv(out/'independent_formula_verification.csv',index=False)
    pd.DataFrame(alignment).to_csv(out/'sample_alignment_and_directions.csv',index=False)
    pd.DataFrame(fairness).to_csv(out/'all_information_regimes_and_counterexample.csv',index=False)
    pd.concat(allstats).to_csv(out/'seven_method_statistics_all_protocols.csv',index=False)
    primary=pd.concat(allstats);primary=primary[primary.protocol.eq('serial')];wide=[]
    for method in METHODS:
        row={'Method':method}
        for target in ['TCR','ACT','UTC']:
            t=primary[(primary.Method==method)&primary.target.eq(target)].iloc[0]
            for key in ['rho','rho_ci_low','rho_ci_high','tau_b','tau_ci_low','tau_ci_high','n','seed_clusters','reason']:row[target+'_'+key]=t[key]
        wide.append(row)
    pd.DataFrame(wide).to_csv(out/'final_seven_method_comparison.csv',index=False)
    natural_status='Not supplied'
    if args.natural:
        natural_status=natural_supplement(args.natural.resolve(),out,c)
    finding={'primary_samples':540,'seeds':20,'settings_per_seed':27,'original_ABM_runs':0,
        'primary_unique_queue_executions':samples[samples.protocol.eq('serial')].queue_signature.nunique(),
        'P_min':98.,'P_max':102.,'P_mean':100.,'P_sample_std':float(samples[samples.protocol.eq('serial')].P.std()),'P_unique_values':[98,100,102],
        'Linear_zero_reason':'Balanced repetition of identical TCR/ACT at each financial scale, not undefined-to-zero replacement',
        'DEA_exclusion':'Financial revenue=5*production_cost for every sample, forcing all input-oriented CCR efficiencies to one; score variance zero',
        'direct_target_score_leakage_found':False,'independent_external_validation':False,
        'structural_theory_alignment':'H=log2(m); expected serial query work=(m+100/m+2)/2+E[components], minimized at m=10; VE also peaks at m=10',
        'source_original_agent_matching_events':False,'source_original_agent_cooperation_events':False,
        'production_ready_events':'Synthetic arrival+uniform integer2..4, not completed tasks from the original ABM',
        'natural_supplement':natural_status,'source_files_modified':False,
        'baseline_scoring_flows_independently_verified':len(verifications),'DEA_removed_only_from_final_audited_comparison':True}
    (out/'findings.json').write_text(json.dumps(finding,indent=2)+'\n')
    assert all(digest(path)==value for path,value in hashes.items())
    (out/'provenance.json').write_text(json.dumps({'source_hashes':hashes,'audit_code_sha256':digest(__file__),'decision_model_or_hyperparameters_changed':False},indent=2)+'\n')


def natural_supplement(source,out,c):
    """Existing repaired natural dynamics; explicitly not an unmodified paper rerun."""
    runs=pd.read_csv(source/'runs.csv',float_precision='round_trip');orders=pd.read_csv(source/'orders.csv');events=pd.read_csv(source/'lifecycle_events.csv');costs=pd.read_csv(source/'operating_cost_events.csv')
    outcomes=[]
    for r in runs.itertuples():
        o=orders[orders.run_id.eq(r.run_id)&orders.arrival_step.ge(0)&orders.arrival_step.lt(300)]
        done=o[o.completion_step.notna()&o.completion_step.le(300)]
        journal=events[events.run_id.eq(r.run_id)&events.event.eq('completion')&events.step.le(300)]
        assert not journal.order_id.duplicated().any() and set(done.order_id)==set(journal.order_id)
        total=costs[costs.run_id.eq(r.run_id)].amount.sum()
        outcomes.append(dict(sample_id=r.run_id,seed=r.seed,TCR=len(done)/len(o),ACT=(done.completion_step-done.arrival_step).mean(),UTC=total/len(done),arrival_count=len(o),completed_count=len(done)))
    f=runs.merge(pd.DataFrame(outcomes),left_on=['run_id','seed'],right_on=['sample_id','seed'],validate='one_to_one',suffixes=('','_audit'))
    scores=pd.DataFrame({'Linear':f.P,'Shannon':f.H,'Shannon-P':f.P*f.H/math.log2(6),'Ours':f.U_sys})
    matrix=f[['gross_reward','processing_cost','other_cost']].to_numpy()
    for method in ['EWM-TOPSIS','MEREC-CoCoSo','CRITIC-EDAS']:scores[method]=OPERATORS[method](matrix,[True,False,False]).scores
    targets=f[['TCR','ACT','UTC']].copy();targets[['ACT','UTC']]*=-1
    stats,delta,_,_=infer(scores,targets,f.seed.to_numpy(),c['bootstrap_replicates'],c['bootstrap_seed'])
    f.to_csv(out/'natural_evolution_supplement_raw.csv',index=False)
    scores.assign(sample_id=f.sample_id,seed=f.seed).to_csv(out/'natural_evolution_supplement_scores.csv',index=False)
    stats.to_csv(out/'natural_evolution_supplement_statistics.csv',index=False);delta.to_csv(out/'natural_evolution_supplement_paired_differences.csv',index=False)
    meta={'scope':'Archived 60 natural-dynamics runs, 20 paired seeds, N20. Lifecycle and price repairs were enabled; not untouched published trajectories.',
        'source':str(source),'source_hashes':{n:digest(source/n) for n in ['runs.csv','orders.csv','lifecycle_events.csv','operating_cost_events.csv','manifest.json']}}
    (out/'natural_evolution_provenance.json').write_text(json.dumps(meta,indent=2)+'\n')
    return meta['scope']


if __name__=='__main__':main()
