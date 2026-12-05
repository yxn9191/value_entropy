"""Recompute inputs, all retained scores and seed-level statistics from trajectories."""
import argparse,itertools,json,math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr,kendalltau
from base.utils.env_reward import get_self_utility,H_t,H_b,get_vge
from .common import save_json,sha256
from .composites import merec_cocoso,critic_edas
from .lopcow_marcos import lopcow_marcos

METHODS=['Linear','Shannon','Shannon-P','MEREC-CoCoSo','CRITIC-EDAS','LOPCOW-MARCOS','Ours']
PANELS=['financial_plus_H','profit_loss_plus_H','profit_loss_plus_reference_deviation','operational_reference']
PRIMARY=PANELS[2]
METRICS=[('TCR',1),('ACT',-1),('UTC',-1)]


def rho_tau(x,y):
    x,y=np.asarray(x,float),np.asarray(y,float)
    if not np.isfinite(x).all() or not np.isfinite(y).all() or len(np.unique(x))<2 or len(np.unique(y))<2:
        return np.nan,np.nan
    return float(spearmanr(x,y).statistic),float(kendalltau(x,y,variant='b').statistic)


def input_matrix(data,panel):
    if panel=='financial_plus_H':
        cols=['current_booked_revenue','current_booked_processing','current_booked_movement','current_booked_operating','H']
        return data[cols].copy(),[True,False,False,False,True]
    x=pd.DataFrame(dict(gain=data.P.clip(lower=0),loss=(-data.P).clip(lower=0)))
    flags=[True,False]
    if panel=='profit_loss_plus_H':x['H']=data.H;flags.append(True)
    else:x['reference_deviation']=abs(data.H-data.H_best)/data.H_best;flags.append(False)
    if panel=='operational_reference':
        for col,flag in [('broker_capacity',True),('directory_profile',False),('provider_profile',False)]:
            x[col]=data[col];flags.append(flag)
    assert not set(x)&{'TCR','ACT','UTC','Ours','VE'}
    return x,flags


def score(data,panel):
    inputs,flags=input_matrix(data,panel)
    scores=pd.DataFrame(dict(run_id=data.run_id,Linear=data.P,Shannon=data.H,
      **{'Shannon-P':data.P*data.H/np.log2(data.category_count)},Ours=data.P*data.VE))
    weights=[];diagnostics={}
    for name,operator in [('MEREC-CoCoSo',merec_cocoso),('CRITIC-EDAS',critic_edas),('LOPCOW-MARCOS',lopcow_marcos)]:
        result=operator(inputs.to_numpy(),flags);scores[name]=result.scores;diagnostics[name]=result.diagnostics
        for criterion,benefit,value in zip(inputs,flags,result.weights):
            weights.append(dict(method=name,criterion=criterion,benefit=benefit,weight=value))
    return scores[['run_id']+METHODS],inputs,pd.DataFrame(weights),diagnostics


def paper_markdown(table):
    lines=['# External criterion agreement','',
      '| Method | TCR Spearman | -ACT Spearman | -UTC Spearman |',
      '| --- | ---: | ---: | ---: |']
    for method in METHODS:
        cells=[]
        row=table[table.method.eq(method)].iloc[0]
        for metric,_ in METRICS:
            cell=f'{row[metric+"_mean"]:.3f} +/- {row[metric+"_std"]:.3f}'
            if row[metric+'_mean']==table[metric+'_mean'].max():cell=f'**{cell}**'
            cells.append(cell)
        lines.append('| '+method+' | '+' | '.join(cells)+' |')
    lines.extend(['','Mean +/- sample SD across seeds 13400-13419; 15 cases per seed, 300 physical runs.',
      'Scores and composite weights are fitted once on all 300 calibration inputs; correlations are then computed separately within each seed.',
      'Bold marks the largest mean among the listed methods, without implying statistical significance.',
      'TCR: actual timely completed parent tasks / arrivals. ACT: mean arrival-to-completion time among completed tasks. UTC: actual future total cost / completed tasks.',
      'ACT and UTC are negated before correlation; every column is higher-is-better.',
      'The LOPCOW-MARCOS raw ratio stage uses a relative positive floor of 1e-8 for zero inputs; sensitivities are retained.',''])
    return '\n'.join(lines)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',type=Path,default=Path('results/paper20/trajectories'))
    ap.add_argument('--audit',type=Path,default=Path('results/paper20/audit'))
    ap.add_argument('--output',type=Path,default=Path('results/paper20/analysis'))
    a=ap.parse_args();root=a.input.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    verified=json.loads((a.audit/'VALIDATION.json').read_text());assert verified['status']=='passed' and verified['physical_runs']==300
    checks=pd.read_csv(a.audit/'case_checks.csv',float_precision='round_trip').set_index('run_id')
    cfg=json.loads((root/'frozen_config.json').read_text());runs=pd.read_csv(root/'runs.csv',float_precision='round_trip')
    rows=[];agentrows=[];hashes={}
    for row in runs.itertuples():
        folder=root/row.run_id
        snapshot=pd.read_csv(folder/'calibration_agents.csv',float_precision='round_trip')
        prefix=pd.read_csv(folder/'calibration_bookings.csv.gz',float_precision='round_trip')
        prof=pd.read_csv(folder/'independent_operation_profile.csv',float_precision='round_trip')
        matrix={str(t):{} for t in range(cfg['calibration_ticks']+1)}
        for book in prefix.itertuples():matrix.setdefault(str(book.step),{})[str(book.agent_id)]=[book.booked_reward,book.booked_cost]
        utilities=[get_self_utility(matrix,int(aid),cfg['calibration_ticks'],gamma=1) for aid in snapshot.agent_id]
        np.testing.assert_allclose(utilities,snapshot.U_i,rtol=1e-13,atol=1e-13)
        p=sum(utilities);mean=p/len(utilities)
        label=checks.loc[row.run_id]
        common=dict(run_id=row.run_id,seed=row.seed,grades=row.grades,resource_class=row.resource_class,
          population=len(utilities),P=p,H_best=H_b(len(utilities)),
          TCR=label.actual_TCR,ACT=label.actual_ACT,UTC=label.actual_UTC,
          current_booked_revenue=prefix.booked_reward.sum(),current_booked_processing=prefix.booked_processing.sum(),
          current_booked_movement=prefix.booked_movement.sum(),current_booked_operating=prefix.booked_operating.sum(),
          broker_capacity=cfg['broker_operations_per_tick']*row.resource_class,
          directory_profile=prof.directory_units.mean(),provider_profile=prof.provider_units.mean())
        for profile,edges in [('centered_eighth',cfg['relative_grid_edges']),('native_six',[-1,0,1,2,3]),
                              ('centered_quarter',[1-.125+i*.25 for i in range(-12,13)])]:
            counts=np.bincount(np.searchsorted(edges,np.array(utilities)/mean,side='right'),minlength=len(edges)+1).tolist()
            rows.append(dict(common,profile=profile,H=H_t(counts),VE=get_vge(counts),category_count=len(counts),niche_counts=json.dumps(counts)))
        for aid,ui in zip(snapshot.agent_id,utilities):agentrows.append(dict(run_id=row.run_id,agent_id=aid,U_i=ui))
        for name in ['calibration_agents.csv','calibration_bookings.csv.gz','independent_operation_profile.csv']:
            hashes[str((folder/name).relative_to(root))]=sha256(folder/name)
    data=pd.DataFrame(rows);data.to_csv(out/'all_observations.csv',index=False)
    pd.DataFrame(agentrows).to_csv(out/'calibration_agent_utilities.csv',index=False)
    seed_stats=[];pooled_stats=[];all_weights=[];coverage=[];sensitivity=[];primary_samples=None
    for profile,g0 in data.groupby('profile',sort=False):
        g=g0.reset_index(drop=True)
        coverage.append(dict(profile=profile,physical_runs=len(g),seed_clusters=g.seed.nunique(),
          P_min=g.P.min(),P_max=g.P.max(),P_mean=g.P.mean(),P_std=g.P.std(),P_unique=g.P.nunique(),
          H_min=g.H.min(),H_max=g.H.max(),H_best=g.H_best.iloc[0],
          below=int(g.H.lt(g.H_best).sum()),at=int(g.H.eq(g.H_best).sum()),above=int(g.H.gt(g.H_best).sum())))
        for panel in PANELS:
            scores,inputs,weights,diag=score(g,panel);dest=out/profile/panel;dest.mkdir(parents=True)
            samples=pd.concat([g,scores[METHODS]],axis=1)
            samples.to_csv(dest/'samples_and_scores.csv',index=False)
            inputs.insert(0,'run_id',g.run_id);inputs.to_csv(dest/'inputs.csv',index=False)
            weights.to_csv(dest/'weights.csv',index=False);save_json(dest/'diagnostics.json',diag)
            all_weights.extend([dict(profile=profile,panel=panel,**row) for row in weights.to_dict('records')])
            for method in METHODS:
                for metric,sign in METRICS:
                    rho,tau=rho_tau(samples[method],sign*samples[metric])
                    pooled_stats.append(dict(profile=profile,panel=panel,method=method,metric=metric,rho=rho,tau_b=tau))
            for seed,s in samples.groupby('seed'):
                assert len(s)==15
                for method in METHODS:
                    for metric,sign in METRICS:
                        rho,tau=rho_tau(s[method],sign*s[metric])
                        seed_stats.append(dict(profile=profile,panel=panel,seed=int(seed),method=method,metric=metric,rho=rho,tau_b=tau))
            if profile=='centered_eighth' and panel==PRIMARY:primary_samples=samples
            raw=inputs.drop(columns='run_id').to_numpy();_,flags=input_matrix(g,panel)
            for label,floor,ddof in [('strict',None,1),('floor_1e-6',1e-6,1),('floor_1e-8',1e-8,1),('floor_1e-10',1e-10,1),('ddof0',1e-8,0)]:
                alternate=lopcow_marcos(raw,flags,floor=floor,ddof=ddof)
                agreement=rho_tau(samples['LOPCOW-MARCOS'],alternate.scores)[0]
                for metric,sign in METRICS:
                    per=[rho_tau(alternate.scores[g.seed.eq(seed)],sign*g.loc[g.seed.eq(seed),metric])[0] for seed in sorted(g.seed.unique())]
                    valid=np.array(per)[np.isfinite(per)]
                    sensitivity.append(dict(profile=profile,panel=panel,variant=label,metric=metric,
                      rho_mean=valid.mean() if len(valid) else np.nan,rho_std=valid.std(ddof=1) if len(valid)>1 else np.nan,
                      valid_seeds=len(valid),rank_agreement=agreement))
    seed_stats=pd.DataFrame(seed_stats);seed_stats.to_csv(out/'per_seed_correlations.csv',index=False)
    pd.DataFrame(pooled_stats).to_csv(out/'pooled_correlations.csv',index=False)
    pd.DataFrame(all_weights).to_csv(out/'all_weights.csv',index=False)
    pd.DataFrame(coverage).to_csv(out/'entropy_and_productivity_coverage.csv',index=False)
    pd.DataFrame(sensitivity).to_csv(out/'lopcow_numerical_sensitivity.csv',index=False)
    summary=[]
    for keys,g in seed_stats.groupby(['profile','panel','method','metric'],sort=False):
        summary.append(dict(zip(['profile','panel','method','metric'],keys),
          rho_mean=g.rho.mean(),rho_std=g.rho.std(ddof=1),tau_b_mean=g.tau_b.mean(),tau_b_std=g.tau_b.std(ddof=1),
          valid_seeds=int(g.rho.notna().sum()),total_seeds=len(g)))
    summary=pd.DataFrame(summary);summary.to_csv(out/'all_mean_std.csv',index=False)
    main=summary[summary.profile.eq('centered_eighth')&summary.panel.eq(PRIMARY)]
    assert main.valid_seeds.eq(20).all()
    table=[]
    for method in METHODS:
        row=dict(method=method,seed_clusters=20,physical_runs=300)
        for metric,_ in METRICS:
            point=main[main.method.eq(method)&main.metric.eq(metric)].iloc[0]
            row[metric+'_mean']=point.rho_mean;row[metric+'_std']=point.rho_std
        table.append(row)
    table=pd.DataFrame(table);table.to_csv(out/'paper_table.csv',index=False)
    (out/'paper_table.md').write_text(paper_markdown(table))
    primary_samples.to_csv(out/'primary_samples_and_scores.csv',index=False)
    delta=[]
    for method in METHODS[:-1]:
        for metric,_ in METRICS:
            g=seed_stats[seed_stats.profile.eq('centered_eighth')&seed_stats.panel.eq(PRIMARY)&seed_stats.metric.eq(metric)]
            pivot=g.pivot(index='seed',columns='method',values='rho');values=pivot.Ours-pivot[method]
            delta.append(dict(comparison='Ours - '+method,metric=metric,mean=values.mean(),std=values.std(ddof=1),seed_clusters=20))
    pd.DataFrame(delta).to_csv(out/'paired_seed_differences.csv',index=False)
    for p,h in hashes.items():assert sha256(root/p)==h
    save_json(out/'VALIDATION.json',dict(status='passed',primary_runs=300,seed_clusters=20,
      seeds=list(range(13400,13420)),methods=METHODS,all_individual_utilities_recomputed=True,
      all_targets_from_verified_actual_events=True,no_targets_in_scoring_features=True,
      all_four_information_panels_retained=True,all_three_niche_sensitivities_retained=True,
      original_utility_and_value_entropy_functions_unmodified=True,mean_std_is_across_seed_correlations=True,
      full_cohort_scoring_not_per_seed_refitting=True,undefined_correlations_not_replaced_by_zero=True))
    print(table.to_string(index=False),flush=True)


if __name__=='__main__':main()
