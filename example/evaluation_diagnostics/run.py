"""Chronological/cash reconciliation and all demand-matched productivity pairs."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

METHODS=['Linear','Shannon','Shannon-P','EWM-TOPSIS','MEREC-CoCoSo','CRITIC-EDAS','Ours']
KINDS=['A','B','C','AB','AC','BC','ABC']


def load(path):
    return pd.read_csv(path,dtype={'order_id':'string','agent_id':'string'})


def candidates(runs, demand, config):
    """No score or outcome information is read to select pairs."""
    pairs=[]
    for i in range(len(runs)):
        a=runs.iloc[i]
        for j in range(i+1,len(runs)):
            b=runs.iloc[j]
            if any(a[c]!=b[c] for c in config['same_conditions']):continue
            gap=abs(a.P-b.P)/max(abs(a.P),abs(b.P),1e-12)
            if gap>config['relative_productivity_gap_max']:continue
            composition=max(abs(demand.iloc[i][k]-demand.iloc[j][k]) for k in KINDS)
            if composition>config['task_type_proportion_absolute_gap_max']:continue
            av,bv=demand.iloc[i].mean_bonus,demand.iloc[j].mean_bonus
            pricegap=abs(av-bv)/max(abs(av),abs(bv),1e-12)
            if pricegap>config['relative_mean_bonus_gap_max']:continue
            pairs.append(dict(first_index=i,second_index=j,first=a.run_id,second=b.run_id,
                first_seed=int(a.seed),second_seed=int(b.seed),scope='same_seed' if a.seed==b.seed else 'cross_seed',
                relative_P_gap=gap,maximum_type_proportion_gap=composition,relative_mean_bonus_gap=pricegap))
    return pd.DataFrame(pairs)


def weighted_summary(correct, ties, outcomes, weights):
    valid=(~outcomes)[None,:]*weights
    den=valid.sum(axis=1)
    accuracy=np.divide(valid@correct,den[:,None],out=np.full((len(weights),len(METHODS)),np.nan),where=den[:,None]>0)
    tie_rate=np.divide(valid@ties,den[:,None],out=np.full_like(accuracy,np.nan),where=den[:,None]>0)
    return accuracy,tie_rate


def phase_valid(frame, cutoff, category=None, allowed_endpoint=None):
    """The original step ends after increment then RL contract booking."""
    valid=frame.step.between(0,cutoff)
    endpoint=frame.step.eq(cutoff)
    if category is None:
        valid &= ~endpoint
    else:
        valid &= ~endpoint | frame[category].eq(allowed_endpoint)
    return bool(valid.all())


def physical_audit(root,runs):
    records=[];demand=[]
    for r in runs.itertuples():
        folder=root/r.run_id
        orders=load(folder/'orders.csv.gz');events=load(folder/'lifecycle_events.csv.gz')
        costs=load(folder/'operating_cost_events.csv.gz');revenues=load(folder/'realized_revenues.csv.gz')
        books=load(folder/'bookings.csv.gz');agents=load(folder/'agents.csv')
        violations=[]
        def check(value,message):
            if not value:violations.append(message)
        arrivals=events.loc[events.event.eq('arrival')].set_index('order_id')
        matches=events.loc[events.event.eq('match')].set_index('order_id')
        starts=events.loc[events.event.eq('service_start')].set_index(['order_id','agent_id'])
        done=events.loc[events.event.eq('service_completion')].set_index(['order_id','agent_id'])
        check(not starts.index.duplicated().any(),'duplicate_contract_start')
        check(not done.index.duplicated().any(),'duplicate_service_completion')
        check(set(arrivals.index)==set(orders.order_id),'arrival_set_mismatch')
        check(phase_valid(events,r.steps,'event','service_start'),'invalid_lifecycle_phase')
        check(phase_valid(costs,r.steps,'category','processing'),'invalid_cash_cost_phase')
        check(phase_valid(revenues,r.steps),'invalid_revenue_phase')
        for o in orders.itertuples():
            check(arrivals.loc[o.order_id,'step']==o.arrival_step,'arrival_timestamp_mismatch')
            if pd.notna(o.match_step):check(o.match_step>=o.arrival_step,'match_before_arrival')
            if pd.notna(o.completion_step):check(o.completion_step>=o.match_step,'completion_before_match')
        for (oid,aid),start in starts.iterrows():
            check(oid in matches.index and start.step>=matches.loc[oid,'step'],'start_before_match')
        check(set(done.index).issubset(set(starts.index)),'completion_without_start')
        aligned=starts.loc[done.index]
        check((done.step.to_numpy()>=aligned.step.to_numpy()).all(),'service_completion_before_start')
        # Actual cash balances are an independent reconciliation, not a cost definition.
        initial=pd.Series({str(x['id']):x['energy'] for x in json.loads((folder/'exogenous.json').read_text())['initial_services']})
        final=agents.set_index('agent_id').energy
        spent=costs.groupby('agent_id').amount.sum().reindex(final.index,fill_value=0)
        earned=revenues.groupby('agent_id').amount.sum().reindex(final.index,fill_value=0)
        balance=initial.reindex(final.index)-spent+earned-final
        error=abs(balance).max();check(error<1e-7,'cash_balance_mismatch')
        positive=books.loc[books.booked_reward.gt(0)].copy()
        keys=pd.MultiIndex.from_frame(positive[['order_id','agent_id']])
        check(not keys.duplicated().any(),'duplicate_positive_booking')
        check(set(keys)==set(starts.index),'booking_start_set_mismatch')
        realized_mask=keys.isin(done.index)
        pending=positive.loc[~realized_mask,'booked_reward'].sum()
        reconcile=positive.booked_reward.sum()-revenues.amount.sum()-pending
        check(abs(reconcile)<1e-7,'booked_realized_pending_mismatch')
        check(np.isclose(agents.U_i.sum(),r.P),'personal_utility_P_mismatch')
        completed=orders.completion_step.notna() & orders.completion_step.lt(r.steps)
        np.testing.assert_allclose([completed.mean(),(orders.loc[completed,'completion_step']-orders.loc[completed,'arrival_step']).mean(),costs.amount.sum()/completed.sum()], [r.TCR,r.ACT,r.UTC],rtol=1e-10)
        records.append(dict(run_id=r.run_id,seed=r.seed,violations=';'.join(sorted(set(violations))),
            max_cash_balance_error=error,arrivals=len(orders),starts=len(starts),service_completions=len(done),
            pending_contracts=int((~realized_mask).sum()),
            endpoint_contract_starts=int((events.event.eq('service_start') & events.step.eq(r.steps)).sum()),
            endpoint_processing_cost=float(costs.loc[costs.step.eq(r.steps),'amount'].sum()),
            booked_reward=positive.booked_reward.sum(),
            pending_booked_reward=pending,pending_reward_fraction=pending/positive.booked_reward.sum(),
            realized_reward=revenues.amount.sum(),booking_reconciliation_error=reconcile,
            maximum_physical_event_step=events.step.max(),maximum_booking_step=books.step.max()))
        mix=orders.required_types.value_counts(normalize=True)
        demand.append(dict(run_id=r.run_id,mean_bonus=orders.bonus.mean(),**{k:mix.get(k,0.) for k in KINDS}))
    return pd.DataFrame(records),pd.DataFrame(demand)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--input',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();root=args.input.resolve();out=args.output.resolve();out.mkdir(exist_ok=False)
    cfg=json.loads(Path(__file__).with_name('protocol.json').read_text());(out/'protocol.json').write_text(json.dumps(cfg,indent=2)+'\n')
    runs=pd.read_csv(root/'analysis/sample_raw.csv').reset_index(drop=True)
    audit,demand=physical_audit(root,runs);audit.to_csv(out/'physical_reconciliation.csv',index=False);demand.to_csv(out/'demand_composition.csv',index=False)
    pairs=candidates(runs,demand,cfg);pairs.to_csv(out/'all_eligible_pairs.csv',index=False)
    allrows=[];diffs=[];detail=[]
    seeds=np.sort(runs.seed.unique());pos={s:i for i,s in enumerate(seeds)}
    draws=np.random.default_rng(cfg['bootstrap_seed']).integers(len(seeds),size=(cfg['bootstrap_replicates'],len(seeds)))
    multiplicities=np.array([np.bincount(d,minlength=len(seeds)) for d in draws])
    pd.DataFrame(seeds[draws]).to_csv(out/'bootstrap_seed_draws.csv',index=False)
    for label in cfg['observation_versions']:
        scope=root/'measurement_sensitivity'/label
        scores=pd.read_csv(scope/'financial_plus_H/scores.csv')
        obs=pd.read_csv(scope/'sample_observations.csv')
        assert scores.run_id.tolist()==obs.run_id.tolist()==runs.run_id.tolist()
        for pair_scope in cfg['pair_scopes']:
            p=pairs.loc[pairs.scope.eq(pair_scope)].copy()
            ia=p.first_index.to_numpy(int);ib=p.second_index.to_numpy(int)
            # Condition on differing observed organization states, for this measurement only.
            p=p.loc[(abs(obs.VE.to_numpy()[ia]-obs.VE.to_numpy()[ib])>1e-12)]
            ia=p.first_index.to_numpy(int);ib=p.second_index.to_numpy(int)
            if not len(p):continue
            si=np.array([pos[s] for s in p.first_seed]);sj=np.array([pos[s] for s in p.second_seed])
            # Same-seed conditions stay together once per drawn cluster. Cross-seed edges
            # have product multiplicities. Original self-cluster cross edges stay excluded.
            weights=multiplicities[:,si] if pair_scope=='same_seed' else multiplicities[:,si]*multiplicities[:,sj]
            pred=np.sign(scores[METHODS].to_numpy()[ia]-scores[METHODS].to_numpy()[ib])
            for target,direction in [('TCR',1),('ACT',-1),('UTC',-1)]:
                truth=np.sign((runs[target].to_numpy()[ia]-runs[target].to_numpy()[ib])*direction)
                correct=(pred==truth[:,None]) & (pred!=0) & (truth[:,None]!=0)
                ties=pred==0;outcomes=truth==0
                point,tiepoint=weighted_summary(correct,ties,outcomes,np.ones((1,len(p))))
                boot,_=weighted_summary(correct,ties,outcomes,weights)
                for k,method in enumerate(METHODS):
                    vals=boot[:,k];vals=vals[np.isfinite(vals)];lo,hi=np.quantile(vals,[.025,.975]) if len(vals) else [np.nan,np.nan]
                    allrows.append(dict(measurement=label,scope=pair_scope,method=method,target=target,pairs=len(p),
                        seed_clusters=len(set(p.first_seed)|set(p.second_seed)),correct=int(correct[:,k].sum()),
                        prediction_ties=int(ties[:,k].sum()),outcome_ties=int(outcomes.sum()),accuracy=point[0,k],ci_low=lo,ci_high=hi,
                        valid_bootstrap_replicates=len(vals),post_hoc=True))
                    if method!='Ours':
                        dd=boot[:,-1]-boot[:,k];dd=dd[np.isfinite(dd)]
                        dl,dh=np.quantile(dd,[.025,.975]) if len(dd) else [np.nan,np.nan]
                        diffs.append(dict(measurement=label,scope=pair_scope,target=target,comparison='Ours - '+method,
                            accuracy_difference=point[0,-1]-point[0,k],ci_low=dl,ci_high=dh,valid_bootstrap_replicates=len(dd)))
                    for rownum,pr in enumerate(p.itertuples()):
                        detail.append(dict(measurement=label,scope=pair_scope,first=pr.first,second=pr.second,method=method,target=target,
                            prediction_sign=int(pred[rownum,k]),outcome_sign=int(truth[rownum]),correct=bool(correct[rownum,k]),
                            prediction_tie=bool(ties[rownum,k]),outcome_tie=bool(outcomes[rownum])))
    pd.DataFrame(allrows).to_csv(out/'pair_accuracy.csv',index=False)
    pd.DataFrame(diffs).to_csv(out/'paired_accuracy_differences.csv',index=False)
    pd.DataFrame(detail).to_csv(out/'all_pair_judgments.csv.gz',index=False)
    summary=dict(status='passed' if audit.violations.eq('').all() else 'violations_detected',run_count=len(runs),
        seed_clusters=len(seeds),all_measurements_retained=True,physical_runs_changed=False,new_simulations=0,
        post_hoc=True,eligible_pair_counts=pairs.scope.value_counts().to_dict(),
        maximum_cash_balance_error=float(audit.max_cash_balance_error.max()),
        pending_reward_fraction_mean=float(audit.pending_reward_fraction.mean()),
        interpretation='Within-study mechanism diagnosis, not independent confirmation or scenario/model optimization')
    (out/'VALIDATION.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
