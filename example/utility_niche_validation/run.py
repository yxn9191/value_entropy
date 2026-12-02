"""Run the frozen utility-class mechanism experiment; no score controls behavior."""
import argparse
import gzip
import heapq
import json
import math
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd
from scipy.stats import rankdata, kendalltau

from evaluators import OPERATORS


METHODS = ['Linear', 'Shannon', 'Shannon-P', 'DEA', 'EWM-TOPSIS', 'MEREC-CoCoSo', 'CRITIC-EDAS', 'Ours']


def utility_classes(rewards, costs, duration, precision):
    utility = (np.asarray(rewards)-np.asarray(costs))/duration
    keys = np.rint(utility/precision).astype(np.int64)
    groups = [np.flatnonzero(keys == key).tolist() for key in sorted(set(keys))]
    return utility, groups


def entropy(groups):
    sizes = np.array([len(g) for g in groups], float)
    p = sizes/sizes.sum()
    return float(-np.sum(p*np.log2(p)))


def deliver(arrivals, ready, coordinators, components, groups, channels, cutoff, protocol):
    location = {agent: (i, j) for i, group in enumerate(groups) for j, agent in enumerate(group)}
    queue = [(0, channel) for channel in range(channels)]
    heapq.heapify(queue)
    records = []
    for task in sorted(range(len(arrivals)), key=lambda t: (ready[t], t)):
        if ready[task] > cutoff:
            continue
        group, member = location[int(coordinators[task])]
        checks = (group+1 if protocol == 'serial' else 1)+member+1+int(components[task])
        free, channel = heapq.heappop(queue)
        start = max(int(ready[task]), free)
        finish = start+checks
        heapq.heappush(queue, (finish, channel))
        records.append((task, int(arrivals[task]), int(ready[task]), group, member, channel, checks,
            start, finish, max(0, min(finish, cutoff)-start), finish <= cutoff))
    completed = [row for row in records if row[-1]]
    return records, {'TCR':len(completed)/len(arrivals),
        'ACT':float(np.mean([row[8]-row[1] for row in completed])) if completed else np.nan,
        'platform_cost':sum(row[9] for row in records), 'completed':len(completed)}


def correlations(scores, targets, seeds, replicates, random_seed):
    x, y = np.asarray(scores, float), np.asarray(targets, float)
    n = len(x)
    def rho(a, b):
        ar, br = rankdata(a, axis=0), rankdata(b, axis=0)
        ar -= ar.mean(axis=0); br -= br.mean(axis=0)
        den = np.sqrt((ar*ar).sum(axis=0)[:,None]*(br*br).sum(axis=0)[None,:])
        return np.divide(ar.T@br, den, out=np.full((ar.shape[1],br.shape[1]),np.nan), where=den>0)
    point = rho(x,y)
    clusters = np.unique(seeds)
    groups = [np.flatnonzero(seeds == s) for s in clusters]
    rng = np.random.default_rng(random_seed)
    boot = np.array([rho(x[idx],y[idx]) for idx in
        (np.concatenate([groups[j] for j in draw]) for draw in rng.integers(len(groups),size=(replicates,len(groups))))])
    rows, differences = [], []
    for i, method in enumerate(METHODS):
        for j, target in enumerate(['TCR','ACT','UTC']):
            lo,hi = np.quantile(boot[:,i,j],[.025,.975])
            rows.append({'Method':method,'target':target,'rho':point[i,j], 'rho_ci_low':lo,'rho_ci_high':hi,
                'tau_b':kendalltau(x[:,i],y[:,j]).statistic,'n':n,'seed_clusters':len(clusters), 'reason': '' if np.isfinite(point[i,j]) else 'Constant score or target; correlation undefined'})
            if method != 'Ours':
                lo,hi = np.quantile(boot[:,-1,j]-boot[:,i,j],[.025,.975])
                differences.append({'comparison':'Ours - '+method,'target':target,
                    'delta_rho':point[-1,j]-point[i,j],'ci_low':lo,'ci_high':hi})
    return pd.DataFrame(rows),pd.DataFrame(differences)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    config_path = Path(__file__).with_name('config.json')
    c = json.loads(config_path.read_text())
    out = args.output.resolve(); out.mkdir(parents=True,exist_ok=False)
    (out/'config.json').write_bytes(config_path.read_bytes())
    records, contracts, task_rows = [], [], []
    n,T = c['population'],c['steps']
    for seed in c['seeds']:
        rng = np.random.default_rng(seed)
        arrivals = np.arange(T)
        ready = arrivals+rng.integers(2,5,T)
        coordinators = rng.integers(0,n,T)
        components = rng.choice([1,2,3],T,p=[.2,.4,.4])
        permutation = rng.permutation(n)
        for scale in c['productivity_scales']:
            for levels in c['utility_levels']:
                # Recurring production contracts pay actual utility tiers.
                # The centered fee schedule holds aggregate productivity fixed.
                rates = np.empty(n)
                tiers = np.linspace(-.2,.2,levels) if levels > 1 else np.array([0.])
                for grade in range(levels):
                    rates[permutation[grade*(n//levels):(grade+1)*(n//levels)]] = scale*(1+tiers[grade])
                costs = np.full(n,.25*scale*T)
                rewards = (rates+.25*scale)*T
                u,groups = utility_classes(rewards,costs,T,c['classification_precision'])
                assert len(groups) == levels
                assert abs(u.sum()-100*scale)<1e-9
                h = entropy(groups); hb = math.log2(math.sqrt(n))
                # Preserve analytically exact reciprocal-class ties.
                canonical_h = math.log2(min(levels,n//levels))
                ve = math.exp(abs((c['H0']-hb)/hb)-abs((canonical_h-hb)/hb))
                raw_ve = math.exp(abs((c['H0']-hb)/hb)-abs((h-hb)/hb))
                assert abs(ve-raw_ve)<1e-12
                case = f's{seed}_p{scale:.2f}_k{levels}'
                for agent in range(n):
                    contracts.append((case,agent,0,T,T,float(rewards[agent]),float(costs[agent]),float(u[agent])))
                for protocol in c['protocols']:
                    events,business = deliver(arrivals,ready,coordinators,components,groups,c['channels'],T,protocol)
                    for event in events: task_rows.append((case,protocol,*event))
                    business['UTC'] = (float(costs.sum())+business['platform_cost'])/business['completed']
                    records.append({'case':case,'seed':seed,'scale':scale,'levels':levels,'protocol':protocol,
                        'P':round(math.fsum(u),10),'H':h,'VE':ve,'deviation':abs(canonical_h-hb)/hb,
                        'revenue':round(math.fsum(rewards),6),'production_cost':round(math.fsum(costs),6),
                        'expected_work':((levels+1)/2 if protocol=='serial' else 1)+(n/levels+1)/2+components.mean(),**business})
    df=pd.DataFrame(records);df.to_csv(out/'runs.csv',index=False)
    pd.DataFrame(contracts,columns=['case','agent','contract_start','contract_end','daily_settlements','total_reward','total_cost','U_i']).to_csv(out/'production_contracts.csv.gz',index=False,compression='gzip')
    pd.DataFrame(task_rows,columns=['case','protocol','task','arrival','ready','utility_class','member','channel','checks','start','finish','spent','completed']).to_csv(out/'task_events.csv.gz',index=False,compression='gzip')
    for protocol in c['protocols']:
        f=df[df.protocol.eq(protocol)].reset_index(drop=True)
        targets=f[['TCR','ACT','UTC']].copy();targets[['ACT','UTC']]*=-1
        regimes=[c['primary_input_regime'],*c['other_input_regimes']]
        for regime in regimes:
            print(protocol,regime,flush=True)
            dest=out/protocol/regime;dest.mkdir(parents=True)
            scores={'Linear':f.P,'Shannon':f.H,'Shannon-P':f.P*f.H/math.log2(n),'Ours':f.P*f.VE}
            matrix=f[['revenue','production_cost']].to_numpy();directions=[True,False]
            if regime!='financial_only':
                field,benefit={'financial_plus_H':('H',True),'financial_plus_reference_deviation':('deviation',False),
                    'financial_plus_expected_work':('expected_work',False)}[regime]
                matrix=np.column_stack([matrix,f[field]]);directions.append(benefit)
            for method,operator in OPERATORS.items():scores[method]=operator(matrix,directions).scores
            values=pd.DataFrame(scores)[METHODS]
            values.assign(case=f.case).to_csv(dest/'scores.csv',index=False)
            stats,delta=correlations(values,targets,f.seed.to_numpy(),c['bootstrap_replicates'],c['bootstrap_seed'])
            stats.to_csv(dest/'statistics.csv',index=False);delta.to_csv(dest/'paired_differences.csv',index=False)
            rows=[]
            for method in METHODS:
                row={'Method':method}
                for target in ['TCR','ACT','UTC']:
                    item=stats[(stats.Method==method)&stats.target.eq(target)].iloc[0]
                    for field in ['rho','rho_ci_low','rho_ci_high','tau_b','n','seed_clusters']:row[target+'_'+field]=item[field]
                rows.append(row)
            pd.DataFrame(rows).to_csv(dest/'comparison.csv',index=False)
    metadata={'status':'complete','niche_measurement':'Computed U_i rounded at fixed monetary precision; never direct team counts',
        'formula':'U_i=sum(R-C)/T, gamma=1; H=Shannon distribution of U_i classes; original public VE and P*VE',
        'original_six_bins_changed':True,'interpretation':c['interpretation'],'config_sha256':hashlib.sha256(config_path.read_bytes()).hexdigest(),
        'runs':len(df),'seed_clusters':len(c['seeds']),'all_protocols_and_input_regimes_retained':True}
    (out/'manifest.json').write_text(json.dumps(metadata,indent=2)+'\n')
    from validate_results import validate
    validate(out)


if __name__=='__main__':main()
