"""Exploratory information-basis parity, not favorable-table selection."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata,kendalltau
from example.utility_niche_validation.evaluators import OPERATORS
from example.natural_validation.analyze import METHODS
from example.natural_validation.common import save_json,sha256


def rho(x,y):
    a=rankdata(x,axis=0);b=rankdata(y,axis=0);a-=a.mean(axis=0);b-=b.mean(axis=0)
    den=np.sqrt((a*a).sum(axis=0)[:,None]*(b*b).sum(axis=0)[None,:])
    return np.divide(a.T@b,den,out=np.full((7,3),np.nan),where=den>0)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,required=True)
    args=parser.parse_args();root=args.input.resolve();out=root/'shared_P_input_control';out.mkdir(exist_ok=False)
    runs=pd.read_csv(root/'analysis/sample_raw.csv',float_precision='round_trip')
    y=runs[['TCR','ACT','UTC']].to_numpy()*[1,-1,-1]
    draws=pd.read_csv(root/'analysis/financial_plus_H/bootstrap_seed_draws.csv').to_numpy()
    assert draws.shape==(2000,20)
    allrows=[];alltable=[]
    for label in ['native_six_bins','half_width_bins','quarter_width_bins']:
        r=pd.read_csv(root/'measurement_sensitivity'/label/'sample_observations.csv',float_precision='round_trip')
        assert r.run_id.tolist()==runs.run_id.tolist()
        for basis in ['P_plus_H','P_plus_reference_deviation']:
            cols=pd.DataFrame({'P':r.P})
            if basis=='P_plus_H':cols['H']=r.H;benefits=[True,True]
            else:cols['reference_deviation']=abs(r.H-r.H_best)/r.H_best;benefits=[True,False]
            scores=pd.DataFrame({'run_id':r.run_id,'Linear':r.P,'Shannon':r.H,'Shannon-P':r.P*r.H/np.log2(6),'Ours':r.Ours})
            weights=[]
            for method in METHODS[3:6]:
                result=OPERATORS[method](cols.to_numpy(),benefits);scores[method]=result.scores
                for feature,weight in zip(cols,result.weights):weights.append(dict(method=method,criterion=feature,weight=weight))
            path=out/label/basis;path.mkdir(parents=True)
            scores[['run_id']+METHODS].to_csv(path/'scores.csv',index=False)
            cols.insert(0,'run_id',r.run_id);cols.to_csv(path/'inputs.csv',index=False)
            pd.DataFrame(weights).to_csv(path/'weights.csv',index=False)
            x=scores[METHODS].to_numpy();point=rho(x,y);boot=[]
            for draw in draws:
                ix=np.concatenate([np.flatnonzero(runs.seed.to_numpy()==s) for s in draw]);boot.append(rho(x[ix],y[ix]))
            boot=np.array(boot);rows=[];differences=[]
            for i,method in enumerate(METHODS):
                for j,target in enumerate(['TCR','ACT','UTC']):
                    v=boot[:,i,j];v=v[np.isfinite(v)]
                    lo,hi=np.quantile(v,[.025,.975]) if len(v) else [np.nan,np.nan]
                    rows.append(dict(measurement=label,basis=basis,method=method,target=target,rho=point[i,j],fixed_weight_ci_low=lo,fixed_weight_ci_high=hi,
                        tau_b=kendalltau(x[:,i],y[:,j],variant='b').statistic,n=len(r),seed_clusters=20,post_hoc=True,undefined=not np.isfinite(point[i,j])))
                    if i<6:
                        v=boot[:,-1,j]-boot[:,i,j];v=v[np.isfinite(v)];dl,dh=np.quantile(v,[.025,.975]) if len(v) else [np.nan,np.nan]
                        differences.append(dict(comparison='Ours - '+method,target=target,delta_rho=point[-1,j]-point[i,j],ci_low=dl,ci_high=dh))
            pd.DataFrame(rows).to_csv(path/'statistics.csv',index=False);pd.DataFrame(differences).to_csv(path/'paired_differences.csv',index=False)
            table=pd.DataFrame(rows).pivot(index='method',columns='target',values='rho').reindex(METHODS)
            table[['TCR','ACT','UTC']].to_csv(path/'comparison.csv');table.insert(0,'basis',basis);table.insert(0,'measurement',label)
            alltable.append(table.reset_index());allrows+=rows
    pd.concat(alltable,ignore_index=True).to_csv(out/'all_comparisons.csv',index=False)
    pd.DataFrame(allrows).to_csv(out/'all_statistics.csv',index=False)
    save_json(out/'VALIDATION.json',dict(status='complete',run_count=len(runs),seed_clusters=20,all_measurements_and_bases_retained=True,
        post_hoc_fairness_sensitivity=True,unchanged_original_primary=True,bootstrap='Fixed global scores, same2000 whole-seed draws as primary',source_sha256=sha256(Path(__file__))))
    (out/'README.md').write_text('# Shared individual-efficacy input control\n\nThis post-hoc fairness sensitivity supplies exactly the fixed individual-efficacy aggregateP and eitherH or normalized reference deviation to every composite method. These are the two structural quantities used by Ours. Raw revenue/cost criteria encode net utility differently across weighting algorithms; no external TCR/ACT values enter either input basis. All predeclared measurement resolutions and both information bases are retained, without selecting a favorable table or replacing the frozen primary analysis. Weights are automatic; reported bootstrap intervals condition on the full-reference score/weight fit and resample the same20 seed clusters. This diagnostic was added after primary outcomes and is not preregistered confirmatory superiority evidence.\n')
    print(pd.concat(alltable,ignore_index=True).to_string(index=False))


if __name__=='__main__':main()
