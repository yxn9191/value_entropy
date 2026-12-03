"""Audit order-cap versus pair-cap semantics without running or tuning scores."""
import ast
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import pandas as pd


class Record:
    def __init__(self,**values):self.__dict__.update(values)


def load_native_and_order_counter(source):
    tree=ast.parse(Path(source).read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='CloudManufacturing_network')
    node=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='matching_service_order')
    native=ast.Module(body=[copy.deepcopy(node)],type_ignores=[]);ast.fix_missing_locations(native)
    ns={};exec(compile(native,str(source),'exec'),ns);original=ns['matching_service_order']
    text=ast.unparse(node)
    assert text.count('k + 1 <= self.M')==1 and text.count('k += 1')==1
    text=text.replace('k + 1 <= self.M','k + (0 if order in T else 1) <= self.M')
    text=text.replace('k += 1','k += (0 if order in T else 1)')
    fixed={};exec(compile(text,'minimal_unique_order_counter_reference','exec'),fixed)
    return original,fixed['matching_service_order'],text


def fixture(dense):
    workers=[Record(unique_id=i,state=0) for i in range(1,11)]
    tasks=[Record(unique_id=100+i,occupied=0) for i in range(12)]
    eligible=lambda order,worker:dense or worker.unique_id in [1,2,3]
    return SimpleNamespace(M=20,N=10,_resource_lookup={o.unique_id:o for o in tasks},
        _agent_lookup={a.unique_id:a for a in workers},sufficient_constraint=eligible)


def main():
    repo=Path(__file__).resolve().parents[2]
    source=repo/'example/cloudManufacturing_network/env.py'
    original,reference,text=load_native_and_order_counter(source)
    out=repo/'results/cohort_validation_v2/candidate_budget_audit';out.mkdir(exist_ok=False)
    rows=[]
    for dense in [False,True]:
        model=fixture(dense)
        for name,method in [('current_pair_counter',original),('unique_order_counter_reference',reference)]:
            orders,workers=method(model)
            rows.append(dict(implementation=name,eligibility='dense10workers_per_order' if dense else 'sparse3workers_per_order',
                arrived_orders=12,available_workers=10,M=20,N=10,candidate_orders=len(orders),candidate_workers=len(workers)))
    result=pd.DataFrame(rows);result.to_csv(out/'minimal_counterexample.csv',index=False)
    assert result.loc[result.implementation.eq('current_pair_counter'),'candidate_orders'].tolist()==[7,2]
    assert result.loc[result.implementation.eq('unique_order_counter_reference'),'candidate_orders'].tolist()==[12,12]
    (out/'minimal_reference.py').write_text(text+'\n')
    (out/'AUDIT.md').write_text('# Candidate budget semantics\n\nThe source comment calls M orders and N providers. Its current k increments for every eligible provider-order pair before adding the order to setT. In the minimal fixture,12 orders and10 providers are available; M20 and N10 remain fixed. Increasing eligibility from3 to10 providers per order reduces candidate orders from7 to2, without removing any feasible relation.\n\nThe reviewable minimal reference changes only k and its bound to count an order once. It returns12 candidate orders for both fixtures. Worker-cap behavior and the rest of the algorithm remain unchanged. This is not proof that the original author intended an order counter: M might intentionally be a pair-search budget. That semantic question must be resolved before applying a platform-mechanism variant. The original source and all primary simulation data stay unchanged; no score-outcome rankings are used in this audit.\n')
    (out/'VALIDATION.json').write_text(json.dumps(dict(status='passed',source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        changed_original_source=False,semantic_reference_only=True,requires_M_meaning_clarification=True),indent=2)+'\n')
    print(result.to_string(index=False))


if __name__=='__main__':main()
