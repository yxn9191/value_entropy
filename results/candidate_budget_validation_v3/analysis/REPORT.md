# Fixed-volume closed-cohort validation

All 120 runs from 20 new paired seeds are retained. Each has100 original providers,300 steps and4016 identical-catalog arrivals per seed.
Initial stocks10000..20000 keep the original bankruptcy rule inactive. Provider identity was checked every step; all original booking history remains in the endpoint population. The task catalog is identical across graph and arrival-clock conditions.
The two arrival clocks and three degrees were frozen before formal execution. This restricted scenario does not replace natural_v1 or establish general superiority.

| Method | TCR rho | negative ACT rho | negative UTC rho |
|---|---:|---:|---:|
| Linear | 0.741976 | 0.795118 | 0.809362 |
| Shannon | -0.762050 | -0.723738 | -0.810106 |
| Shannon-P | 0.662996 | 0.804361 | 0.735739 |
| EWM-TOPSIS | -0.848680 | -0.582353 | -0.876603 |
| MEREC-CoCoSo | -0.466884 | 0.422821 | -0.368401 |
| CRITIC-EDAS | -0.927865 | -0.415265 | -0.902333 |
| Ours | 0.720484 | 0.801903 | 0.791034 |

The statistics files contain Spearman and Kendall tau-b,2000 whole-seed confidence intervals, paired Ours-minus-baseline differences, and refitted-weight sensitivity. All prespecified strata and financial input regimes are retained.
Original Ui still follows booking accounting and does not include every unmatched idle debit. Actual expense overlaps UTC. Whole-system actual-financial inputs are a prespecified fairness control; they share fulfillment events with TCR and are not independent ground truth.
H ranges from1.058444 to2.546152; reference3.321928. The six original bins at N100 cannot cover both sides. No full two-sided nonmonotonic claim is supported.
Eligible same-seed, same-arrival-profile, near-productivity pairs: 1. They share runs and must not be treated as independent trials.
TCR is physical last-member completion, not matching success. ACT is completed-only duration and must be read alongside TCR. The score formulas, trained policy and simplified business constraints remain the frozen public implementation; no target or score is used by workload generation.

## Incremental hypothesis checks

- Ours - Linear, TCR: delta rho -0.021492, paired95% interval [-0.035604, -0.007757].
- Ours - Shannon-P, TCR: delta rho 0.057488, paired95% interval [0.028777, 0.091262].
- Ours - Linear, ACT: delta rho 0.006785, paired95% interval [-0.005148, 0.020403].
- Ours - Shannon-P, ACT: delta rho -0.002459, paired95% interval [-0.034801, 0.020285].
- Ours - Linear, UTC: delta rho -0.018328, paired95% interval [-0.029454, -0.007127].
- Ours - Shannon-P, UTC: delta rho 0.055296, paired95% interval [0.028556, 0.084956].

All original-source, frozen-implementation, task-catalog, graph and clock pairing checks passed. Independent recomputation verified84 point correlations and all2000 paired whole-seed confidence draws in each of four input regimes. Numerical verification is separate from whether a superiority hypothesis is supported.

This version counts M as distinct orders, as delegated by the user; the original pair counter and all earlier outcomes remain intact. No provider allocation heuristic or actor-policy update is added.

Earlier natural_v1 negative results remain available at ../../natural_validation_v1/analysis/REPORT.md. This restricted no-attrition, fixed-volume study must be interpreted alongside that evidence. No favorable seed, stratum or coefficient is substituted for the full frozen cohort.
