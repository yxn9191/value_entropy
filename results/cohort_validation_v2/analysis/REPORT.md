# Fixed-volume closed-cohort validation

All 120 runs from 20 new paired seeds are retained. Each has100 original providers,300 steps and4016 identical-catalog arrivals per seed.
Initial stocks10000..20000 keep the original bankruptcy rule inactive. Provider identity was checked every step; all original booking history remains in the endpoint population. The task catalog is identical across graph and arrival-clock conditions.
The two arrival clocks and three degrees were frozen before formal execution. This restricted scenario does not replace natural_v1 or establish general superiority.

| Method | TCR rho | negative ACT rho | negative UTC rho |
|---|---:|---:|---:|
| Linear | -0.607565 | 0.613070 | -0.087645 |
| Shannon | 0.500432 | -0.493228 | -0.051730 |
| Shannon-P | -0.510572 | 0.545649 | -0.191555 |
| EWM-TOPSIS | -0.934961 | 0.824418 | -0.415973 |
| MEREC-CoCoSo | -0.935802 | 0.809855 | -0.408584 |
| CRITIC-EDAS | -0.950092 | 0.821140 | -0.417300 |
| Ours | -0.583672 | 0.593375 | -0.126648 |

The statistics files contain Spearman and Kendall tau-b,2000 whole-seed confidence intervals, paired Ours-minus-baseline differences, and refitted-weight sensitivity. All prespecified strata and financial input regimes are retained.
Original Ui still follows booking accounting and does not include every unmatched idle debit. Actual expense overlaps UTC. Whole-system actual-financial inputs are a prespecified fairness control; they share fulfillment events with TCR and are not independent ground truth.
H ranges from1.289631 to2.018623; reference3.321928. The six original bins at N100 cannot cover both sides. No full two-sided nonmonotonic claim is supported.
Eligible same-seed, same-arrival-profile, near-productivity pairs: 20. They share runs and must not be treated as independent trials.
TCR is physical last-member completion, not matching success. ACT is completed-only duration and must be read alongside TCR. The score formulas, trained policy and simplified business constraints remain the frozen public implementation; no target or score is used by workload generation.

## Incremental hypothesis checks

- Ours - Linear, TCR: delta rho 0.023892, paired95% interval [-0.005600, 0.056394].
- Ours - Shannon-P, TCR: delta rho -0.073101, paired95% interval [-0.139715, -0.008139].
- Ours - Linear, ACT: delta rho -0.019696, paired95% interval [-0.059944, 0.011766].
- Ours - Shannon-P, ACT: delta rho 0.047726, paired95% interval [-0.029104, 0.138772].
- Ours - Linear, UTC: delta rho -0.039003, paired95% interval [-0.082439, 0.007237].
- Ours - Shannon-P, UTC: delta rho 0.064907, paired95% interval [-0.007695, 0.137092].

All original-source, frozen-implementation, task-catalog, graph and clock pairing checks passed. Independent recomputation verified84 point correlations and all2000 paired whole-seed confidence draws in each of four input regimes. Numerical verification is separate from whether a superiority hypothesis is supported.

Earlier natural_v1 negative results remain available at ../../natural_validation_v1/analysis/REPORT.md. This restricted no-attrition, fixed-volume study must be interpreted alongside that evidence. No favorable seed, stratum or coefficient is substituted for the full frozen cohort.
