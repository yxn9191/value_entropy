# Natural-dynamics validation results



All 240 preregistered runs were retained: 20 new seeds x 12 conditions, with 100 providers and 300 steps per run.

The configuration and analysis were frozen in commit 5210916 before formal outcomes. No ranks or correlations were inspected during smoke testing.

This is a new natural-dynamics scenario using the original trained RL policy and public Ui/VE functions. It is not an untouched published-trajectory reproduction.



## Primary seven-method comparison



ACT and UTC are negated before correlation. All methods use exactly the same 240 run IDs.



| Method | TCR rho | negative ACT rho | negative UTC rho |
|---|---:|---:|---:|
| Linear | -0.095124 | -0.069410 | 0.444222 |
| Shannon | -0.321816 | -0.287134 | 0.696854 |
| Shannon-P | -0.186735 | -0.177915 | 0.605384 |
| EWM-TOPSIS | -0.078124 | -0.466828 | 0.585707 |
| MEREC-CoCoSo | -0.010576 | 0.699326 | -0.348584 |
| CRITIC-EDAS | 0.006827 | 0.723193 | -0.455846 |
| Ours | -0.156021 | -0.139766 | 0.548673 |



Confidence bounds, Kendall tau-b, paired differences, fixed-weight and refitted-weight sensitivity are saved separately. The bootstrap resamples whole 20-seed blocks, retaining all 12 conditions per selected seed.



## Incremental evidence



- Ours - Linear, TCR: delta rho -0.060897; paired 95% interval [-0.087800, -0.036611].

- Ours - Linear, ACT: delta rho -0.070356; paired 95% interval [-0.093555, -0.049243].

- Ours - Linear, UTC: delta rho 0.104451; paired 95% interval [0.078219, 0.134178].

- Ours - Shannon-P, TCR: delta rho 0.030713; paired 95% interval [0.016443, 0.045845].

- Ours - Shannon-P, ACT: delta rho 0.038148; paired 95% interval [0.023107, 0.054452].

- Ours - Shannon-P, UTC: delta rho -0.056711; paired 95% interval [-0.079422, -0.037462].



## Interpretation and limits



Productivity has 240 unique values, range [77.014318, 340.277134]. The four-column financial matrix has rank 4; rewards and costs are observed booking events, not assigned proportional contracts.

H ranges from 1.143180 to 2.133733. All 240 below-reference and 0 above-reference cases are retained. At N100 the original six-bin classification cannot attain Hbest=log2(10); this experiment cannot establish the two-sided nonmonotonic mechanism.

Completed tasks require every assigned provider to fulfill its own accepted contract. Matching counts remain separate from physical completion. Costs come from actual processing, movement and idle/deferred operating debit events.

The original utility uses booking income/cost for endpoint providers. Composite methods receive the same provider population and booking scope. Realized whole-system cash flows are retained independently. Booking revenue anticipates some deliveries after the cutoff, and revenue/cost overlap business outcomes indirectly; UTC also overlaps costs directly and remains auxiliary.

Demand changes both task counts and TCR denominators. Every demand, graph-degree and resource stratum is reported as sensitivity analysis; no favorable stratum is selected as a replacement for the frozen primary cohort.

Financial-only, raw-H and reference-deviation controls are all retained. Composite weights follow their original data-dependent algorithms; weights are not adjusted to obtain a desired ranking.

A moderate staircase such as 0.85 versus 0.65 is not an acceptance criterion. Any negative, tied or overlapping result remains part of the evidence.



## Reproducibility



See frozen_config.json, manifest.json and environment.json. The manifest records hashes of original Python sources, trained policy and original output CSVs; they remained unchanged. The explicit runtime repairs cover stale actions, in-flight contract protection, correct task-type pricing, stable ID hashing and avoiding duplicate reset arrivals.

Raw per-run orders, original bookings, individual utilities, lifecycle events, actual cost events, realized income and escaped original stdout are preserved. file_integrity_checks.csv independently reconciles raw journals and final outcomes.

## Concrete mechanism evidence and hypothesis verdict

The methods separate, but the desired high positive staircase with Ours leading is not supported. The primary pooled Ours correlations are -0.156021 for TCR, -0.139766 for negative ACT, and 0.548673 for negative UTC.

The demand contrast changes the denominator: mean arrivals rise from 1,084 to 4,016, mean completed tasks from 421.733 to 609.958, and P from 165.438 to 190.448, while TCR falls from 0.389053 to 0.151882. Mean H rises from 1.739029 to 1.973540. Because every H is below Hbest, the preserved VE increases with H; it reinforces the high-value/high-load ranking rather than correcting the completion-rate denominator. The negative pooled association is therefore an interpretable goal/scale mismatch, not an undefined correlation assigned zero.

Controlling demand alone does not establish superiority. At demand 0.15, TCR rho is 0.255919 for Ours, 0.150516 for Linear and 0.331078 for Shannon-P. At demand 0.5, the values are 0.356315,0.367750 and0.349735; EWM-TOPSIS is 0.794463. All strata were predeclared and are retained, without replacing the pooled primary cohort with a favorable stratum.

Provider turnover also matters. The original terminal utility sums the histories of the endpoint provider population. On average, those providers retain only 45.62% of all-provider booked rewards and 35.79% of all-provider booked costs. Mean endpoint booked cost is 45,510.671, all-provider booked cost 123,043.271, and actual system cash debits 353,282.021. These are different accounting/population scopes, not interchangeable costs. The primary financial baselines use the same endpoint booking scope as Ours, so this limitation is shared. The external business outcomes describe the entire run, including providers that exited. The public booking matrix also omits some unmatched idle debits that are present in the actual cash ledger. These facts limit interpreting a terminal original-population utility as whole-window service effectiveness.

There are 77 eligible same-seed/same-demand pairs with productivity difference at most 5% and different VE. Ours correctly orders TCR in 41/77 pairs, versus 40/77 for Linear, 42/77 for Shannon-P and 75/77 for EWM-TOPSIS. For negative ACT the counts are 42, 39, 43 and 18. No score or outcome ties occur in these eligible pairs. Pairs share runs and seed clusters, so they must not be described as 77 independent trials. This is not strong evidence that Ours distinguishes service outcomes better than the other models.

Ours-minus-Linear paired 95% intervals are [-0.087800,-0.036611] for TCR delta = -0.060897,[-0.093555,-0.049243] for negative ACT delta=-0.070356, and[0.078219,0.134178] for negative UTC delta=0.104451. The auxiliary cost increment is positive, while the two main business criteria do not support the expected increment. Ours-minus-Shannon-P is positive for the two pooled main coefficients, but both coefficients remain negative; this cannot be called high positive validity.

The whole-system realized-financial control is explicitly supplementary and was specified after simulation started but before any formal correlations were inspected; its plan was committed as 9e8fd3b. EWM-TOPSIS reaches UTC rho 0.837153 and CRITIC-EDAS reaches negative-ACT rho 0.865749 in that control. Its input cash events overlap UTC and partly share fulfillment events with TCR. It tests accounting/information sensitivity, not a new independent label, and does not replace the frozen primary analysis.

Every observed H is below the reference: range 1.143180--2.133733 versus Hbest = 3.321928. Six original bins at N100 have a maximum entropy of log2(6), so the reference cannot be reached under this classification. This version cannot substantiate the full two-sided nonmonotonic claim.

Independent verification passed all 63 point correlations, all 2,000 whole-seed bootstrap draws in each of the three frozen information regimes, paired difference intervals, nine independent composite equation calculations, and task/graph/initial-population pairing. Maximum composite discrepancy is6.1e-15. There are 240 distinct physical-journal content hashes after removing run IDs. Arithmetic reliability does not make the rejected superiority hypothesis true.

No formula, utility parameter, trained policy, scenario, seed, horizon, score or label was changed after formal execution began. The results support a credible negative/heterogeneous validation result for this public terminal-score definition and this turnover-enabled factorial design. A future fixed-demand, fixed-cohort validation would be a different restricted study and must be declared and reported alongside this result, without guaranteeing an Ours victory.
