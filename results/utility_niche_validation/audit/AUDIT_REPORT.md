# Audit verdict

The reported primary arithmetic is reproducible. The large gap is **not independent evidence of general superiority**. It primarily reflects a controlled and structurally theory-aligned synthetic mechanism, with severely restricted financial variation. No source score, outcome, model parameter or agent policy was modified during this audit.

## 1. Sample provenance

Each seed 700--719 creates one workload: 300 deterministic arrival times, random production-ready delays of two to four steps, random coordinators, random component counts, and a provider permutation. That workload is reused for three assigned financial scales and nine utility-tier counts. Thus each protocol contains 20 x 3 x 9 = 540 configurations, not 540 independent original agent-based simulations. There are only 180 distinct operational queue traces per protocol; three financial-scale copies share each trace.

The code does not instantiate the original Mesa environment, load the published agent policy, or execute its matching and collaboration decisions. The actual executions here are a synthetic FCFS administrative queue. Recurring production contracts are assigned inputs, not revenues observed from the original agents completing service tasks. `seed_block_structure.csv`, `sample_lineage_and_duplicates.csv` and `scale_replication_degeneracy.csv` expose the dependence explicitly.

## 2. Outcome lineage and theoretical endogeneity

Every task, channel assignment, check count, start, finish and operation expenditure was independently replayed. Arrivals that are not ready before the cutoff were restored in `complete_task_journal.csv.gz`; they remain in the TCR denominator. TCR is deliveries divided by 300 arrivals. ACT is mean finish minus arrival among deliveries by step 300. UTC is assigned production-contract costs plus in-window platform expenditure, divided by deliveries.

There is no direct reading of H, Hbest, VE, Ours or another evaluator inside the queue execution. However, this is not an independent external criterion in the stronger sense requested. With m balanced utility classes, H=log2(m). The expected serial work is

`E[checks] = (m + 100/m + 2)/2 + E[components]`.

It is minimized at m=10. VE also peaks at Hbest=log2(10). The simulation architecture therefore instantiates the same theoretical tradeoff the score was designed to identify. This is structural theory alignment, not an accidental train/test leak or a literal computational feedback cycle. It supports a conditional mechanism-consistency demonstration, not a claim that independent original service-system outcomes validate the model. UTC also overlaps cost inputs directly.

## 3. Linear zeros

P has minimum 98, maximum 102, mean 100, sample standard deviation 1.63450729585 and exactly three unique values. It is not constant over all 540 rows. For every seed and class count, however, TCR and ACT are identical at all three financial scales: scale changes money but does not change arrivals, readiness or queue work. Each P rank therefore receives the same target-rank distribution. The rank covariance is exactly zero.

Every whole-seed bootstrap draw preserves this balanced repetition, so its Linear correlations and confidence bounds are also exactly zero. Undefined correlations are not converted to zero: `rank_rho` returns NaN for constant inputs, separately tested in `test_audit.py`. Zero-width intervals here reflect design orthogonality, not strong general evidence against Linear.

## 4. Composite methods and degeneracy

All 24 composite score/weight calculations across protocols and input regimes were independently recomputed from their equations. Maximum absolute score discrepancy is approximately 7.4e-13. This verifies the declared implementation, not every alternative normalization convention in the literature.

The primary raw matrix has columns revenue, production cost, and H. Revenue is exactly five times production cost; hence its raw rank is two, with only 27 unique feature rows repeated over 20 workload seeds. Income and cost contribute almost no independent structure. After benefit/cost orientation their financial min-max columns are perfectly negatively correlated.

EWM-TOPSIS uses oriented min-max values for entropy weights, then weighted vector normalization and ideal distances. Its primary weights are approximately 0.396159, 0.396159, 0.207682. CRITIC uses oriented min-max standard deviations and conflicts; EDAS uses average-relative raw criterion distances. Its weights are approximately 0.398826, 0.398826, 0.202348. The symmetric financial terms largely cancel, leaving a monotone H ordering.

MEREC uses positive raw removal normalization, absolute logarithms and the fixed full criterion count in removal calculations. CoCoSo uses oriented min-max criteria, weighted sums/powers and the unchanged 0.5 compromise coefficient. The original relative zero floor 1e-8 is retained. Its primary weights are approximately 0.000935, 0.000929, 0.998135, almost entirely H.

Consequently these distinct algorithms yield strongly similar rankings: pairwise rank correlations among the H-driven methods are approximately 0.969--0.998. A monotone H ranking cannot represent the imposed two-sided optimum, while Ours explicitly uses distance from the reference. Their similar correlations are explained by data structure and inductive bias, not a shared score array or incorrectly copied outputs. Full raw scores, normalization examples and weights are provided.

## 5. Alignment and direction

Each saved score file has 540 unique case IDs and the same case set. Audit joins are by ID, not assumed row order. Every method uses the same targets. ACT and UTC are negated before correlation; absolute correlations are never used. Sample IDs additionally include the protocol to prevent cross-protocol collisions.

## 6. Fair information controls

The primary composite methods already receive raw H. The complete existing controls were independently reproduced without tuning weights. In the serial protocol, supplying reference deviation gives EWM-TOPSIS/CRITIC-EDAS TCR rho about 0.962, above Ours at 0.957. Supplying expected work gives MEREC-CoCoSo/CRITIC-EDAS about 0.9575/0.9574. The advantage therefore is not robust to giving other aggregation methods the relevant nonlinear organization feature.

The cached-directory counterexample is retained. Under that architecture Shannon-P has TCR rho about 0.964 and negative-ACT rho about 0.989; Ours has about 0.056 and 0. This directly limits any universal-superiority claim. The controls do not change model hyperparameters and are not candidates for selecting the most favorable result.

## 7. Entropy coverage

For each protocol H ranges from zero to 6.64385618977, with nine designed levels. Hbest is 3.32192809489. There are 240 configurations below, 60 equal to, and 240 above Hbest. This really covers both sides for the new fixed-precision utility classification, but the coverage is constructed through balanced fee tiers. It does not establish that original six-bin natural trajectories cover both sides. A diagnostic projection onto those original bins is exported separately, without replacing the primary measurement.

## 8. Controlled productivity and natural evidence

Production is assigned and held exactly constant across class counts within each scale. The three scales differ by at most 4%. This is a controlled-production organizational-discrimination experiment. It cannot be the sole evidence for general evaluation superiority, nor be called an unchanged published ABM reproduction. This audit verifies the frozen public parameterization (gamma1, H0=0.884, no additional CRRA), not an unverified published parameter set.

The original tracked plot CSVs and archived 55-run N100 reproduction lack the complete task arrival/matching/fulfillment/cost journals needed for this external-validity comparison. Their plots alone cannot supply credible TCR/ACT/UTC labels.

An archived 60-run, 20-seed N20 natural-dynamics dataset does have independent order completion journals and actual cost events. It was audited as a supplementary dataset. Its lifecycle and price repairs were enabled; it is not an untouched published trajectory. Linear TCR rho is about 0.9283, versus Ours 0.9156. The Ours-minus-Linear difference is about -0.01275, with an exploratory paired interval spanning zero. This does not support stable incremental superiority in natural evolution and must not be omitted in favor of the synthetic result.

## 9. Uncertainty

The original bootstrap correctly resamples 20 entire seed blocks, retaining all 27 configurations in each selected block. The audit independently repeats the 1000 joint resamples, exports their seed draws and correlations, recomputes paired Ours-minus-Linear/Shannon-P intervals, and adds Kendall tau-b intervals for the primary protocol.

These intervals condition on the chosen architecture, financial schedule, tier grid, normalization, weights and DEA frontier. The primary feature distribution is identical in every seed block, so resampling workloads cannot capture scenario or input-design uncertainty. Narrow intervals are not evidence that the scene generalizes. The original 540 count is a configuration count; the uncertainty cluster count is 20.

## 10. DEA

All input-oriented CCR efficiencies equal one. If output revenue is five times the production-cost input, the revenue constraint requires the peer combination's cost to be at least the evaluated unit's cost; the input constraint then forces theta>=1. Self-representation attains theta=1. Adding H as another output cannot remove that lower bound. Correlations of a constant DEA score are undefined.

DEA is excluded from `final_seven_method_comparison.csv`, not silently assigned zero. Its raw efficiencies and exclusion proof remain in `DEA_exclusion_evidence.csv`. The degeneracy concerns this constructed dataset, not DEA's general usefulness.

## Corrected use of the results

The numerical values need no favorable adjustment. The interpretation does: withdraw any claim that this large synthetic gap alone establishes independent general superiority. Retain it as a clearly labelled mechanism case, preserve all counterexamples and natural evidence, and use independent, nondegenerate natural dynamics for subsequent validation.

The requested moderate staircase (for example 0.85 versus 0.65) is a research aspiration, not a correction target. Creating independent financial/resource/capacity variation and independently observed service events can let methods separate naturally. Changing coefficients, adding outcome-independent noise merely to spread scores, weakening baselines, or repeatedly selecting favorable scenes would not repair validity. No such optimization was performed in this audit.

## Deliverables

- `primary_sample_raw_540.csv`: complete primary configuration-level inputs, outcomes and lineage.
- `all_sample_raw.csv`: both protocols, 1080 configurations, including the counterexample.
- `complete_task_journal.csv.gz`: all arrivals and independent queue replay evidence, including unready tasks.
- `individual_utility_raw.csv`: all 54000 provider contract/utility records.
- `serial_seven_method_scores.csv`: primary per-sample scores of the seven retained methods.
- `all_method_raw_scores.csv` and `score_descriptive_statistics.csv`: all information regimes and descriptive statistics.
- `final_seven_method_comparison.csv`: audited primary statistics, including explicit uncertainty scope.
- `serial_paired_correlation_differences.csv`: paired differences against each retained baseline.
- `natural_evolution_supplement_*`: explicitly repaired natural-dynamics supplementary evidence.
- `audit_checklist.csv`, `findings.json`, `provenance.json`: machine-readable decisions and immutable input hashes.
