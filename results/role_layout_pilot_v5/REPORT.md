# Fixed-graph role-placement exploratory pilot

The15 predeclared real runs completed without failures, and all structural and event/cash checks pass. The designed graph-level organization contrast exists, but the expected Ours advantage and staircase ranking are not established. No further threshold, workload or role-placement search was performed after inspecting these outcomes. This is a five-seed pilot, not a final confirmatory experiment.

## Controlled design

Each seed10100..10104 has the same connected100-node,200-edge graph under mixed/random/segregated labels, preserving the complete node degree sequence. All conditions have34A/33B/33C roles, identical4016 ordered tasks and uniform300-step timing, and identical initial provider cash stocks. Only role positions change. Greedy role swaps optimize cross-role edge counts solely as an exogenous layout construction objective; the evaluator and task outcomes are never accessible to it. This is not a service optimizer being compared with evaluation baselines.

Average cross-role edge fractions are0.930,0.660 and0.169 for mixed, random and segregated layouts. The role-degree association can vary, and is reported in structural_checks.csv rather than being assumed fixed. Source Ui, gamma, original VE/reference, trained policy, agent action mechanism and simplified constraints are unchanged. The common platform uses the previously authorized distinct-order counter and lifecycle guards. Raw GitHub sources remain untouched.

## Primary native financial-input comparison

| Method | TCR Spearman | negative ACT Spearman | negative UTC Spearman |
|---|---:|---:|---:|
| Linear | 0.252237 | 0.200000 | 0.196429 |
| Shannon | -0.234347 | -0.125000 | -0.228571 |
| Shannon-P | 0.266548 | 0.135714 | 0.185714 |
| EWM-TOPSIS | -0.871200 | 0.417857 | -0.567857 |
| MEREC-CoCoSo | -0.706620 | 0.096429 | -0.532143 |
| CRITIC-EDAS | -0.434706 | 0.228571 | -0.396429 |
| Ours | 0.220036 | 0.146429 | 0.142857 |

Every method uses the same15 IDs and time window. ACT/UTC directions are reversed. Undefined values remain undefined. The1000 bootstrap draws resample entire seeds with all three layouts; fitted weights/scores stay fixed to the common reference dataset. Kendall tau-b is reported as a point estimate. Five seed clusters provide weak and potentially unstable intervals; these intervals are conditional, exploratory, and unadjusted for comparisons across scenarios/partitions/bases. They are not proof of a significant staircase.

## Shared-information control and observation sensitivity

| Observation | Linear TCR | Shannon-P TCR | Ours TCR |
|---|---:|---:|---:|
| native_six_bins | 0.252237 | 0.266548 | 0.220036 |
| half_width_bins | 0.252237 | 0.252237 | 0.252237 |
| quarter_width_bins | 0.252237 | 0.205725 | 0.259392 |

All nine combinations of three partitions and three input bases are retained. Shared-P/H and shared-P/reference-deviation controls supply the structural information used by Ours to the composite baselines; no target values enter scores. In half-width bins, Linear, Shannon-P and Ours give exactly the same rankings for all three external criteria. There is no principled reason to insert noise or alter weights to separate mathematically similar rankings.

Native Ours has TCR0.220036 versus Linear0.252237 (paired delta95% interval[-0.095502,0.099818]). Quarter-width Ours reaches0.259392 versus Linear0.252237, a small exploratory difference that does not justify selecting that partition as a final victory. All intervals and other methods are in all_statistics.csv and all_paired_differences.csv.

## Organization and physical business mechanism

| Layout | Mean P | Mean native H | Mean TCR | Mean ACT | Mean UTC |
|---|---:|---:|---:|---:|---:|
| mixed | 108.343 | 2.214 | 0.250149 | 13.712 | 432.277 |
| random | 87.108 | 2.296 | 0.252938 | 13.745 | 427.616 |
| segregated | 61.755 | 2.473 | 0.243227 | 13.846 | 443.409 |

The most mixed layout does not uniformly beat random placement on actual fulfillment. Segregated placement has lower mean P and TCR, while native H and VE are higher. Therefore native value entropy can partially compensate the wrong organizational direction in this scenario. Graph mixing is a measurable organization property; entropy of the marginal Ui histogram is a different quantity. Their correspondence is an empirical hypothesis, not guaranteed by changing niche count.

Per-run candidate-role coverage, covered-order fractions and all layout-pair business differences are exported, including unfavorable signs and uncertainty. They are mechanism diagnostics and are not substituted for main TCR/ACT. Same-seed near-productivity pairs are completely exported for every variant and method; scarcity is reported in all_productivity_pair_counts.csv. Such a small pilot does not establish causal entropy effects or general pair-discrimination superiority.

## Entropy coverage

| Observation | H minimum | H maximum | Below reference | Above reference |
|---|---:|---:|---:|---:|
| half_width_bins | 2.901473 | 3.245088 | 15 | 0 |
| native_six_bins | 2.027278 | 2.535346 | 15 | 0 |
| quarter_width_bins | 3.808849 | 4.057013 | 0 | 15 |

H_best=3.321928. Every individual partition remains on one side of reference in this pilot: native and half-width below; quarter-width above. Mixing observations defined by different partitions does not provide valid two-sided coverage for a single fixed measurement definition. Thus this pilot cannot validate the full nonmonotonic reference mechanism.

## Verification and deliverables

Independent verification reproduces27 composite score calculations and189 point correlations, plus3000 primary paired-difference bootstrap calculations across three targets. Actual cash balances and phase-aware event chronology pass, all original provider identities remain present, and initial graphs/tasks are exactly matched within seed. The two technical smoke runs and complete raw records are included. Source, configuration and results are traceable to the frozen pre-run Git commits; post-run verification is explicitly named separately.

No paper-ready success table or claim that the requested hypotheses have been achieved is supported. The result narrows the issue: under this fixed policy and monetary individual-utility definition, the tested Ui-distribution entropies have not demonstrated stable incremental validity for fulfilled-order count and latency. This is a finding limited to these scenarios and measurements, not a universal disproof of value entropy.
