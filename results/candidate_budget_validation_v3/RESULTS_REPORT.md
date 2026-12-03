# Candidate-order budget audit and real-run validation

The candidate counter was corrected in a separate platform variant, using distinct orders as the interpretation of M. Positive correlations were recovered in 120 real runs, but the primary hypothesis that Ours improves on Linear for TCR is not supported. No target-driven reweighting, sample exclusion, reference-entropy change, or reversal of an unfavorable result was applied.

## Design and provenance

The frozen implementation commit is 75fe46e on cohort-aligned-validation. Seeds9800..9819 each produce six independent simulator executions: degrees2/8/24 crossed with native-burst/uniform arrival clocks. These are120 run-level observations grouped into20 paired seed clusters, not time-step pseudo-replicates. Each execution has100 providers,300 steps and4016 task arrivals. Within a seed the full task catalog is shared. Initial stocks10000..20000 prevent turnover; they are not counted as individual income. Original utility, value entropy, neural policy weights, agent action mechanism and simplified collaboration constraints are retained. The wrapper includes explicitly recorded lifecycle corrections from the preceding audit. Original GitHub source files remain untouched; this common-platform variant is not an unchanged-code reproduction.

The original comment labels M as orders and N as providers, whereas the source increments the M counter for each eligible provider-order pair. A deterministic fixture with12 orders and10 providers admits7 orders with3 eligible providers/order, but only2 with10 eligible providers/order. The minimal distinct-order interpretation admits12 in both fixtures. This interpretation follows the comment and the user delegated the choice; it is not proof of the original author intent. Both the bound and increment change together, and the provider selection policy remains unchanged. candidate_pool_summary.csv contains all120 observed candidate-pool summaries. Native-counter counts there are shadows on repaired trajectories, not complete counterfactual original trajectories.

## Native six-bin primary results

ACT and UTC are negated for correlations. All seven methods use identical aligned run IDs. Raw scores are in analysis/financial_plus_H/scores.csv; per-run observations are in analysis/sample_raw.csv. Each run directory preserves actual order, booking, lifecycle, revenue and cost records. DEA remains excluded as previously audited.

| Method | TCR Spearman | negative ACT Spearman | negative UTC Spearman |
|---|---:|---:|---:|
| Linear | 0.741976 | 0.795118 | 0.809362 |
| Shannon | -0.762050 | -0.723738 | -0.810106 |
| Shannon-P | 0.662996 | 0.804361 | 0.735739 |
| EWM-TOPSIS | -0.848680 | -0.582353 | -0.876603 |
| MEREC-CoCoSo | -0.466884 | 0.422821 | -0.368401 |
| CRITIC-EDAS | -0.927865 | -0.415265 | -0.902333 |
| Ours | 0.720484 | 0.801903 | 0.791034 |

The primary statistics include Spearman, Kendall tau-b, sample counts and2000 whole-seed bootstrap intervals. Seed clusters are resampled together, preserving the six related conditions. Undefined correlations remain undefined. Primary intervals condition on the common-reference fitted scores; weight-refitting sensitivity is also reported. All four frozen financial-information regimes are retained. Bootstrap uncertainty describes this restricted seed/scenario design, not all ecosystems.

| Paired comparison | Target | delta rho | 95% cluster interval |
|---|---|---:|---|
| Ours - Linear | TCR | -0.021492 | [-0.035604, -0.007757] |
| Ours - Linear | ACT | 0.006785 | [-0.005148, 0.020403] |
| Ours - Linear | UTC | -0.018328 | [-0.029454, -0.007127] |
| Ours - Shannon-P | TCR | 0.057488 | [0.028777, 0.091262] |
| Ours - Shannon-P | ACT | -0.002459 | [-0.034801, 0.020285] |
| Ours - Shannon-P | UTC | 0.055296 | [0.028556, 0.084956] |

Ours is below Linear on TCR and cost efficiency; its small ACT advantage has an interval crossing zero. It improves on Shannon-P for TCR and UTC, but not demonstrably for ACT. Only one pair satisfies the frozen same-seed, same-demand and within5% productivity conditions; the organization-discrimination hypothesis therefore lacks adequate pair evidence. A single pair is not a reliable correctness-rate estimate.

## Why entropy does not improve the main criterion here

The native six categories imply H<=log2(6)=2.584963, below H_best=0.5log2(100)=3.321928. Observed H spans1.058444..2.546152: all120 samples lie below reference. Thus these data cannot validate the full nonmonotonic value-entropy curve. Below reference, the original VE equals a positive constant times exp(H/H_best); it increases with H. However, H correlates negatively with TCR here (rho=-0.762050). Adding this organization multiplier can therefore worsen a productivity-only ordering. This is a concrete direction mismatch, not evidence that a new fitted reference or selected entropy threshold is justified.

All previously specified half- and quarter-width utility bins were retained as new observation variants. They preserve personal utilities and the original value-entropy function, but change ecological observation. Ours TCR correlations are0.708306 and0.706236, below native0.720484 and Linear0.741976. Their full results and multiplicity-adjusted paired differences are in measurement_sensitivity. Finer resolution alone does not repair the main finding. No further thresholds were searched.

## Input fairness and baseline interpretation

Raw revenue/cost inputs and the aggregate of individual efficiency encode activity and costs differently. Negative composite-method correlations in the financial table do not establish a general aggregation advantage for Ours. All composite formulas were independently recomputed (12 primary checks; maximum absolute score discrepancy5.67e-15).

The post-hoc shared_P_input_control supplies the same P and H, or P and normalized reference deviation, to every composite method. Both bases and all three fixed observation resolutions are reported. With native P+H, MEREC-CoCoSo achieves TCR0.720272 versus Ours0.720484; ACT0.797569 versus0.801903 and UTC0.792805 versus0.791034. With quarter-width P+reference-deviation, EWM-TOPSIS achieves ACT0.852240 and MEREC-CoCoSo0.848135, above Ours0.816015. These controls refute interpreting the weak raw-financial baseline table as function-only superiority. They were added after outcomes and are exploratory, with fixed-weight conditional cluster intervals. Their18 composite formula checks and126 point correlations were independently verified. No external target participates in the score inputs.

## Business-objective compatibility

For standardized rank vectors of TCR and negative ACT having correlation r, any single standardized score rank vector has min(rho_TCR,rho_negative_ACT)<=sqrt((1+r)/2), by Cauchy-Schwarz applied to the sum of target vectors. In this dataset r=0.445538, giving an oracle upper bound0.850158. Both correlations above0.9 are mathematically impossible on these observations. In the preceding closed-cohort dataset r=-0.861329 and the bound is0.263316. These bounds apply to these datasets, not to every possible scenario.

The cohort_v2 task-mix diagnosis shows that sparse graphs completed more tasks and higher average-value tasks, but incurred larger costs and achieved lower net utility. It would be incorrect to explain that result as dense graphs completing fewer, higher-priced tasks. Throughput, latency, net utility and resource expenditure can conflict under the fixed policy.

## Feasibility experiments and retained negative evidence

The earlier cohort_validation_v2 comprises120 real runs on seeds9200..9219; all its results, not only favorable metrics, are retained. The N=8 reference-domain pilot has15 runs from5 seeds, with3 graphs each. Its coverage gate failed:12 samples below reference from4 seeds and3 above reference from only one seed, whose population lacks roleA. A separate15-run role-complete pilot with fixed3A/3B/2C also failed: H=0.954434..1.0, all below1.5. Each run has8 distinct utilities but at most2 occupied native bins. No method-target correlations or formal holdout were launched for either failed pilot. A technical duplicate-key export failure was fixed;90 physical tables matched exactly on repeat. The failed attempt is archived and is not counted as additional independent samples.

## Validation and limitations

All120 physical journals are distinct, all original identities and histories are retained, task counts and actual completion timestamps are independently checked, and operating-cost totals come from event journals. Cache-vs-uncached controls match all18 raw/legacy tables exactly. Independent verification reproduces84 primary point correlations and all four2000-replicate cluster analyses. The unchanged original source and frozen policy hashes are verified. Full checks are in analysis/independent_verification.json and the technical control archive.

This work resolves a defensible counter ambiguity and documents measurement and information limitations. It does not establish Ours as universally best, demonstrate a reliable productivity-matched pair advantage, or produce a naturally ordered staircase across all methods. Reports preserve uncertainty and the failed hypotheses; these results must not be presented as satisfying those claims.
