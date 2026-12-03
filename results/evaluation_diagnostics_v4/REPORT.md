# Follow-up implementation and productivity-pair audit

This audit finds and corrects an overly narrow analysis restriction: same-seed matching does not enumerate all systems with equal or similar demand and productivity. No physical simulator, individual-utility formula, reference entropy or baseline score was changed. New entropy partitions remain permitted by the user, but the existing three partitions are all reported; this audit does not search additional cuts by outcome ranking. No fresh simulations were needed.

## Complete pair coverage

The existing same-seed restriction is preserved as a separate benchmark. Cross-seed pairs require the same N, horizon, arrival count and clock profile; each of seven task-type proportions differs by at most2 percentage points, average nominal bonus by at most5%, and P by at most5%. These post-hoc thresholds were frozen before this computation and are not a guarantee of identical workload. Every admissible pair is exported. Graph degree may differ, as organization is the property being compared. Differences in detailed schedules or other exogenous properties can still confound a pair; these comparisons are associational.

| Dataset | Candidate cross-seed pairs | Same-seed pairs | Native different-VE cross-seed pairs |
|---|---:|---:|---:|
| candidate_budget_v3 | 264 | 1 | 261 |
| cohort_v2 | 481 | 21 | 480 |

Native cross-seed TCR accuracy follows. Prediction ties are unresolved and counted separately; outcome ties leave the denominator. They are not independent Bernoulli trials, so no pair-count-based binomial interval is used. The2000 seed-cluster bootstrap uses shared-endpoint multiplicities, with intervals conditional on the observed eligible-pair set and fitted scores.

| Dataset | Method | Correct fraction | 95% cluster interval |
|---|---|---:|---|
| candidate_budget_v3 | Linear | 0.569231 | [0.465941, 0.690089] |
| candidate_budget_v3 | Shannon | 0.473077 | [0.373812, 0.564518] |
| candidate_budget_v3 | Shannon-P | 0.480769 | [0.387729, 0.572151] |
| candidate_budget_v3 | EWM-TOPSIS | 0.465385 | [0.355928, 0.564322] |
| candidate_budget_v3 | MEREC-CoCoSo | 0.261538 | [0.159073, 0.382093] |
| candidate_budget_v3 | CRITIC-EDAS | 0.307692 | [0.195909, 0.431834] |
| candidate_budget_v3 | Ours | 0.519231 | [0.418681, 0.618476] |
| cohort_v2 | Linear | 0.456842 | [0.382402, 0.536328] |
| cohort_v2 | Shannon | 0.509474 | [0.419484, 0.588363] |
| cohort_v2 | Shannon-P | 0.520000 | [0.427024, 0.605987] |
| cohort_v2 | EWM-TOPSIS | 0.200000 | [0.129665, 0.289184] |
| cohort_v2 | MEREC-CoCoSo | 0.164211 | [0.100422, 0.243032] |
| cohort_v2 | CRITIC-EDAS | 0.155789 | [0.091582, 0.234984] |
| cohort_v2 | Ours | 0.507368 | [0.419337, 0.603898] |

All methods, targets, scopes, observation versions, full pair IDs and decision ties are retained in each dataset subdirectory. Different-VE eligibility can differ across observation versions; their accuracy values must not be compared as if based on an identical pair set. Native v3 contains261 different-VE pairs, one outcome tie, and no Linear/Ours prediction ties. Ours obtains135/260 correct versus Linear148/260, a difference of-0.05 with95% cluster interval[-0.171556,0.058850]. This does not support an improvement in organization discrimination. Removing the same-seed restriction does not rescue the expected conclusion.

## Timeline and actual-cash reconciliation

The240 existing real runs pass independent chronological and cash checks. The largest provider-balance discrepancy is1.46e-11: initial cash minus journaled charges plus realized revenues equals final cash. These checks do not redefine UTC by asset balances. Contracts cannot complete before start, starts cannot precede matching, matching cannot precede arrival, and duplicate or unlinked fulfillment is checked. Original TCR, ACT and UTC exactly match the event-derived calculations.

The initial diagnostic assumed all events were in [0,T), yielding endpoint warnings. Source inspection establishes the actual two-phase clock: provider steps occur at0..T-1; the clock then advances and new RL contracts are booked/charged at1..T. Thus service_start and processing charges atT are legitimate observed terminal-state entries, whereas completion and realized revenue remain beforeT. The corrected validator enforces these phase-specific limits. The first diagnostic is archived in initial_boundary_assumption.zip, rather than being presented as an actual simulator defect. No raw event, score or outcome was changed.

For v3,391 endpoint starts and391 corresponding processing charges are recorded across111 runs. About1.783% of booked rewards are pending on average; in cohort_v2 the fraction is1.880%. Original Ui books prospective revenue/cost when accepting a contract, whereas TCR and ACT require actual fulfillment. This is an objective/horizon mismatch and disclosed financial overlap, not evidence that external targets were generated from entropy. With such a small pending-reward fraction, pending bookings alone are not an established explanation of the main ranking. Ui and original results stay unchanged.

## Why native Ours exceeds Shannon-P but not Linear

All native samples remain below H_best and P is positive. Here Ours=P*C*exp(H/H_best), for positive constant C. Its elasticity to H is H/H_best, between0.319 and0.766 in v3. Shannon-P=P*H/log2(6) has elasticity1. Since H is negatively associated with TCR in this dataset, a weaker entropy contribution can do less damage to the P ordering. This provides a formula-based explanation for Ours beating Shannon-P while still trailing Linear. It does not validate the upper side of the reference-entropy curve or establish beneficial organization information beyond P.

Changing the number of niches can remove the six-category entropy ceiling, but cannot by itself guarantee the required relation between individual-utility dispersion and actual service collaboration. Existing finer partitions do not establish that relation. Future partitions need a concrete meaning for utility ranges and a calibration rule independent of external-target ranking; selected observed improvements would remain exploratory until replicated on untouched seeds. This report makes no claim that additional threshold search is a valid repair.

## Reproducibility and hypothesis status

The implementation, frozen protocol, complete raw-derived diagnosis and cluster draw IDs are included. Independent vectorized enumeration reproduces every candidate pair, and all252 point accuracy entries across the two datasets are independently reconciled with the pair-level judgments. See independent_verification.json and hypothesis_status.csv. Original physical files, primary score files and the existing user edit are retained unchanged.
