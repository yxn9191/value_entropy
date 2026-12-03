# Chronology and complete-pair diagnosis

This follow-up changes no physical runs, model formulas, parameters or score equations. The protocol is frozen before its computation, after the earlier results were known: all findings remain exploratory.

The original productivity-pair function groups by seed and demand. That is a paired-randomness restriction beyond the requested equal/near-equal demand conditions; it does not establish that no cross-seed pairs exist. The new diagnostic retains that same-seed benchmark and reports all qualifying cross-seed pairs separately. It does not silently replace or pool the two estimands.

Pairs require identical population, observation horizon, arrival count and clock profile, productivity relative difference at most5%, all seven task-type proportions within2 percentage points, and mean nominal bonus within5%. Graph degree can differ. No score, TCR, ACT or UTC is used to choose these pairs. Demand comparability is approximate: unobserved scheduling details or remaining exogenous heterogeneity may confound organization comparisons. This is an associational diagnostic, not causal proof that entropy improves service.

All three existing observation definitions are retained. Their underlying Ui distribution and original value-entropy function stay unchanged. Pair eligibility additionally requires different VE within each observation version, as requested by the organization-state hypothesis. Exact pair lists and all method decisions, including ties, are exported. Outcome ties are excluded from the accuracy denominator and counted. Prediction ties count as unresolved/incorrect and are reported separately. No favorable case selection is allowed.

The2000 bootstrap draws resample entire original seeds. Same-seed edges appear once per drawn cluster; cross-seed edges have endpoint multiplicity products, excluding original self-cluster comparisons. Intervals condition on this finite eligible-pair set and fitted scores. They preserve shared-endpoint dependence but do not account for searching across experimental designs or establish generalization beyond the studied scenarios. The two scopes are never combined as independent pairs. Undefined bootstrap estimates remain missing, with valid replicate counts reported.

The physical audit independently reconciles actual cash balances, journal timestamps, order/contract lifecycles, and booked rewards against realized plus pending rewards. Cash balances only check the event ledger; they do not define external UTC. Original booking-based Ui remains unchanged. The pending fraction diagnoses horizon/objective mismatch, not direct target leakage.

Run with the project benchmark environment:

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 .venv-benchmark/bin/python -m unittest example.evaluation_diagnostics.test_diagnostics
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 .venv-benchmark/bin/python -m example.evaluation_diagnostics.run --input results/candidate_budget_validation_v3 --output results/evaluation_diagnostics_v4/candidate_budget_v3
```

## Endpoint clock audit correction

The first diagnostic incorrectly assumed every event had to fall in [0,T). The original simulator executes the provider schedule at times0..T-1, increments the clock, then starts new RL contracts and immediately charges processing at times1..T. At the terminal state, service_start and its processing charge at T are legitimate observed events, while arrivals, service completions and realized revenues remain before T. The phase-aware validator explicitly encodes this order and still rejects future or wrongly phased events. This corrects the audit assumption; it does not change the simulator, UTC definition, bookings or any primary scores. The initial diagnostic attempt is archived with its warning for reproducibility.
