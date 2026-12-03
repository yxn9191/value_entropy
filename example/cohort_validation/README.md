# Fixed-volume closed-cohort validation

This restricted follow-up controls two independently identified interpretation problems in natural_v1: task-volume/TCR-denominator changes and loss of exited-provider history from the original terminal score. It preserves the original utility/entropy formulas, six bins, trained RL checkpoint and simplified business constraints. It does not guarantee an Ours advantage.

Each seed creates4016 tasks using the original task-type and conditional-price distributions. The identical ordered catalog is assigned to either the native burst clock or a uniform clock, retaining all task types, prices, costs, positions and difficulty values. Three ER degrees2,8,24 are fixed in advance. Initial stocks10000..20000 prevent attrition without changing bankruptcy behavior; a strict identity check runs at every step. This does not represent a natural-turnover population and cannot replace the earlier negative evidence.

There are20 fresh seeds x6 conditions =120 full300-step runs with100 original providers. Separate smoke seed9101 checks technical validity without computing method correlations. Inputs, fair information controls, sample rules and whole-seed Bootstrap are specified before formal results. No horizon, parameter, coefficient, task label or seed is adjusted for the requested staircase.

Run from the repository root with a fresh output directory:

```sh
PYTHONDONTWRITEBYTECODE=1 .venv-benchmark/bin/python -m example.cohort_validation.run --config example/cohort_validation/config.json --output /tmp/cohort-v2-smoke --mode smoke --workers 2
PYTHONDONTWRITEBYTECODE=1 .venv-benchmark/bin/python -m example.cohort_validation.run --config example/cohort_validation/config.json --output results/cohort_validation_v2 --workers 4
PYTHONDONTWRITEBYTECODE=1 .venv-benchmark/bin/python -m example.cohort_validation.analyze --input results/cohort_validation_v2
```

Use `--workers 2` or `--workers 4` with a space when running the commands. Raw task arrivals, unique provider completions, financial booking components, actual cash debits and realized income are preserved. Costs overlap the auxiliary UTC target, and realized income shares fulfillment events with TCR. Both accounting scopes are reported. The six original utility-ratio bins at N100 cannot span the reference, so this study cannot establish the full two-sided nonmonotonic claim.
