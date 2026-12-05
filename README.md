# Value entropy: final twenty-seed evaluation package

This branch contains the original GitHub implementation plus one standalone
prospective service experiment in `example/paper_validation`. All evaluators
score the same recorded runs offline. They do not control or train the agents.

## Included study

- Exactly 20 seeds: **13400-13419 inclusive**.
- Every seed includes equipment grade counts **1, 2, 4, 8, 16** crossed with
  resource multipliers **0.75, 1.0, 1.25**: **15 cases per seed, 300 runs**.
- Each run contains 16 providers, a 600-tick calibration window and a subsequent
  360-tick business-validation window. The original checkpoint is frozen.
- Retained methods: Linear, Shannon, Shannon-P, MEREC-CoCoSo, CRITIC-EDAS,
  LOPCOW-MARCOS and Ours. The comparator list was finalized after earlier
  exploratory comparisons; it is not a preregistered comparison against all
  available methods. EWM-TOPSIS is excluded at the author's request; no claim
  of superiority over the excluded method is made.

## Paper table and data

- [Latest Fig. 7 vector PDF: N=100, seeds 0-4](results/figure7/figure7_mean_median.pdf)
- [Final table](results/paper20/analysis/paper_table.md)
- [Numeric table, full precision](results/paper20/analysis/paper_table.csv)
- [Sample-level inputs, targets and scores](results/paper20/analysis/primary_samples_and_scores.csv)
- [All 300 original trajectories](results/paper20/trajectories)
- [All seed-level correlations](results/paper20/analysis/per_seed_correlations.csv)
- [Input-information and niche-partition controls](results/paper20/analysis/all_mean_std.csv)
- [Independent event-level audit](results/paper20/audit/VALIDATION.json)
- [Exact replay report](results/paper20/audit/replay.json)
- [Release checks](results/paper20/audit/FINAL_QA.json)
- [SHA-256 file manifest](results/paper20/INTEGRITY.json)
- [Scenario and method definitions](example/paper_validation/README.md)

The displayed value is the mean +/- sample SD of **20 seed-specific Spearman
correlations**, each over 15 cases. Composite weights and scores are fitted once
on the complete cohort's calibration inputs, then held fixed for seed summaries.
This is different from one pooled correlation over 300 runs. Standard deviations
describe seed variation; they do not establish statistical significance.

TCR is actual timely parent-task completions / arrivals. ACT is mean
arrival-to-completion time among completed tasks. UTC is actual future provider
and broker operating cost / completions, including spending on failed work.
ACT and UTC are negated before correlation, so every table column is higher-is-better.

## Reproduce from the preserved trajectories

Use Python 3.10. For audit and offline scoring only:

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements-analysis.txt
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m example.paper_validation.audit --output /tmp/ve-paper-audit
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m example.paper_validation.analyze --audit /tmp/ve-paper-audit --output /tmp/ve-paper-analysis
```

The committed output directories are deliberately not overwritten. The two
commands reconstruct all outcomes, individual utilities, niche entropies, seven
scores and seed statistics from the raw trajectories. They do not require RLlib.

To run the simulator or exact replay, install the full environment:

```bash
.venv/bin/python -m pip install -r requirements-paper-lock.txt
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest example.paper_validation.test_broker example.paper_validation.test_lopcow
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m example.paper_validation.replay --work /tmp/ve-paper-replay --report /tmp/ve-paper-replay.json
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m example.paper_validation.simulate --output /tmp/ve-paper-new-runs --workers 3
```

The full lock is the tested Python 3.10 environment, including the original
RLlib 2.2.0 / PyTorch 2.0.1 checkpoint inference stack. Historical dependencies
are retained to preserve behavior, rather than silently upgrading inference.
The final simulator does not import the offline evaluator module.

## Preservation and scope

Original Python files in `base`, `algorithm` and
`example/cloudManufacturing_network`, and the selected policy files, are
byte-identical to commit `0c211ccf44a3cf6d86bd9cde1cfabf85c881afd2`.
New opt-in wrappers retain the already-recorded scenario's lifecycle accounting,
actual service times, directory discovery and finite admission queue. This is an
additional scenario, not a claim that the original paper used this environment.
U_i, gamma=1, the reference entropy and value-entropy function are unmodified.

All 300 original runs are retained byte-for-byte, including unfavorable cases.
Raw records distinguish matching, service completion, actual payment and parent
fulfillment. All 300 were independently reconstructed, and three fixed cases
across seeds/resources/equipment were physically rerun with identical artifacts.
These checks establish computational consistency in this simulated setting,
not universal model validity or field-data validation.

The source directory was built during scenario exploration. The displayed
mean/SD protocol, final comparator scope and the added LOPCOW-MARCOS baseline
were finalized after those runs. Earlier exploratory configurations are not
independent confirmatory evidence. No parameter or result was changed during
this final cleanup. Original runtime manifests and extraction hashes are retained
under the trajectory directory and `source_provenance.json`.

Only final twenty-seed results are included under `results/`. Existing local
exploratory work, other seed cohorts and user-modified files remain in the
separate development checkout and are not deleted by this submission branch.
