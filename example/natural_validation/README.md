# Natural-dynamics validation

This new, independently seeded factorial experiment replaces assigned financial contracts and synthetic administrative queues with actual original-policy service matching, cooperation, fulfillment, and cash cost events. It does not target a particular ranking or correlation gap.

The original public individual utility, six utility-ratio bins, value-entropy function, RL inference path and trained weights are retained. Previously authorized lifecycle guards are reused. Task prices follow the actual task type. Stable unique-ID hashing replaces address-dependent candidate-set iteration; separate task, graph, resource and behavior streams make pairing reproducible. Constructor inference is enabled before the first step without the legacy reset that could create duplicate arrivals. These changes are explicit runtime repairs, so this is not an untouched publication reproduction.

The frozen grid is 20 new seeds x 3 graph degrees x 2 demand intensities x 2 resource endowments = 240 real runs of 300 steps and 100 providers. Two separate smoke runs check technical integrity without computing evaluation correlations. No condition or seed may be discarded based on ranks.

Run from the repository root:

```sh
PYTHONDONTWRITEBYTECODE=1 .venv-benchmark/bin/python -m example.natural_validation.run --config example/natural_validation/config.json --output /tmp/natural-smoke --mode smoke --workers 2
PYTHONDONTWRITEBYTECODE=1 .venv-benchmark/bin/python -m example.natural_validation.run --config example/natural_validation/config.json --output results/natural_validation_v1 --mode run --workers 3
```

Raw orders, unique provider completions, complete operating-debit ledgers, realized revenues, booking matrices and individual utility inputs are retained per run. Statistics use independent runs as rows and whole seeds as uncertainty clusters. Original six-bin entropy cannot reach Hbest at N100; no claim about full nonmonotonic validation is permitted.
