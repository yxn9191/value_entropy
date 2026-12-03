# Native-bin reference-domain feasibility

N100 with six original bins has log2(6)<Hbest, preventing a two-sided test. The author previously allowed a separate N8 scenario. Here Hbest=1.5<log2(6); actual coverage must still be demonstrated. Ui, gamma, the six native utility-ratio bins, VE, trained policy and simplified constraints remain unchanged.

Each seed uses320 tasks (40 per provider), chosen by systematic outcome-independent thinning of the native task stream. Prices, costs, types and locations retain their native draws. The same task catalog is used at three fixed ER degrees2,4,6 and two fixed clocks. Initial stocks10000..20000 keep the original eight-provider cohort intact. No cost or fulfillment rule depends on H, reference entropy or any evaluator.

A separate five-seed x three-degree native-clock feasibility batch runs first. It does not compute evaluator/target correlations. Proceed to the already fixed20 fresh holdout seeds only if at least two independent pilot seeds appear below reference and at least two above. All pilot runs remain available; they are not pooled into formal statistics. Failure of this coverage rule is reported instead of adjusting bins, seeds, deadlines, prices or outcomes.

Portable entry points: `python -m example.reference_domain_validation.run --config example/reference_domain_validation/config.json --output FRESH_PATH --mode feasibility --workers 2`, and, only after the declared coverage gate, `--mode run`. Analysis uses `python -m example.reference_domain_validation.analyze --input FULL_REFERENCE_PATH`. Prior natural_v1 and N100 cohort_v2 results are retained alongside this restricted study, regardless of their direction.
