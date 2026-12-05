# Reproduction and measurement specification

## Scenario

See `scenario.json`. Seeds are 13400 through 13419 inclusive, with all 15
equipment/resource cells per seed. Roles are four A, four B and eight C providers.
Initial topology, arrivals, role ordering and equipment ordering are generated
from explicit seed streams. Calibration uses actual paid single-role contracts.
At tick 600, individual utilities determine fixed provider-directory bins.
Future demand then runs through an actual two-level ranking processor with
40 operation units per tick times the resource multiplier and eight query slots.
Work, comparisons, admissions, rejections and fulfillment are recorded as events.
No entropy, reference entropy or evaluation score generates a business outcome.

## Preserved model definitions

The original `base/utils/env_reward.py` is used directly:

```
U_i(T) = sum_t gamma^(T-t) * (reward_it - cost_it) / T, gamma = 1
P = sum_i U_i
p_k = number of providers in utility bin k / N
H = -sum_k p_k * log2(p_k)
H_best = log2(sqrt(N))
VE = exp(abs((0.884-H_best)/H_best) - abs((H-H_best)/H_best))
Ours = P * VE
Linear = P
Shannon = H
Shannon-P = P * H / log2(number of predefined bins)
```

For the primary `centered_eighth` partition, the relative utility-bin width is
0.125 with the existing fixed offset; there are 50 predefined bins, including
empty bins. This is the distribution of actual individual utilities, not a
manually assigned organization score. Native six-bin and quarter-width
partitions remain fully reported. The primary N=16 reference entropy is 2.

## Common composite inputs

Four information panels are retained without outcome-dependent selection:

1. `financial_plus_H`: calibration revenue (benefit), processing/movement/provider
   operating expense (costs), and utility-distribution entropy (benefit).
2. `profit_loss_plus_H`: positive profit, loss and entropy.
3. `profit_loss_plus_reference_deviation` (primary): positive profit (benefit),
   loss (cost), and abs(H-H_best)/H_best (cost).
4. `operational_reference`: panel 3 plus ex-ante broker capacity (benefit),
   independently profiled directory and provider work (costs).

Every retained composite method receives the identical panel. Constant columns
are removed consistently. TCR, ACT, UTC and future cost/revenue are never inputs.
This permits the baselines to receive the same nonlinear reference-deviation
information as Ours. The exact weights and diagnostics are exported.

MEREC-CoCoSo and CRITIC-EDAS are the existing standard operators extracted without
changing their arithmetic. LOPCOW uses min-max normalization, RMS and sample
standard deviation (ddof=1); MARCOS uses ideal and anti-ideal raw ratio references.
MARCOS requires positive inputs. Existing zero deviations are floored at 1e-8
times each column maximum in its raw ratio stage; LOPCOW weights use unmodified
inputs. The strict undefined domain, 1e-6/1e-10 floors and ddof=0 convention are
reported as sensitivities. Undefined correlation is never substituted with zero.

## Outcomes and statistics

Targets refer only to future parent requests after calibration:

```
TCR = timely actually delivered parents / arrived parents
ACT = mean(completion_tick - arrival_tick) among delivered parents
UTC = (actual future provider charges + actual broker CPU charges) / delivered parents
```

Matching or provider discovery does not count as task completion. Delivery must
occur before its deadline, and ACT is reported with TCR. UTC is auxiliary because
fixed wages and the completed-task denominator make it partly redundant with TCR.

All scores are fitted once on the complete 300-run calibration cohort. Compute
Spearman and Kendall tau-b separately on each seed's 15 cells, then report the
mean and sample standard deviation over all 20 seeds. ACT/UTC are negated.
Pooled 300-run correlations are exported separately, never confused with the
seed means. All included observations and run IDs remain aligned across methods.

## Audit and exact replay

`audit.py` checks all raw trajectories: service chronology, distance, processing
duration, invoice and wage identities, CPU operation sums, ranking comparisons,
finite query admissions and actual parent fulfillment. It hashes every raw file
and checks the byte-preserving copy manifest. `analyze.py` calls the unchanged
individual utility function on reconstructed calibration ledgers and recomputes
all seven scoring methods. `final_qa.py` independently computes Pearson
correlation of average ranks and reconciles every retained score to the frozen
pre-cleanup values. It also checks original source/checkpoint bytes.

`replay.py` reruns these three cases, fixed before replay:

```
seed 13400, grades 1, resource 0.75
seed 13409, grades 4, resource 1.00
seed 13419, grades 16, resource 1.25
```

All physical records must match exactly after decompression. Wall-clock runtime,
warning logs and gzip header timestamps are excluded from physical comparisons.
Neither time steps nor tasks are treated as independent random-seed replicates.

## References

- Shannon (1948), https://doi.org/10.1002/j.1538-7305.1948.tb01338.x.
- MEREC: Keshavarz-Ghorabaee et al. (2021), https://doi.org/10.3390/sym13040525.
- CoCoSo: Yazdani et al. (2019), https://doi.org/10.1108/MD-05-2017-0458.
- MEREC-CoCoSo application: Ertugrul and Ozdarak (2025), https://doi.org/10.3390/su17135826.
- CRITIC: Diakoulaki et al. (1995), https://doi.org/10.1016/0305-0548(94)00059-H.
- EDAS: Keshavarz Ghorabaee et al. (2015), https://doi.org/10.15388/Informatica.2015.57.
- CRITIC-EDAS application: Durak (2025), https://doi.org/10.20409/berj.2025.476.
- LOPCOW-MARCOS application: Asker and Kilinc (2025), https://doi.org/10.30798/makuiibf.1495165.
- LOPCOW: Ecer and Pamucar (2022), https://doi.org/10.1016/j.omega.2022.102690.
- MARCOS: Stevic et al. (2020), https://doi.org/10.1016/j.cie.2019.106231.
- Value entropy: Yu et al. (2025), https://doi.org/10.1109/TSC.2025.3577481.

The 2025 LOPCOW-MARCOS application has a nested root in Eq.(4) and repeated
utility numerator in Eqs.(16)-(17). Standard method definitions are used instead
of copying these displayed inconsistencies; no author-issued erratum is claimed.
The numerical MARCOS fixture is checked against the official pymcdm example.
The general operators are reused with service inputs, not industry-specific
airline indicators. Linear and Shannon-P are constructed structural controls.
