# External criterion agreement

| Method | TCR Spearman | -ACT Spearman | -UTC Spearman |
| --- | ---: | ---: | ---: |
| Linear | 0.537 +/- 0.113 | 0.741 +/- 0.066 | 0.591 +/- 0.110 |
| Shannon | 0.058 +/- 0.110 | 0.027 +/- 0.104 | 0.035 +/- 0.109 |
| Shannon-P | 0.385 +/- 0.098 | 0.382 +/- 0.090 | 0.372 +/- 0.088 |
| MEREC-CoCoSo | 0.874 +/- 0.082 | 0.769 +/- 0.050 | 0.848 +/- 0.090 |
| CRITIC-EDAS | 0.812 +/- 0.114 | 0.681 +/- 0.080 | 0.779 +/- 0.123 |
| LOPCOW-MARCOS | 0.541 +/- 0.118 | 0.744 +/- 0.062 | 0.595 +/- 0.113 |
| Ours | **0.929 +/- 0.063** | **0.874 +/- 0.031** | **0.916 +/- 0.066** |

Mean +/- sample SD across seeds 13400-13419; 15 cases per seed, 300 physical runs.
Scores and composite weights are fitted once on all 300 calibration inputs; correlations are then computed separately within each seed.
Bold marks the largest mean among the listed methods, without implying statistical significance.
TCR: actual timely completed parent tasks / arrivals. ACT: mean arrival-to-completion time among completed tasks. UTC: actual future total cost / completed tasks.
ACT and UTC are negated before correlation; every column is higher-is-better.
The LOPCOW-MARCOS raw ratio stage uses a relative positive floor of 1e-8 for zero inputs; sensitivities are retained.
