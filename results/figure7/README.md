# Figure 7: mean and median capability

[Download the vector PDF](figure7_mean_median.pdf).

This is the latest Chinese-language redraw, using the existing original-code
reproduction with N=100 and seeds 0, 1, 2, 3, 4. It is separate from the N=16,
seeds 13400-13419 baseline comparison in `results/paper20`.

The displayed times are 80, 130 and 200. Each seed's within-mechanism mean and
median is calculated first; markers show their equally weighted average across
five seeds. Error bars are sample standard deviations across seeds (ddof=1).
They are not confidence intervals or significance tests.

The complete 2,000 snapshot records, including time 30, are retained here. Time
30 has nonpositive average individual utility in three seeds, including a
near-zero denominator in seed 0, making normalized capability unstable. The
figure supports the RL > IL > Rules ordering of averaged means and medians at
the three displayed middle/later observations, not at every time or in every run.

These records are reproduction data, not the published figure's original raw
data. No capability formula or observation value was changed for this redraw.
The PDF contains embedded Chinese text and vector elements, rather than a
raster screenshot. SHA-256 values are recorded in MANIFEST.json.
