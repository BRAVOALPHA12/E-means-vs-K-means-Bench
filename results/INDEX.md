# Experiment results

All planned experiment phases completed.

**2,970 clustering fits; 62 downstream evaluations.**

- [General CPU: 1,320 fits](cpu-general/REPORT.md)
- [General GPU / native: 350 fits](gpu-native-general/REPORT.md)
- [General GPU / Triton: 350 fits](gpu-triton-general/REPORT.md)
- [GPU scale extension / Triton: 50 fits](gpu-triton-scale/REPORT.md)
- [Image embeddings / CPU: 600 fits](cpu-images/REPORT.md)
- [Image embeddings / Triton: 300 fits](gpu-triton-images/REPORT.md)
- [Image dataset curation and downstream classifier evaluation](curation/REPORT.md)

[Short report](../REPORT.md) · [Protocol](../docs/PROTOCOL.md) · [Run guide](../docs/RUNNING.md)

All wins, losses and inconclusive comparisons are retained. The scale extension is exploratory, and the rare-group stress case adapts an already documented mechanism. GPU comparisons use a shared-primitive Lloyd reference, not Flash-KMeans.


## Version 2 addendum

1,220 additional clustering fits; 140 additional search indexes, each tested at four settings. The original V1 study list above is unchanged.

[V2 full report](../experiments/v2_flash/analysis/REPORT.md) · [Paired training CSV](../experiments/v2_flash/analysis/paired_crossings.csv) · [Paired search CSV](../experiments/v2_flash/analysis/paired_search.csv).
