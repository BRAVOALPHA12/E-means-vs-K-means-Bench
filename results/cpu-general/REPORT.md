# E-means versus k-means: measured CPU results

1320 completed fits. Official FAISS 1.16.0 NumPy e-means and FAISS Lloyd; shared float32 starting centroids and fixed threads. See config.json, environment.json, datasets.json and runs.jsonl for the complete evidence.

## Five e-means epochs versus 25 Lloyd iterations

Loss ratios below 1 favor e-means; speedups above 1 favor e-means. Brackets are pointwise 95% paired bootstrap intervals over optimization seeds. The 1% loss tolerance was fixed before the experiment. These intervals describe optimization variability on fixed datasets; they are not population confidence or family-wise tests.

| Dataset | Initialization | Pairs | Test MSE ratio [95% CI] | Training speedup [95% CI] | Finding |
|---|---|---:|---:|---:|---|
| balanced_32d | kmeans++ | 10 | 1.000 [1.000, 1.000] | 0.17x [0.15, 0.73] | k-means faster at comparable or lower loss |
| balanced_32d | random | 10 | 0.859 [0.750, 0.990] | 1.01x [0.91, 1.04] | mixed or inconclusive |
| embedding_like_64d | kmeans++ | 10 | 0.997 [0.994, 1.001] | 1.00x [0.96, 1.07] | mixed or inconclusive |
| embedding_like_64d | random | 10 | 0.997 [0.993, 1.003] | 0.98x [0.91, 1.00] | mixed or inconclusive |
| low_dimensional_2d | kmeans++ | 10 | 0.998 [0.975, 1.003] | 0.14x [0.12, 0.15] | mixed or inconclusive |
| low_dimensional_2d | random | 10 | 0.997 [0.991, 1.002] | 0.14x [0.13, 0.15] | k-means faster at comparable or lower loss |
| overlap_anisotropic_32d | kmeans++ | 10 | 0.999 [0.991, 1.000] | 0.82x [0.70, 0.86] | k-means faster at comparable or lower loss |
| overlap_anisotropic_32d | random | 10 | 0.999 [0.987, 1.000] | 0.84x [0.82, 0.86] | mixed or inconclusive |
| rare_isolated_8d | kmeans++ | 10 | 1.812 [1.811, 1.812] | 0.06x [0.05, 0.06] | k-means lower loss |
| rare_isolated_8d | oracle | 10 | 1.811 [1.811, 1.812] | 0.05x [0.05, 0.06] | k-means lower loss |
| rare_isolated_8d | random | 10 | 1.000 [1.000, 1.124] | 0.40x [0.39, 0.42] | k-means faster at comparable or lower loss |
| tiny_4d | kmeans++ | 10 | 1.000 [1.000, 1.538] | 0.01x [0.01, 0.01] | k-means faster at comparable or lower loss |
| tiny_4d | random | 10 | 0.825 [0.583, 1.000] | 0.01x [0.01, 0.01] | mixed or inconclusive |

## Equal computation: five passes each

| Dataset | Initialization | Test MSE ratio [95% CI] | Training speedup |
|---|---|---:|---:|
| balanced_32d | kmeans++ | 1.000 [1.000, 1.000] | 0.17x |
| balanced_32d | random | 0.859 [0.750, 0.990] | 0.22x |
| embedding_like_64d | kmeans++ | 0.983 [0.981, 0.992] | 0.22x |
| embedding_like_64d | random | 0.981 [0.975, 0.988] | 0.22x |
| low_dimensional_2d | kmeans++ | 0.942 [0.899, 0.981] | 0.03x |
| low_dimensional_2d | random | 0.913 [0.881, 0.964] | 0.03x |
| overlap_anisotropic_32d | kmeans++ | 0.975 [0.970, 0.995] | 0.20x |
| overlap_anisotropic_32d | random | 0.970 [0.958, 0.977] | 0.19x |
| rare_isolated_8d | kmeans++ | 1.812 [1.811, 1.812] | 0.05x |
| rare_isolated_8d | oracle | 1.811 [1.811, 1.812] | 0.05x |
| rare_isolated_8d | random | 1.000 [1.000, 1.124] | 0.09x |
| tiny_4d | kmeans++ | 1.000 [1.000, 1.538] | 0.01x |
| tiny_4d | random | 0.645 [0.533, 1.000] | 0.01x |

## Validation-target comparison

For each seed, the target is Lloyd-25 validation MSE plus 1%. Among independent e-means fits at 1, 2, 3 and 5 epochs that meet it, select the lowest measured training time. Unreached targets remain unreached. This grid estimate excludes the cost of trying the other configurations and is not a continuous time-to-target measurement. Test loss is evaluated only after selection.

| Dataset | Initialization | Reached / total | Median speedup among reached |
|---|---|---:|---:|
| balanced_32d | kmeans++ | 10 / 10 | 0.61x |
| balanced_32d | random | 9 / 10 | 3.42x |
| embedding_like_64d | kmeans++ | 10 / 10 | 4.60x |
| embedding_like_64d | random | 10 / 10 | 3.49x |
| low_dimensional_2d | kmeans++ | 10 / 10 | 0.22x |
| low_dimensional_2d | random | 10 / 10 | 0.22x |
| overlap_anisotropic_32d | kmeans++ | 10 / 10 | 2.46x |
| overlap_anisotropic_32d | random | 9 / 10 | 3.02x |
| rare_isolated_8d | kmeans++ | 0 / 10 | n/a |
| rare_isolated_8d | oracle | 0 / 10 | n/a |
| rare_isolated_8d | random | 8 / 10 | 0.60x |
| tiny_4d | kmeans++ | 10 / 10 | 0.01x |
| tiny_4d | random | 10 / 10 | 0.01x |

## Rare-group diagnostics and revival ablation

Class predictions use a cluster-to-majority-class map learned on training data. The ablation disables revival while keeping the same data, starts, seeds and epoch budget. Oracle initialization is a controlled synthetic mechanism test.

| Dataset | Initialization | Algorithm | Median rare recall | Median rare MSE | Median splits |
|---|---|---|---:|---:|---:|
| rare_isolated_8d | kmeans++ | emeans | 0.000 | 1064.860 | 1 |
| rare_isolated_8d | kmeans++ | emeans_no_revival | 1.000 | 10.003 | 0 |
| rare_isolated_8d | kmeans++ | lloyd | 1.000 | 10.003 | 0 |
| rare_isolated_8d | oracle | emeans | 0.000 | 1064.860 | 1 |
| rare_isolated_8d | oracle | emeans_no_revival | 1.000 | 10.003 | 0 |
| rare_isolated_8d | oracle | lloyd | 1.000 | 10.003 | 0 |
| rare_isolated_8d | random | emeans | 0.000 | 1064.860 | 0 |
| rare_isolated_8d | random | emeans_no_revival | 0.000 | 1064.860 | 0 |
| rare_isolated_8d | random | lloyd | 0.000 | 1064.860 | 0 |

## Low-dimensional default versus explicit count revival

FAISS 1.16.0 disables revival by default at d <= 2. The following ratios compare explicit unused_threshold=0.1 with that installed default, at five epochs from identical starts. This is a parameter ablation, not an exact reimplementation of the older paper recipe.

| Dataset | Initialization | Explicit/default test MSE ratio [95% CI] |
|---|---|---:|
| low_dimensional_2d | kmeans++ | 1.000 [1.000, 1.000] |
| low_dimensional_2d | random | 1.000 [1.000, 1.000] |

## Limits

These are laptop CPU measurements on modest fixed datasets, not a reproduction of the paper's large GPU workloads. Data loading, embedding extraction, initialization and evaluation are excluded from training time and recorded separately where applicable. Common initialization is charged to both methods in the raw initialization_plus_fit_seconds field. CPU seconds and assignment counts are work proxies, not energy measurements. RSS is sampled in a shared process and cannot support isolated peak-memory claims. Timings below a few milliseconds are noisy. Only optimization seeds vary; the data draws are fixed. Synthetic stress cases test specific mechanisms and do not estimate real-world failure rates. No GPU speedup is inferred from CPU results.

## Research sources

- [Original e-means preprint](https://arxiv.org/abs/2611.09501)
- [Official FAISS implementation](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means)
- [Authors' reproduction instructions](https://github.com/facebookresearch/faiss/tree/main/benchs/e_means)
- [Small Is Not Dead](https://arxiv.org/abs/2611.18238)
- [Two Counterexamples for e-means](https://arxiv.org/abs/2611.22065)
