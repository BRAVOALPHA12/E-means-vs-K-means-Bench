# E-means versus k-means: measured CUDA results

350 completed fits. Official FAISS triton float32 e-means and a full-batch Lloyd reference sharing its exact upstream assignment primitive; GPU timing is CUDA synchronized. This baseline is not Flash-KMeans and does not reproduce the paper's GPU comparison; shared float32 starting centroids and fixed threads. See config.json, environment.json, datasets.json and runs.jsonl for the complete evidence.

## Five e-means epochs versus 25 Lloyd iterations

Loss ratios below 1 favor e-means; speedups above 1 favor e-means. Brackets are pointwise 95% paired bootstrap intervals over optimization seeds. The 1% loss tolerance was fixed before the experiment. These intervals describe optimization variability on fixed datasets; they are not population confidence or family-wise tests.

| Dataset | Initialization | Pairs | Test MSE ratio [95% CI] | Training speedup [95% CI] | Finding |
|---|---|---:|---:|---:|---|
| balanced_32d | kmeans++ | 5 | 1.000 [0.823, 1.000] | 0.89x [0.74, 1.50] | mixed or inconclusive |
| balanced_32d | random | 5 | 0.870 [0.669, 0.945] | 0.85x [0.77, 2.01] | mixed or inconclusive |
| embedding_like_64d | kmeans++ | 5 | 0.994 [0.993, 1.004] | 0.35x [0.30, 0.55] | k-means faster at comparable or lower loss |
| embedding_like_64d | random | 5 | 0.994 [0.987, 1.014] | 0.26x [0.21, 0.58] | mixed or inconclusive |
| rare_isolated_8d | kmeans++ | 5 | 1.812 [1.811, 1.812] | 0.20x [0.16, 0.44] | k-means lower loss |
| rare_isolated_8d | oracle | 5 | 1.811 [1.811, 1.812] | 0.19x [0.16, 0.49] | k-means lower loss |
| rare_isolated_8d | random | 5 | 1.000 [0.993, 1.249] | 0.24x [0.18, 0.32] | k-means faster at comparable or lower loss |

## Equal computation: five passes each

| Dataset | Initialization | Test MSE ratio [95% CI] | Training speedup |
|---|---|---:|---:|
| balanced_32d | kmeans++ | 1.000 [0.823, 1.000] | 0.20x |
| balanced_32d | random | 0.870 [0.669, 0.945] | 0.23x |
| embedding_like_64d | kmeans++ | 0.981 [0.976, 0.992] | 0.08x |
| embedding_like_64d | random | 0.978 [0.974, 0.983] | 0.08x |
| rare_isolated_8d | kmeans++ | 1.812 [1.811, 1.812] | 0.04x |
| rare_isolated_8d | oracle | 1.811 [1.811, 1.812] | 0.05x |
| rare_isolated_8d | random | 1.000 [0.993, 1.249] | 0.06x |

## Validation-target comparison

For each seed, the target is Lloyd-25 validation MSE plus 1%. Among independent e-means fits at 1, 2, 3 and 5 epochs that meet it, select the lowest measured training time. Unreached targets remain unreached. This grid estimate excludes the cost of trying the other configurations and is not a continuous time-to-target measurement. Test loss is evaluated only after selection.

| Dataset | Initialization | Reached / total | Median speedup among reached |
|---|---|---:|---:|
| balanced_32d | kmeans++ | 5 / 5 | 1.78x |
| balanced_32d | random | 5 / 5 | 1.68x |
| embedding_like_64d | kmeans++ | 5 / 5 | 1.26x |
| embedding_like_64d | random | 5 / 5 | 1.16x |
| rare_isolated_8d | kmeans++ | 0 / 5 | n/a |
| rare_isolated_8d | oracle | 0 / 5 | n/a |
| rare_isolated_8d | random | 4 / 5 | 0.34x |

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

## Limits

These are laptop CUDA measurements on modest fixed datasets, not a reproduction of the paper's large GPU workloads. Data loading, embedding extraction, initialization and evaluation are excluded from training time and recorded separately where applicable. Common initialization is charged to both methods in the raw initialization_plus_fit_seconds field. CPU seconds and assignment counts are work proxies, not energy measurements. RSS is sampled in a shared process and cannot support isolated peak-memory claims. Timings below a few milliseconds are noisy. Only optimization seeds vary; the data draws are fixed. Synthetic stress cases test specific mechanisms and do not estimate real-world failure rates. No GPU speedup is inferred from CPU results.

## Research sources

- [Original e-means preprint](https://arxiv.org/abs/2611.09501)
- [Official FAISS implementation](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means)
- [Authors' reproduction instructions](https://github.com/facebookresearch/faiss/tree/main/benchs/e_means)
- [Small Is Not Dead](https://arxiv.org/abs/2611.18238)
- [Two Counterexamples for e-means](https://arxiv.org/abs/2611.22065)
