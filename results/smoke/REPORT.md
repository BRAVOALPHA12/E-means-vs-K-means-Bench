# E-means versus k-means: measured CPU results

100 completed fits. Official FAISS 1.16.0 NumPy e-means and FAISS Lloyd; shared float32 starting centroids and fixed threads. See config.json, environment.json, datasets.json and runs.jsonl for the complete evidence.

## Five e-means epochs versus 25 Lloyd iterations

Loss ratios below 1 favor e-means; speedups above 1 favor e-means. Brackets are pointwise 95% paired bootstrap intervals over optimization seeds. The 1% loss tolerance was fixed before the experiment. These intervals describe optimization variability on fixed datasets; they are not population confidence or family-wise tests.

| Dataset | Initialization | Pairs | Test MSE ratio [95% CI] | Training speedup [95% CI] | Finding |
|---|---|---:|---:|---:|---|
| rare_isolated_8d | kmeans++ | 2 | 1.812 [1.811, 1.812] | 0.05x [0.05, 0.06] | k-means lower loss |
| rare_isolated_8d | oracle | 2 | 1.811 [1.811, 1.811] | 0.06x [0.06, 0.06] | k-means lower loss |
| rare_isolated_8d | random | 2 | 1.000 [1.000, 1.000] | 0.39x [0.34, 0.44] | k-means faster at comparable loss |
| tiny_4d | kmeans++ | 2 | 1.000 [1.000, 1.000] | 0.01x [0.01, 0.01] | k-means faster at comparable loss |
| tiny_4d | random | 2 | 1.000 [1.000, 1.000] | 0.01x [0.01, 0.01] | k-means faster at comparable loss |

## Equal computation: five passes each

| Dataset | Initialization | Test MSE ratio [95% CI] | Training speedup |
|---|---|---:|---:|
| rare_isolated_8d | kmeans++ | 1.812 [1.811, 1.812] | 0.06x |
| rare_isolated_8d | oracle | 1.811 [1.811, 1.811] | 0.06x |
| rare_isolated_8d | random | 1.000 [1.000, 1.000] | 0.08x |
| tiny_4d | kmeans++ | 1.000 [1.000, 1.000] | 0.01x |
| tiny_4d | random | 1.000 [1.000, 1.000] | 0.01x |

## Validation-target comparison

For each seed, the target is Lloyd-25 validation MSE plus 1%. Among independent e-means fits at 1, 2, 3 and 5 epochs that meet it, select the lowest measured training time. Unreached targets remain unreached. This grid estimate excludes the cost of trying the other configurations and is not a continuous time-to-target measurement. Test loss is evaluated only after selection.

| Dataset | Initialization | Reached / total | Median speedup among reached |
|---|---|---:|---:|
| rare_isolated_8d | kmeans++ | 0 / 2 | n/a |
| rare_isolated_8d | oracle | 0 / 2 | n/a |
| rare_isolated_8d | random | 2 / 2 | 0.60x |
| tiny_4d | kmeans++ | 2 / 2 | 0.01x |
| tiny_4d | random | 2 / 2 | 0.01x |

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

These are laptop CPU measurements on modest fixed datasets, not a reproduction of the paper's large GPU workloads. Data loading, embedding extraction, initialization and evaluation are excluded from training time and recorded separately where applicable. Common initialization is charged to both methods in the raw initialization_plus_fit_seconds field. CPU seconds and assignment counts are work proxies, not energy measurements. RSS is sampled in a shared process and cannot support isolated peak-memory claims. Timings below a few milliseconds are noisy. Only optimization seeds vary; the data draws are fixed. Synthetic stress cases test specific mechanisms and do not estimate real-world failure rates. No GPU speedup is inferred from CPU results.

## Research sources

- [Original e-means preprint](https://arxiv.org/abs/2611.09501)
- [Official FAISS implementation](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means)
- [Authors' reproduction instructions](https://github.com/facebookresearch/faiss/tree/main/benchs/e_means)
- [Small Is Not Dead](https://arxiv.org/abs/2611.18238)
- [Two Counterexamples for e-means](https://arxiv.org/abs/2611.22065)
