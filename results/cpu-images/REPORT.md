# E-means versus k-means: measured CPU results

600 completed fits. Official FAISS 1.16.0 NumPy e-means and FAISS Lloyd; shared float32 starting centroids and fixed threads. See config.json, environment.json, datasets.json and runs.jsonl for the complete evidence.

## Five e-means epochs versus 25 Lloyd iterations

Loss ratios below 1 favor e-means; speedups above 1 favor e-means. Brackets are pointwise 95% paired bootstrap intervals over optimization seeds. The 1% loss tolerance was fixed before the experiment. These intervals describe optimization variability on fixed datasets; they are not population confidence or family-wise tests.

| Dataset | Initialization | Pairs | Test MSE ratio [95% CI] | Training speedup [95% CI] | Finding |
|---|---|---:|---:|---:|---|
| cifar10_resnet18 | kmeans++ | 10 | 0.999 [0.997, 1.000] | 0.35x [0.33, 0.37] | k-means faster at comparable or lower loss |
| cifar10_resnet18 | random | 10 | 0.999 [0.998, 1.000] | 0.35x [0.34, 0.39] | k-means faster at comparable or lower loss |
| cifar10_resnet18_longtail | kmeans++ | 10 | 0.999 [0.997, 1.001] | 0.25x [0.21, 0.29] | k-means faster at comparable or lower loss |
| cifar10_resnet18_longtail | random | 10 | 0.997 [0.991, 1.000] | 0.27x [0.22, 0.33] | k-means faster at comparable or lower loss |
| cifar10_resnet18_longtail_balanced_test | kmeans++ | 10 | 1.001 [0.996, 1.003] | 0.25x [0.20, 0.31] | k-means faster at comparable or lower loss |
| cifar10_resnet18_longtail_balanced_test | random | 10 | 1.000 [0.997, 1.006] | 0.29x [0.23, 0.33] | k-means faster at comparable or lower loss |

## Equal computation: five passes each

| Dataset | Initialization | Test MSE ratio [95% CI] | Training speedup |
|---|---|---:|---:|
| cifar10_resnet18 | kmeans++ | 0.994 [0.990, 0.994] | 0.10x |
| cifar10_resnet18 | random | 0.993 [0.988, 0.996] | 0.11x |
| cifar10_resnet18_longtail | kmeans++ | 0.994 [0.990, 1.000] | 0.11x |
| cifar10_resnet18_longtail | random | 0.991 [0.988, 0.995] | 0.10x |
| cifar10_resnet18_longtail_balanced_test | kmeans++ | 0.998 [0.992, 1.002] | 0.10x |
| cifar10_resnet18_longtail_balanced_test | random | 0.999 [0.995, 1.005] | 0.11x |

## Validation-target comparison

For each seed, the target is Lloyd-25 validation MSE plus 1%. Among independent e-means fits at 1, 2, 3 and 5 epochs that meet it, select the lowest measured training time. Unreached targets remain unreached. This grid estimate excludes the cost of trying the other configurations and is not a continuous time-to-target measurement. Test loss is evaluated only after selection.

| Dataset | Initialization | Reached / total | Median speedup among reached |
|---|---|---:|---:|
| cifar10_resnet18 | kmeans++ | 10 / 10 | 1.71x |
| cifar10_resnet18 | random | 10 / 10 | 1.78x |
| cifar10_resnet18_longtail | kmeans++ | 10 / 10 | 0.61x |
| cifar10_resnet18_longtail | random | 10 / 10 | 0.92x |
| cifar10_resnet18_longtail_balanced_test | kmeans++ | 10 / 10 | 0.62x |
| cifar10_resnet18_longtail_balanced_test | random | 10 / 10 | 0.96x |

## Rare-group diagnostics and revival ablation

Class predictions use a cluster-to-majority-class map learned on training data. The ablation disables revival while keeping the same data, starts, seeds and epoch budget. Oracle initialization is a controlled synthetic mechanism test.

| Dataset | Initialization | Algorithm | Median rare recall | Median rare MSE | Median splits |
|---|---|---|---:|---:|---:|
| cifar10_resnet18_longtail | kmeans++ | emeans | 0.000 | 0.260 | 2 |
| cifar10_resnet18_longtail | kmeans++ | emeans_no_revival | 0.000 | 0.260 | 0 |
| cifar10_resnet18_longtail | kmeans++ | lloyd | 0.000 | 0.256 | 0 |
| cifar10_resnet18_longtail | random | emeans | 0.000 | 0.257 | 3 |
| cifar10_resnet18_longtail | random | emeans_no_revival | 0.000 | 0.259 | 0 |
| cifar10_resnet18_longtail | random | lloyd | 0.000 | 0.258 | 0 |
| cifar10_resnet18_longtail_balanced_test | kmeans++ | emeans | 0.000 | 0.254 | 2 |
| cifar10_resnet18_longtail_balanced_test | kmeans++ | emeans_no_revival | 0.000 | 0.255 | 0 |
| cifar10_resnet18_longtail_balanced_test | kmeans++ | lloyd | 0.000 | 0.252 | 0 |
| cifar10_resnet18_longtail_balanced_test | random | emeans | 0.000 | 0.253 | 3 |
| cifar10_resnet18_longtail_balanced_test | random | emeans_no_revival | 0.000 | 0.255 | 0 |
| cifar10_resnet18_longtail_balanced_test | random | lloyd | 0.000 | 0.255 | 0 |

## Limits

These are laptop CPU measurements on modest fixed datasets, not a reproduction of the paper's large GPU workloads. Data loading, embedding extraction, initialization and evaluation are excluded from training time and recorded separately where applicable. Common initialization is charged to both methods in the raw initialization_plus_fit_seconds field. CPU seconds and assignment counts are work proxies, not energy measurements. RSS is sampled in a shared process and cannot support isolated peak-memory claims. Timings below a few milliseconds are noisy. Only optimization seeds vary; the data draws are fixed. Synthetic stress cases test specific mechanisms and do not estimate real-world failure rates. No GPU speedup is inferred from CPU results.

## Research sources

- [Original e-means preprint](https://arxiv.org/abs/2611.09501)
- [Official FAISS implementation](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means)
- [Authors' reproduction instructions](https://github.com/facebookresearch/faiss/tree/main/benchs/e_means)
- [Small Is Not Dead](https://arxiv.org/abs/2611.18238)
- [Two Counterexamples for e-means](https://arxiv.org/abs/2611.22065)
