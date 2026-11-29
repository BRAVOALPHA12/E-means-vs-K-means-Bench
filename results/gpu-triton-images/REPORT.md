# E-means versus k-means: measured CUDA results

300 completed fits. Official FAISS triton float32 e-means and a full-batch Lloyd reference sharing its exact upstream assignment primitive; GPU timing is CUDA synchronized. This baseline is not Flash-KMeans and does not reproduce the paper's GPU comparison; shared float32 starting centroids and fixed threads. See config.json, environment.json, datasets.json and runs.jsonl for the complete evidence.

## Five e-means epochs versus 25 Lloyd iterations

Loss ratios below 1 favor e-means; speedups above 1 favor e-means. Brackets are pointwise 95% paired bootstrap intervals over optimization seeds. The 1% loss tolerance was fixed before the experiment. These intervals describe optimization variability on fixed datasets; they are not population confidence or family-wise tests.

| Dataset | Initialization | Pairs | Test MSE ratio [95% CI] | Training speedup [95% CI] | Finding |
|---|---|---:|---:|---:|---|
| cifar10_resnet18 | kmeans++ | 5 | 0.999 [0.994, 1.000] | 0.95x [0.51, 1.23] | mixed or inconclusive |
| cifar10_resnet18 | random | 5 | 0.999 [0.993, 1.000] | 0.70x [0.49, 1.25] | mixed or inconclusive |
| cifar10_resnet18_longtail | kmeans++ | 5 | 1.001 [0.994, 1.005] | 0.49x [0.35, 1.64] | mixed or inconclusive |
| cifar10_resnet18_longtail | random | 5 | 0.997 [0.995, 1.003] | 0.46x [0.38, 1.10] | mixed or inconclusive |
| cifar10_resnet18_longtail_balanced_test | kmeans++ | 5 | 1.001 [0.985, 1.008] | 0.52x [0.48, 0.68] | mixed or inconclusive |
| cifar10_resnet18_longtail_balanced_test | random | 5 | 1.002 [0.997, 1.008] | 0.48x [0.28, 0.85] | k-means faster at comparable or lower loss |

## Equal computation: five passes each

| Dataset | Initialization | Test MSE ratio [95% CI] | Training speedup |
|---|---|---:|---:|
| cifar10_resnet18 | kmeans++ | 0.990 [0.989, 0.994] | 0.21x |
| cifar10_resnet18 | random | 0.990 [0.984, 0.995] | 0.24x |
| cifar10_resnet18_longtail | kmeans++ | 0.994 [0.991, 1.004] | 0.12x |
| cifar10_resnet18_longtail | random | 0.995 [0.989, 0.997] | 0.14x |
| cifar10_resnet18_longtail_balanced_test | kmeans++ | 0.999 [0.984, 1.007] | 0.13x |
| cifar10_resnet18_longtail_balanced_test | random | 0.999 [0.996, 1.009] | 0.10x |

## Validation-target comparison

For each seed, the target is Lloyd-25 validation MSE plus 1%. Among independent e-means fits at 1, 2, 3 and 5 epochs that meet it, select the lowest measured training time. Unreached targets remain unreached. This grid estimate excludes the cost of trying the other configurations and is not a continuous time-to-target measurement. Test loss is evaluated only after selection.

| Dataset | Initialization | Reached / total | Median speedup among reached |
|---|---|---:|---:|
| cifar10_resnet18 | kmeans++ | 5 / 5 | 1.18x |
| cifar10_resnet18 | random | 5 / 5 | 1.37x |
| cifar10_resnet18_longtail | kmeans++ | 5 / 5 | 0.57x |
| cifar10_resnet18_longtail | random | 5 / 5 | 0.86x |
| cifar10_resnet18_longtail_balanced_test | kmeans++ | 5 / 5 | 0.62x |
| cifar10_resnet18_longtail_balanced_test | random | 5 / 5 | 0.48x |

## Rare-group diagnostics and revival ablation

Class predictions use a cluster-to-majority-class map learned on training data. The ablation disables revival while keeping the same data, starts, seeds and epoch budget. Oracle initialization is a controlled synthetic mechanism test.

| Dataset | Initialization | Algorithm | Median rare recall | Median rare MSE | Median splits |
|---|---|---|---:|---:|---:|
| cifar10_resnet18_longtail | kmeans++ | emeans | 0.000 | 0.257 | 2 |
| cifar10_resnet18_longtail | kmeans++ | emeans_no_revival | 0.000 | 0.260 | 0 |
| cifar10_resnet18_longtail | kmeans++ | lloyd | 0.000 | 0.257 | 0 |
| cifar10_resnet18_longtail | random | emeans | 0.000 | 0.259 | 3 |
| cifar10_resnet18_longtail | random | emeans_no_revival | 0.000 | 0.256 | 0 |
| cifar10_resnet18_longtail | random | lloyd | 0.000 | 0.258 | 0 |
| cifar10_resnet18_longtail_balanced_test | kmeans++ | emeans | 0.000 | 0.254 | 2 |
| cifar10_resnet18_longtail_balanced_test | kmeans++ | emeans_no_revival | 0.000 | 0.255 | 0 |
| cifar10_resnet18_longtail_balanced_test | kmeans++ | lloyd | 0.000 | 0.253 | 0 |
| cifar10_resnet18_longtail_balanced_test | random | emeans | 0.000 | 0.254 | 3 |
| cifar10_resnet18_longtail_balanced_test | random | emeans_no_revival | 0.000 | 0.255 | 0 |
| cifar10_resnet18_longtail_balanced_test | random | lloyd | 0.000 | 0.254 | 0 |

## Limits

These are laptop CUDA measurements on modest fixed datasets, not a reproduction of the paper's large GPU workloads. Data loading, embedding extraction, initialization and evaluation are excluded from training time and recorded separately where applicable. Common initialization is charged to both methods in the raw initialization_plus_fit_seconds field. CPU seconds and assignment counts are work proxies, not energy measurements. RSS is sampled in a shared process and cannot support isolated peak-memory claims. Timings below a few milliseconds are noisy. Only optimization seeds vary; the data draws are fixed. Synthetic stress cases test specific mechanisms and do not estimate real-world failure rates. No GPU speedup is inferred from CPU results.

## Research sources

- [Original e-means preprint](https://arxiv.org/abs/2611.09501)
- [Official FAISS implementation](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means)
- [Authors' reproduction instructions](https://github.com/facebookresearch/faiss/tree/main/benchs/e_means)
- [Small Is Not Dead](https://arxiv.org/abs/2611.18238)
- [Two Counterexamples for e-means](https://arxiv.org/abs/2611.22065)
