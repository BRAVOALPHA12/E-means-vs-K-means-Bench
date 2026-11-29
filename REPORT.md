# E-means vs. k-means: a short experimental report

**21 November 2026 · 2,970 completed clustering fits · 62 downstream evaluations**

## Question and scope

Can e-means improve clustering quality with less training work on a consumer machine, while preserving rare groups and useful image representations?

The study covers synthetic conditions, actual image embeddings and downstream curation on an RTX 3060 Laptop GPU with 6 GB VRAM. Dependencies are pinned in project-local uv environments.

## Method

CPU uses official FAISS 1.16.0 NumPy e-means and FAISS Lloyd. GPU uses official float32 e-means with native or Triton assignment and a full-batch Lloyd reference using the same assignment primitive. **The GPU baseline is not Flash-KMeans.** TF32 and automatic BF16 conversion are disabled.

Methods receive identical data and initial centroids; random-row and k-means++ starts are separate. CPU runs use ten paired seeds; GPU and curation runs use five. Subsampling is disabled and fit order randomized.

Final assignments are recomputed. Primary quality is held-out mean squared distance. Warm training time excludes preparation, initialization, transfers and evaluation. Intervals below are pointwise 95% paired bootstrap intervals over optimization seeds on fixed datasets.

## Main clustering results

Unless stated otherwise, compare **five e-means epochs with 25 Lloyd iterations**. Loss ratios below 1 and training-time ratios above 1 favor e-means.

| Condition | e-means / Lloyd test MSE [95% CI] | Lloyd / e-means training time [95% CI] |
|---|---:|---:|
| Rare isolated group / CPU / k-means++ | 1.812 [1.811, 1.812] | 0.06x [0.05, 0.06] |
| 30k x 64d, k=64 / Triton / k-means++ | 0.994 [0.993, 1.004] | 0.35x [0.30, 0.55] |
| 100k x 128d, k=512 / Triton / random (exploratory) | 0.981 [0.973, 0.986] | 1.28x [1.06, 2.49] |

The 100k-vector extension is exploratory: 1.9% lower loss and 1.28x training speedup. Equal-pass results and the entire matrix remain in the [full reports](results/INDEX.md).

The rare component has 0.6% of rows, below the default revival share of 1.25% for k=8. With k-means++ starts, median rare recall was 100% for Lloyd, 0% for default e-means and 100% without revival. Recall uses a training-derived majority-class map. This supports a [known failure mechanism](https://github.com/facebookresearch/faiss/issues/5907); disabling revival is not a general remedy.

## Real image embeddings and curation

CIFAR-10 uses frozen ResNet-18 embeddings: 5,000 training and disjoint 2,000-example validation/test samples. A long-tailed variant has a 100:1 training prior. CPU Lloyd was faster at comparable loss across image conditions; GPU outcomes were mixed. [Image results](results/gpu-triton-images/REPORT.md).

Curation selects 10%/25% subsets without labels, then fits a validation-selected logistic-regression probe. Random selection and full data are controls.

At 25% retention on balanced training data, median test accuracy was 81.2% with e-means, 81.7% with Lloyd and 81.1% with random selection (84.5% using all available training data). This is a frozen-feature linear-probe result, not full image-model retraining.

All four paired accuracy intervals include zero. All subset selectors have 0% median rare-class recall on long-tailed training; this pipeline outcome cannot be attributed to revival alone. All classifier fits converged. [Curation evidence](results/curation/REPORT.md).

## Interpretation and limits

E-means improved the measured larger-workload trade-off. Smaller inputs and rare groups need separate evaluation; curation did not establish a clear accuracy advantage.

Data draws are fixed; only optimizer/selection seeds vary. Five-seed GPU intervals are limited, timings are laptop-specific, and a frozen-feature probe does not establish full vision-model training performance. The fit count is not a count of independent datasets.

[Protocol](docs/PROTOCOL.md) · [Research sources](docs/RESEARCH.md) · [Reproduction commands](docs/RUNNING.md) · [All results](results/INDEX.md)


## Version 2 addendum

The V1 evidence and conclusions above are retained. The extension compares official Flash-KMeans with e-means on product-image search, across FP16, BF16 and IEEE FP32.

E-means reached the paired loss target faster in 60/60 cases; Flash completed equal low-precision passes faster and won several low-probe product-search comparisons. These use a different baseline and application from V1.

[Read the complete V2 report, figures and limitations](experiments/v2_flash/analysis/REPORT.md).
