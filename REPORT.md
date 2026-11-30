# E-means vs. k-means: a short experimental report

This report retains the V1 snapshot, then appends V2 and [V2.1](#version-21-addendum). The latest [README](README.md) and [full V2.1 analysis](experiments/v2_1/analysis/DETAILED_FINDINGS.md) cover all three versions.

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

## Version 2.1 addendum

**840 fresh fit configurations · 120 paired selections · 240 retrieval indexes.** V2.1 crosses Stanford Online Products and Oxford Flowers102 with ResNet-18 and DINOv2-S/14, using FP16/BF16/IEEE FP32 and five paired seeds. SOP evaluates matching product identities; Flowers evaluates matching categories. The earlier saved-index budget follow-up remains a separate 60-pair experiment.

| Question | Finding |
|---|---|
| Comparable validation loss | E-means reached 114/120 Flash@25 targets and reached 101 sooner. SOP: 60/60 reached, 59 sooner. Flowers: 54/60 reached, 42 sooner. |
| A Flash timing win | Flowers / ResNet-18 / FP16 / k=32: median warm times 21.14 ms for Flash versus 23.28 ms for selected e-means. Flash was faster in all five seeds. |
| Target misses | Six Flowers/DINOv2 cases, all seed 12 across two k and three precisions, still missed at ten epochs. These repeat two initializations across precision modes. |
| Equal-pass control | Flash was faster in all 80 FP16/BF16 five-pass pairs; e-means had lower validation loss in 72. |
| Equal candidate budgets | At both 0.5% and 1% SOP gallery budgets, Flash had higher median R@10 in 11/12 settings. At 10%, settings split 6–6. Flowers had wins for both methods. |
| Common p95 latency ceilings | Both indexes met held-out ceilings in 112/120 pairs at 0.10 ms, 116/120 at 0.25 ms and 120/120 at 0.50 ms. Feasible-setting recall wins occurred for both methods. |
| Encoder comparison | Exact R@10 improved from 64.567% to 68.267% on SOP and 93.529% to 100.000% on Flowers, ResNet-18 to DINOv2. Flowers is a category-hit result on 510 fixed queries. |

The paper-like BF16 e-means / FP16 Flash comparison produced SOP condition-median warm-fit speedups of **1.59–4.12×**. Adding measured upload and index construction reduced SOP FP16/BF16 gains to about **1.03–1.32×**; build timing is indicative. Feature extraction, compilation and the budget-selection sweep remain excluded. This supports a transfer of the training advantage on SOP, without reproducing a general 10–45× application gain.

Equal candidate counts exclude centroid-routing work. Shared latency allowances permit different observed latencies and are sensitive to the chosen probe grid, calibration headroom and machine variation. Five optimizer seeds on one machine quantify initialization sensitivity on fixed data, rather than broad replication. Architecture, pretraining and preprocessing change together; encoder pretraining overlap has not been audited. V2.1 adds no new long-tail intervention.

[Full findings and technical details](experiments/v2_1/analysis/DETAILED_FINDINGS.md) · [Raw training CSV](experiments/v2_1/results/training.csv) · [Raw retrieval CSV](experiments/v2_1/results/retrieval.csv) · [Audit](experiments/v2_1/analysis/audit.json) · [Run independently](docs/REPRODUCING.md) · [All 12 animations](docs/ANIMATIONS.md)
