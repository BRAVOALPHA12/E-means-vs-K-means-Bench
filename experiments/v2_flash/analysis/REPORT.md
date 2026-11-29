# E-means versus Flash-KMeans: completed product-image study

21 November 2026. **1,220 fit configurations, 140 IVF indexes, 560 search settings.**
The detached campaign took 110.7 minutes (13:02–14:52 IST).

E-means was faster to reach Flash-KMeans's 25-iteration validation loss in all **60/60**
paired precision/workload/cluster/seed cases. The median speedups were **1.58–4.08x in
FP16**, **1.75–4.34x in BF16**, and **7.71–18.37x in IEEE FP32**. Product-search gains
were small and inconsistent, and Flash-KMeans won several low-probe search comparisons.

The practical result is stronger evidence for efficient centroid training than for
improved product-search quality. These are measurements on one fixed dataset and one
laptop, not 60 independent dataset replications.

## What we tested

Stanford Online Products: 120,053 images, frozen ImageNet ResNet-18, L2-normalized
512-dimensional FP32 embeddings. Fit clustering on 53,597 official training images,
validate on 5,954 other training images, and search 57,502 gallery images with 3,000
queries from official test products. Training and test product identities are disjoint.
The embedding model was not fine-tuned for product identity.

The controlled long-tail workload retains 5% of one training supercategory (bicycles),
leaving 50,034 fitting images and 5,558 validation images; the search queries/gallery
remain identical. Cluster counts are 256 and 1,024; optimizer seeds are 10–14. Both
algorithms receive the same initial rows across precisions and budgets.

The official released implementations are FAISS 1.16.0 e-means and Flash-KMeans 0.3.1,
running unmodified on an RTX 3060 Laptop GPU (6 GB) with Triton on Windows. Tensor
representation and accumulator behavior follow each upstream implementation. FP32
uses IEEE dot arithmetic with TF32 disabled; FP16/BF16 e-means retain FP32 centroid
state while Flash stores its centers in the requested representation.

## Clustering: faster at the measured loss target

For each seed, independently train each e-means budget and select the first measured
budget whose validation MSE meets the paired Flash@25 MSE. Every seed crossed within
the tested range: 1.4–5.0 epochs overall. Group medians were 1.8–2.8 epochs. Every
crossing was faster than its matched-precision Flash@25 baseline.

| Precision | Training distribution | Clusters | e-means epochs | Flash@25 ms | e-means ms | Paired speedup |
| --- | --- | --- | --- | --- | --- | --- |
| FP16 | Natural | 256 | 2.6 | 57.2 | 35.9 | 1.59x |
| FP16 | Natural | 1,024 | 2.0 | 167.3 | 44.4 | 3.74x |
| FP16 | Long-tail | 256 | 2.2 | 56.2 | 35.5 | 1.58x |
| FP16 | Long-tail | 1,024 | 1.8 | 171.3 | 40.8 | 4.08x |
| BF16 | Natural | 256 | 2.6 | 58.6 | 34.5 | 1.75x |
| BF16 | Natural | 1,024 | 1.8 | 181.8 | 41.8 | 4.34x |
| BF16 | Long-tail | 256 | 2.2 | 61.4 | 30.9 | 2.02x |
| BF16 | Long-tail | 1,024 | 2.0 | 160.4 | 45.3 | 3.54x |
| FP32 | Natural | 256 | 2.8 | 265.7 | 35.0 | 7.71x |
| FP32 | Natural | 1,024 | 2.0 | 982.4 | 60.9 | 16.24x |
| FP32 | Long-tail | 256 | 2.4 | 256.1 | 28.9 | 8.96x |
| FP32 | Long-tail | 1,024 | 1.8 | 922.1 | 50.2 | 18.37x |

Times and epochs are medians over five seeds. Speedup is the median of paired ratios,
which need not equal the ratio of the displayed median times. Uploads, compilation,
warmup, embedding extraction and loss scoring are excluded from warm fit timing.
The full wall-clock campaign includes process isolation and evaluation overhead.

![Matched-quality warm training speedups](matched_quality_speedups.png)

At a simple fixed budget of five epochs, e-means had lower validation MSE than Flash@25
in all 60 matched cases. Mean paired improvements across the 12 groups were **0.20–0.79%**.
At three epochs it won 55/60 cases, showing that a universal short epoch budget would
miss some targets. E-means at ten epochs reduced group-mean MSE by **0.34–1.01%**.

E-means visited 5.6–20% as many training rows as Flash@25 at the chosen crossings.
This is an assignment-work proxy, not measured FLOPs, energy or carbon savings.
Time-to-target excludes the cost of searching the budget grid; a user does not get
that exploratory sweep for free.

![Training time and validation loss curves](training_tradeoffs.png)

## Precision: FP32 inflated the relative speedup, with little quality gain

At matched fixed budgets (Flash@25, e-means@5), changes in group-mean validation MSE
between precisions stayed below 0.08% in magnitude. FP32 gave no consistent loss
improvement. Flash@25 in IEEE FP32 was about 4.6–5.9x slower than its FP16 counterpart.
The 16–18x FP32 e-means speedups therefore compare against a much slower FP32 baseline;
they do not mean FP32 e-means beats the best FP16/BF16 configuration by that factor.

Natural workload, 1,024 clusters, fixed budgets:

| Method and fixed budget | Precision | Median fit ms | Mean validation MSE |
| --- | --- | --- | --- |
| flash@25 | FP16 | 167.27 | 0.2693819 |
| flash@25 | BF16 | 181.84 | 0.2694499 |
| flash@25 | FP32 | 982.38 | 0.2694342 |
| emeans@5 | FP16 | 73.08 | 0.2675734 |
| emeans@5 | BF16 | 75.21 | 0.2675376 |
| emeans@5 | FP32 | 91.43 | 0.2676006 |

For the natural 1,024-cluster target, median e-means crossing times were 44.4 ms in
FP16, 41.8 ms in BF16, and 60.9 ms in FP32. FP16/BF16 are sensible candidates for this
hardware; the small differences do not establish a universal precision winner.
Precision phases ran sequentially, rather than being interleaved, and no thermal or
power telemetry was recorded. Avoid interpreting small timing differences as intrinsic.

E-means did not uniformly use less memory. Across selected pairs, median peak allocated
memory was about 126 MiB for FP16/BF16 e-means versus 103 MiB for Flash, partly because
e-means keeps FP32 source rows resident for per-batch casting. In FP32 those medians
were about 125 MiB versus 206 MiB. These are allocations measured by PyTorch, not total
GPU process memory, and input-residency choices affect the comparison.

## Product search: similar overall, with real Flash-KMeans wins

The learned centroids were injected into FAISS CPU IVF-Flat without retraining. All
indexes store/search the same FP32 gallery vectors using four CPU threads, regardless
of the precision used to train their centroids. Search sweeps nprobe=1,4,16,64; nprobe
is the number of index buckets examined. Equal nprobe does not guarantee equal candidate
counts or query time because bucket sizes differ.

At nprobe=16, average paired product recall@10 differences ranged from **−0.15 to
+0.31 percentage points** across the 12 groups. Eleven of their twelve pointwise 95%
seed-bootstrap intervals include zero. The remaining small positive interval is not
corrected for multiple comparisons and does not establish a universal search advantage.

| Precision | Distribution | Clusters | Flash product R@10 | e-means product R@10 | Paired difference, pp [95% CI] |
| --- | --- | --- | --- | --- | --- |
| FP16 | Natural | 256 | 63.31% | 63.23% | -0.080 [-0.253, +0.093] |
| FP16 | Natural | 1,024 | 60.73% | 60.92% | +0.193 [-0.093, +0.427] |
| FP16 | Long-tail | 256 | 63.21% | 63.23% | +0.027 [-0.207, +0.180] |
| FP16 | Long-tail | 1,024 | 60.67% | 60.87% | +0.200 [-0.100, +0.507] |
| BF16 | Natural | 256 | 63.15% | 63.25% | +0.107 [-0.093, +0.320] |
| BF16 | Natural | 1,024 | 60.73% | 60.86% | +0.133 [-0.173, +0.427] |
| BF16 | Long-tail | 256 | 63.27% | 63.25% | -0.020 [-0.213, +0.147] |
| BF16 | Long-tail | 1,024 | 60.68% | 60.96% | +0.280 [+0.020, +0.607] |
| FP32 | Natural | 256 | 63.27% | 63.27% | -0.000 [-0.167, +0.207] |
| FP32 | Natural | 1,024 | 60.71% | 61.02% | +0.313 [-0.007, +0.633] |
| FP32 | Long-tail | 256 | 63.23% | 63.08% | -0.147 [-0.313, +0.020] |
| FP32 | Long-tail | 1,024 | 60.71% | 60.58% | -0.133 [-0.507, +0.253] |

At nprobe=16, median query-time speedup ratios across groups ranged from 0.95–1.14x.
Warm centroid-training improvements did not translate into comparable query-speed
improvements. Including index population reduced FP16/BF16 fit-plus-build speedups to
roughly 1.09–1.43x; shared embedding extraction took about ten minutes.

The exact FP32 nearest-neighbor reference achieved **65.17% product recall@10** and
**50.27% recall@1** with these embeddings. Exact-neighbor recall@10 is a separate metric:
it asks whether IVF recovered the exact nearest vectors, not whether their product
labels match. Approximate search can sometimes outperform exact search on product
labels, so this reference is not a mathematical upper bound on semantic recall.
Its stored timing includes writing the reference and scoring, and is not an equivalent
warm search benchmark; do not use it to claim an exact-versus-IVF speedup.

![Product search quality versus batch search cost](search_tradeoffs.png)

Observed product-recall wins over the 60 paired configurations at each nprobe:

| Buckets searched | Flash higher recall | e-means higher recall | Ties |
| --- | --- | --- | --- |
| 1 | 37 | 22 | 1 |
| 4 | 41 | 18 | 1 |
| 16 | 26 | 32 | 2 |
| 64 | 22 | 34 | 4 |

These counts reuse the same fixed queries and related fits. They are descriptive,
not independent statistical trials. The 48 search groups and their intervals are
exploratory comparisons; none was selected as a preregistered primary nprobe.

**Concrete counterexample:** on the natural workload with 1,024 clusters and FP16,
at nprobe=1, mean product recall@10 was **35.87% for Flash versus 34.81% for e-means**.
Flash won all five seeds; the mean paired e-means difference was −1.06 percentage
points (pointwise 95% seed-bootstrap interval −1.50 to −0.53). The long-tail FP16
workload similarly favored Flash by 0.87 points at nprobe=1 in all five seeds.
At nprobe=4 on that long-tail workload, Flash won all five seeds by 0.51 points on
average. At nprobe=16 the differences became much smaller.

![Search differences: negative values favor Flash-KMeans](product_search_differences.png)

Flash also completed the same number of low-precision passes faster in every paired
FP16/BF16 comparison at 1,2,3,5,10 passes (200/200 configurations). E-means's advantage
was reaching a better loss with fewer passes. Equal passes do not imply equal solution
quality, so these same-pass results complement the matched-quality comparison.

## Rare groups and revival

Rare-product recall uses the 1,505 query products with at most three matching gallery
images. The underrepresented bicycle category has 157 queries. At nprobe=16, group-mean
rare-product differences were small (−0.11 to +0.57 points); bicycle-category differences
ranged from −0.51 to +1.02 points. This study did not reproduce the earlier synthetic
rare-cluster-collapse failure. A downsampled semantic category is not necessarily an
isolated mode in embedding space, so its absence does not refute that mechanism.

Disabling revival worsened validation MSE in **20/20** BF16 five-epoch paired fits,
including the underrepresented category's loss on the original validation distribution:

| Distribution | Clusters | Loss change without revival | Underrepresented-category loss change |
| --- | --- | --- | --- |
| Natural | 256 | +1.19% | +1.72% |
| Natural | 1,024 | +2.80% | +2.88% |
| Long-tail | 256 | +1.02% | +1.59% |
| Long-tail | 1,024 | +2.50% | +2.51% |

These are matched-budget clustering ablations. The no-revival search indexes were
evaluated at five epochs, while default e-means search indexes use their selected
crossing budgets. Those query results cannot isolate the causal effect of revival
without an additional search evaluation of default e-means at the same five epochs.

## How this relates to the paper and Version 1

The [paper](https://arxiv.org/abs/2611.09501) reports reaching Lloyd@25 loss in 1.4–2.6
epochs, with 10–45x GPU speedups in its embedding benchmarks. Its official timing route
uses BF16 e-means against FP16 Flash-KMeans. Our same pairing gave:

| Distribution | Clusters | Median epochs | Median speedup |
| --- | --- | --- | --- |
| Natural | 256 | 2.8 | 1.60x |
| Natural | 1,024 | 2.0 | 3.97x |
| Long-tail | 256 | 2.0 | 1.95x |
| Long-tail | 1,024 | 2.0 | 3.92x |

This supports the fewer-pass training result on a new application. It does not reproduce
the 10–45x factor in the paper's primary precision pairing on this laptop. The authors'
[reproduction instructions](https://github.com/facebookresearch/faiss/tree/main/benchs/e_means)
use much larger data on H100 GPUs with CuTe kernels; we use approximately 50,000 fitting
images on an RTX 3060 with Triton. Lower speedups here are a workload/hardware transfer
result, not a direct contradiction of measurements on the paper's own configurations.
The FP32 control's large ratios should not be presented as reproduction of that claim.

Version 1 compared against a local shared-primitive Lloyd GPU reference and included
synthetic cases plus image curation. This version measures the official Flash-KMeans
implementation and product search. The baselines and downstream tasks differ; retain
both reports instead of combining their numbers into a single universal winner.

## Integrity, uncertainty and artifacts

The independent audit verified all **1,220 centroid hashes**, all 18 snapshotted source
hashes, feature/split/receipt hashes, full planned fit inventory, every selected search
index and shared initialization across algorithms and precisions. Recomputing the
target crossings agreed with the controller summary. No measurements were changed.

A Windows file-lock error stopped the progress-heartbeat thread. The main controller
continued and completed all fits, indexes and summaries. This affected progress updates,
not the verified measurements. At nprobe=1 some lists contain fewer than ten candidates;
FAISS pads them with −1 and the scorer masks these entries correctly.

Confidence intervals enumerate all 3,125 bootstrap resamples of the five optimizer
seeds. They describe seed variability on this fixed dataset/split/hardware, not
uncertainty across new datasets or production environments. Query-level predictions
were not stored, so paired per-query significance tests cannot be reconstructed from
the aggregate results alone. Results concern a frozen ImageNet encoder, Euclidean
clustering and CPU IVF-Flat retrieval; they do not establish classifier-training gains.

- [Complete derived analysis](analysis.json)
- [Independent audit](audit.json)
- [All paired time-to-target measurements](paired_crossings.csv)
- [All paired search measurements](paired_search.csv)
- [Frozen run plan and source provenance](../results/comparison/run_manifest.json)
- [Raw fit CSV](../results/comparison/fits.csv)
- [Raw fit JSON](../results/comparison/fits/)
- [Raw search JSON](../results/comparison/retrieval/)
- [Original protocol](../PROTOCOL.md)

Reproduce this analysis using the existing project-local uv environment (no installation):

```powershell
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONPYCACHEPREFIX = 'E:\E-means\experiments\v2_flash\.cache\pycache'
.\.venv\Scripts\python.exe experiments\v2_flash\analysis\analyze_results.py
.\.venv\Scripts\python.exe experiments\v2_flash\analysis\render_report.py
```
