# I Tested e-means Against k-means on a 6 GB GPU. Here’s Where Each Wins.

*Updated with a V2 addendum. The original V1 benchmark and curation findings are retained, followed by the official Flash-KMeans/product-search extension. [Jump to V2](#v2-addendum-a-stronger-baseline-a-new-application-and-a-more-useful-answer).*

## V1: the original benchmark and curation study


*A reproducible FAISS study of clustering loss, runtime, rare-group survival, and image dataset curation.*

![A larger GPU workload favors e-means, while a targeted rare-group case favors k-means](../docs/assets/benchmark_overview.png)

On one larger GPU workload, e-means reached lower held-out loss with a **1.28x median training speedup** over 25 Lloyd iterations. On an isolated rare-group stress test, its default configuration produced **81.2% higher held-out loss**. In image dataset curation, the downstream accuracy differences were much less decisive.

That combination is the reason I wanted to run this experiment.

The interesting question was whether e-means improves the quality–computation trade-off on hardware I could actually use, and whether that improvement survives an application where losing a rare category matters.

This project now contains **2,970 completed clustering fits and 62 downstream evaluations**. The count includes different budgets, seeds, initializations and ablations on fixed datasets. It is not a claim to have tested thousands of independent datasets.

> The result is workload-dependent. There is a measured scale advantage, clear k-means wins, and no established downstream accuracy advantage for e-means in this curation study.

## Why e-means is worth testing

The [original e-means preprint](https://arxiv.org/abs/2611.09501) reports substantial GPU speedups on its embedding workloads. Those results involve particular datasets, scales, precision choices, kernels and baselines. A consumer laptop experiment needs its own measurements.

Lloyd’s algorithm repeatedly assigns every point to its nearest centroid and recomputes the cluster means. E-means uses mini-batches and exponentially averaged cluster statistics, with its batch and step recipe selected from fitted scaling laws. Its additional mechanisms include reviving clusters with low estimated usage. I used the [official FAISS implementation](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means), rather than writing a replacement and calling it e-means.

That revival rule also makes rare groups worth examining. [Small Is Not Dead](https://arxiv.org/abs/2611.18238), submitted on 13 November 2026, studies the risk of count-based revival removing useful small clusters. [Two Counterexamples for e-means](https://arxiv.org/abs/2611.22065), submitted on 17 November, examines failure constructions for the published recipe. Both are preprints, and neither establishes a failure frequency for arbitrary real-world embeddings.

![Equal data passes, different update schedules: actual FAISS states on illustrative 2D data](../docs/assets/animations/01_update_rules.gif)

*The animation shows the first pass of a three-pass e-means recipe. Playback represents rows read, not measured wall-clock time.*

The rare-group mechanism is also discussed in [FAISS issue #5907](https://github.com/facebookresearch/faiss/issues/5907). My stress test is an independent adaptation with a new data draw and held-out samples. I am not claiming to have discovered that mechanism.

## The machine, software and baseline

The experiment ran on a Windows laptop with:

- An NVIDIA RTX 3060 Laptop GPU with **6 GB VRAM**.
- Eight physical CPU cores, 16 logical CPUs and approximately 16 GB RAM.
- FAISS 1.16.0, PyTorch 2.9.1, CUDA 12.8 wheels and the compatible Triton Windows package.
- Separate project-local **uv environments** for CPU and GPU dependencies.

The [Triton Windows project](https://github.com/triton-lang/triton-windows) documents RTX 30-series support and bundled compiler tools. In this setup, both the native PyTorch and Triton GPU paths ran successfully. The environments, caches and downloaded weights stay inside the project; the existing Python installation and NVIDIA driver are reused.

The baseline needs a precise description. CPU comparisons use official `faiss.Kmeans`. GPU comparisons use a local full-batch Lloyd reference that shares the official nearest-centroid assignment primitive with e-means. It retains empty centroids.

**This is not a Flash-KMeans comparison or a reproduction of the paper’s optimized GPU benchmark.** It is a controlled consumer-GPU comparison with a documented reference baseline.

Both GPU methods use float32. TF32 and automatic BF16 conversion are disabled. GPU timing is synchronized, and workload/budget warmups run before measured fits. Compilation cost is excluded from warm training times and logged separately in the general benchmark.

## What I tested

The initial general matrix covered balanced mixtures, overlapping anisotropic groups, isolated rare groups, low-dimensional overlap, a tiny workload and an embedding-like mixture. Random-row and k-means++ starts were evaluated separately. Synthetic oracle starts were included only as controlled diagnostics.

After those initial runs, I added a **separate exploratory scale extension**: 100,000 training vectors, 128 dimensions and 512 clusters. Its purpose was to move beyond small-matrix overhead within the 6 GB GPU limit. It was not part of the original matrix, and it should not be presented as a representative average workload.

The real-image track used [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) and frozen [ImageNet-pretrained ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) features. The balanced sample contains 5,000 training images and disjoint validation/test samples of 2,000 images each. Training comes from CIFAR-10’s official training split; validation and test are separate subsets of its official test split.

Each image becomes a 512-dimensional, L2-normalized embedding. I also constructed a fixed 100:1 long-tailed training distribution and evaluated it against both matching and balanced test priors. Clustering remains Euclidean with unconstrained centroids; these are not spherical-clustering results.

## The controls that make the numbers interpretable

Each algorithm receives the **same starting centroids**, float32 data, seed and thread limit. I use one restart and all training rows, explicitly disabling FAISS’s usual training subsampling.

E-means is evaluated at 1, 2, 3 and 5 epochs; Lloyd at 1, 2, 5, 10 and 25 iterations. The main comparison is five e-means epochs against 25 Lloyd iterations, with an additional equal-pass comparison at five each.

Every budget is a fresh complete fit. Because the e-means recipe depends on the requested budget, the plotted budget points are not checkpoints from one continuously monitored trajectory.

Final assignments are recomputed against the final centroids. I do not treat moving-pass objectives or last-pass labels as the final clustering score.

```text
MSE = mean squared distance to the nearest final centroid
loss ratio = e-means test MSE / Lloyd test MSE
training speedup = Lloyd training seconds / e-means training seconds
```

Lower loss ratios favor e-means; speedups above one favor e-means. The tables use paired medians with pointwise 95% bootstrap intervals over optimization seeds: ten CPU seeds and five GPU seeds. A 1% relative loss tolerance was fixed in advance.

These intervals describe optimizer variability on fixed data. They are not population confidence intervals, corrected multiple-comparison tests, or proof of a universal advantage.

## Where the larger workload helped e-means

The three conditions below make the trade-off visible. They are selected examples; the repository retains the entire matrix.

| Condition | e-means / Lloyd test MSE [95% CI] | Lloyd / e-means training time [95% CI] |
|---|---:|---:|
| Rare isolated group / CPU / k-means++ | 1.812 [1.811, 1.812] | 0.06x [0.05, 0.06] |
| 30k x 64d, k=64 / Triton / k-means++ | 0.994 [0.993, 1.004] | 0.35x [0.30, 0.55] |
| 100k x 128d, k=512 / Triton / random (exploratory) | 0.981 [0.973, 0.986] | 1.28x [1.06, 2.49] |

On the exploratory 100k-vector GPU condition, the paired median loss ratio was about 0.981: **1.9% lower test MSE**. The median training speedup was **1.28x**, with a bootstrap interval of **1.06-2.49x**.

That is a useful local result. It is also much more modest than treating the paper’s largest reported speedup as an expectation for this laptop.

The equal-pass result adds context. At five passes each on the same scale condition, the median loss ratio was about 0.967, while the median training speedup was about 0.69x. E-means used its passes effectively for loss, but fewer nominal passes were needed before it produced the training-time advantage in the five-versus-25 comparison.

On the smaller 30k-vector, 64-dimensional Triton condition with k-means++ starts, the training-speedup ratio was **0.35x**. The inverse paired median corresponds to Lloyd being about **2.89x faster**, with very similar loss. GPU execution alone does not guarantee that a mini-batch method is faster.

## Where k-means clearly won: the isolated rare group

This test has seven common groups and one isolated group containing 0.6% of the training points, with k=8. Under count-only revival, the default threshold corresponds to 0.1/k, or 1.25% of total usage. A real small group can therefore fall below the revival threshold.

With matched k-means++ starts, e-means had a median test-loss ratio of **1.812**, or **81.2% higher loss** than Lloyd. The no-revival ablation helps explain what happened:

| Rare-group CPU test, k-means++ | Median rare recall | Median rare MSE | Median revived clusters |
|---|---:|---:|---:|
| Lloyd, 25 iterations | 100% | 10.003 | 0 |
| e-means, default revival, 5 epochs | 0% | 1064.860 | 1 |
| e-means, revival disabled, 5 epochs | 100% | 10.003 | 0 |

![An actual eight-dimensional benchmark seed, projected into 2D: default revival moves the rare-group centroid while the ablation retains it](../docs/assets/animations/02_rare_revival.gif)

*Seed 0 replay with a pause at the first revival. Both traces match official FAISS training output; the playback timeline is deliberately nonlinear.*

Rare recall here uses a cluster-to-majority-class map learned from training assignments. It is an evaluation diagnostic, not a classifier used to guide clustering.

The comparison supports the suspected revival mechanism in this condition. It does not establish that revival should always be disabled. On difficult random starts, an unused centroid can represent wasted capacity, and the ablation has to be judged across the full matrix.

Version details also matter. The installed FAISS implementation already changes its low-dimensional defaults: it disables revival by default at d ≤ 2 and uses the quality batch law at low dimensions. I recorded the resolved recipe instead of assuming the current package exactly matches the original printed recipe.

## What happened on actual image embeddings?

All rows below use k-means++ starts and five e-means epochs versus 25 Lloyd iterations. They are clustering results on frozen embeddings, not classification accuracy. Full reports also include random starts and confidence intervals.

| Image condition / initialization | CPU loss ratio | GPU loss ratio | GPU training speedup |
|---|---:|---:|---:|
| Balanced / k-means++ | 0.999 | 0.999 | 0.95x |
| 100:1 train and test / k-means++ | 0.999 | 1.001 | 0.49x |
| 100:1 train, balanced test / k-means++ | 1.001 | 1.001 | 0.52x |

The image runs do not establish a consistent e-means runtime advantage on this sample size. CPU Lloyd is faster at comparable loss across the image conditions. Several GPU comparisons are mixed, and a long-tail random-start comparison favors Lloyd on runtime.

Clustering loss also does not answer the application question by itself. I wanted to see what happened after choosing actual training examples.

## The real-world experiment: keep 10% or 25% of the images

The curation pipeline sets k equal to the retained-image budget, clusters the cached embeddings, and selects the nearest member of each occupied cluster. Any remaining slots are filled from unseen random rows. Selection uses no class labels and returns exact source indices.

I compare e-means, Lloyd and uniform random selection at identical budgets, plus a full-training-data reference. Each subset trains the same logistic-regression probe on the frozen embeddings. C is chosen from {0.1, 1, 10} using validation accuracy; test data do not select a subset or model.

![Actual selected CIFAR-10 images and a reveal of the measured downstream accuracies](../docs/assets/animations/03_image_curation.gif)

*The illustrated subset is e-means seed 0 at 25% retention. The accuracy bars summarize five selection seeds; the full-data reference uses one classifier grid. Images: CIFAR-10.*

The experiment asks whether the selected subset remains useful for a downstream supervised task. It does not retrain the image encoder or establish what would happen during full neural-network training.

All planned curation evaluations completed. Values below are medians over five selection seeds; the full-data reference is one deterministic classifier grid. All methods use the same held-out balanced test set.

| Training distribution | Kept | e-means accuracy | Lloyd accuracy | Random accuracy | Full-data accuracy |
|---|---:|---:|---:|---:|---:|
| Balanced | 10% | 78.6% | 78.5% | 78.0% | 84.5% |
| Balanced | 25% | 81.2% | 81.7% | 81.1% | 84.5% |
| 100:1 long-tail | 10% | 39.2% | 37.5% | 36.7% | 52.4% |
| 100:1 long-tail | 25% | 43.7% | 42.2% | 42.5% | 52.4% |

| Long-tail training | e-means rare recall | Lloyd rare recall | Random rare recall |
|---|---:|---:|---:|
| 10% retained | 0.0% | 0.0% | 0.0% |
| 25% retained | 0.0% | 0.0% | 0.0% |

Paired comparisons use e-means minus Lloyd for accuracy, in percentage points; selection speedup is Lloyd selection time divided by e-means selection time. Selection includes transfers and representative extraction; it excludes classifier fitting and the common cached-embedding preparation.

| Training distribution | Kept | Accuracy delta, pp [95% CI] | Selection speedup [95% CI] |
|---|---:|---:|---:|
| Balanced | 10% | -0.10 [-1.30, 1.55] | 0.97x [0.83, 1.04] |
| Balanced | 25% | -0.30 [-0.85, 0.70] | 1.08x [0.83, 1.17] |
| 100:1 long-tail | 10% | 0.30 [-1.40, 7.40] | 0.68x [0.50, 0.75] |
| 100:1 long-tail | 25% | 1.05 [-2.15, 6.00] | 0.72x [0.27, 1.10] |

![Downstream accuracy for 10% and 25% subsets, compared with random selection and the full-data reference](../docs/assets/curation_accuracy.png)

The paired accuracy intervals include zero in all four e-means-versus-Lloyd comparisons. There is **no clear downstream accuracy win** for e-means in this experiment. Paired median differences are not necessarily equal to the difference between two separately reported group medians.

The long-tailed results are especially useful. All three subset selectors have zero median recall on the two designated rare classes, while even the full-data probe has very low recall. That is a warning about this complete pipeline, which uses scarce tail labels, unweighted classifier fitting and validation accuracy under the training prior. It is not isolated evidence that revival caused the downstream failure.

Random selection is also an important control: it avoids clustering overhead entirely and remains competitive on the balanced-data accuracy metric. A more sophisticated selector needs to justify that extra work with an application outcome.

## What the timing does—and does not—include

Training-time comparisons exclude initialization, data loading, embedding extraction, transfer and evaluation. Raw records additionally expose initialization-plus-fit time and GPU upload/download costs. Curation selection time includes initialization, transfers, clustering and representative extraction; its pipeline time also includes the classifier grid.

Cached embedding extraction is a common, separately recorded cost. I am not claiming that the entire image-to-classifier workflow becomes 1.28x faster. The scale result concerns clustering training on that particular synthetic condition.

The validation-target analysis is also limited: it selects the fastest observed independent e-means fit that reaches Lloyd-25 validation loss plus 1%. It excludes the cost of trying the other fits. It is a budget-grid estimate, not exact continuous time-to-target or production latency.

## What this could contribute to open source

The strongest contribution here is a reproducible evaluation artifact: paired starts, version-specific recipes, raw per-seed records, negative results and a label-free representative selector.

A useful next step would be an application adapter with a downstream acceptance metric. For image curation, that metric should include accuracy and rare-class coverage. For FAISS index training, it could be index-build time at matched search recall. For annotation sampling, it could be accuracy gained per labeled image.

I would not open an upstream issue claiming the rare-group mechanism as a new discovery. Better contributions could add a new regression case, a clear consumer-GPU reproduction, or an application benchmark that maintainers can run and review.

## Reproduce it

The [GitHub repository](GITHUB_REPO_URL) contains source code, CPU/GPU lockfiles, the protocol, raw records, summaries and figures. After downloading it, a small run starts with:

```powershell
.\scripts\bootstrap.ps1
.\scripts\uv.ps1 run --frozen --extra vision --group dev pytest -q
.\scripts\uv.ps1 run --frozen --extra vision python -m emeans_bench run --suite smoke --seeds 2 --include-oracle --output results/my-smoke
```

The full run guide includes the verified Triton GPU path and image-curation commands. Dataset/model downloads are recreated locally rather than bundled into the repository.

My practical conclusion is to benchmark the loss–runtime trade-off on the workload that matters, keep the baseline strong and explicit, and inspect the rare groups before treating a lower average loss as a successful application.

*Completed-results snapshot: 21 November 2026. All tables use completed result files only. Repeated fits share fixed datasets; the fit count is not a count of independent datasets. Papers cited above are preprints; local consumer-GPU findings should not be generalized to the authors’ large-scale hardware and kernels.*


## V2 addendum: a stronger baseline, a new application, and a more useful answer

The V1 study above was useful for understanding workload size, rare groups, and image
curation. Its GPU baseline was a local full-batch Lloyd reference sharing the upstream
assignment primitive. That leaves a practical question: what happens against the
optimized **Flash-KMeans implementation** used by the paper's timing comparison?

For V2, I kept the V1 results and tested official Flash-KMeans on a new use case:
**product-image search**. I wanted to find out whether cheaper clustering would help
build a useful search index, and whether a lower clustering loss would produce more
correct product matches.

The completed extension contains **1,220 fit configurations and 140
search indexes**, sweeping FP16, BF16 and IEEE FP32 on the same 6 GB RTX 3060 laptop.
The 140 indexes were each tested at four search settings. These are repeated conditions
on one fixed dataset, not thousands of independent real-world datasets.

### What e-means did better, and what Flash-KMeans did better

| Comparison | E-means | Flash-KMeans |
|---|---|---|
| Time to the paired Flash@25 validation-loss target | **Faster in all 60/60 cases.** Median speedups across conditions: 1.58–4.08x in FP16, 1.75–4.34x in BF16. | Required more passes to establish the target. |
| Runtime at equal pass counts in FP16/BF16 | Slower per equal number of passes, but often reached a better solution. | **Faster in all 200/200 same-pass comparisons** at 1, 2, 3, 5 and 10 passes. |
| Product search with very few buckets examined | Lower clustering loss did not ensure better matching-product recall. | **Won several low-probe comparisons**, including all five seeds in the FP16 examples below. |
| Product-search quality at 16 buckets | Small gains and losses; no established general advantage. | Small gains and losses; no established general advantage. |
| Practical precision choice | FP16/BF16 gave useful training performance without a consistent FP32 quality penalty. | FP16/BF16 avoided the much slower IEEE FP32 training baseline. |

This is the distinction I would want when choosing a library for an application:
**e-means improved centroid-training efficiency; Flash retained real advantages in
per-pass runtime and some tightly budgeted searches.**

### The application: an index for matching products

The data is [Stanford Online Products](https://cvgl.stanford.edu/projects/lifted_struct/):
120,053 images covering product identities across 12 supercategories. I extracted
512-dimensional, L2-normalized features from frozen ImageNet ResNet-18 weights. The
encoder was not fine-tuned for product retrieval.

Clustering used 53,597 training images, with 5,954 different training images held out
for validation. Test product identities were disjoint from training product identities.
For search, 3,000 products each supplied one query, and the remaining 57,502 test images
formed the gallery. Every query had at least one matching gallery image.

The second workload retained only 5% of one training supercategory, bicycles, while
keeping the test queries and gallery fixed. This creates a controlled underrepresented
category; it should not be described as the same geometry as V1's isolated rare mode.

I trained 256- and 1,024-cluster models with five paired optimizer seeds. Both algorithms
received the same starting rows. Flash used 1, 2, 3, 5, 10 and 25 full iterations. Each
e-means budget was a fresh fit with its own annealing schedule: 1.0–3.0 epochs in 0.2
increments, followed by 4, 5 and 10 epochs. Those points are independent fits, not
checkpoints of one continuous training run.

For every seed, I selected the first e-means budget that met its paired Flash@25
validation MSE. Selection finished before observing product-search outcomes.

### Finding 1: substantially less training work, modestly better loss

E-means reached the target faster in all 60 paired precision/distribution/cluster/seed
cases. Across the 12 conditions, median crossing budgets were 1.8–2.8 epochs; individual
seeds needed 1.4–5.0 epochs. Three epochs were not sufficient for every case.

At a fixed five-epoch budget, e-means had lower validation MSE than Flash@25 in all 60
cases. The condition-average improvement was 0.20–0.79%. That is a modest quality gain;
the reduction in training work is the more substantial result.

![V2 animation: fewer passes and lower warm training time to the measured loss target](../docs/assets/animations/v2/v2_01_training.gif)

*Upload this GIF to Medium. Natural workload, FP16, k=1,024. Median times are 167.3 ms
for Flash@25 and 44.4 ms for e-means, with a 3.74x median paired speedup. The animation
reveals final measurements; playback speed is not algorithm runtime.*

| Precision | Training distribution | Clusters | Median e-means epochs | Median warm-fit speedup |
|---|---|---:|---:|---:|
| FP16 | Natural | 256 | 2.6 | 1.59x |
| FP16 | Natural | 1,024 | 2.0 | 3.74x |
| FP16 | Long-tail | 256 | 2.2 | 1.58x |
| FP16 | Long-tail | 1,024 | 1.8 | 4.08x |
| BF16 | Natural | 256 | 2.6 | 1.75x |
| BF16 | Natural | 1,024 | 1.8 | 4.34x |
| BF16 | Long-tail | 256 | 2.2 | 2.02x |
| BF16 | Long-tail | 1,024 | 2.0 | 3.54x |
| FP32 | Natural | 256 | 2.8 | 7.71x |
| FP32 | Natural | 1,024 | 2.0 | 16.24x |
| FP32 | Long-tail | 256 | 2.4 | 8.96x |
| FP32 | Long-tail | 1,024 | 1.8 | 18.37x |

Times and epochs are five-seed medians. Speedups are medians of paired ratios and may
differ from ratios of displayed median times. The measured warm fit excludes uploads,
compilation, warmup, embedding extraction, scoring, and the cost of trying the budget
grid. A production user does not get that exploratory grid search for free.

At the selected crossings, e-means visited 5.6–20% as many training rows as Flash@25.
That is a proxy for assignment work, not a measurement of FLOPs or electricity use.

### Finding 2: the FP32 headline needs its baseline attached

The matched-precision FP32 speedups were 7.71–18.37x across condition medians.
It would be easy to lead with that number and leave the reader with the wrong impression.

On the natural workload with 1,024 clusters, median target-crossing times were:

| Precision | Flash@25 | E-means to its paired target |
|---|---:|---:|
| FP16 | 167.3 ms | 44.4 ms |
| BF16 | 181.8 ms | 41.8 ms |
| IEEE FP32 | 982.4 ms | 60.9 ms |

FP32 made the Flash baseline much slower. FP32 e-means itself was slower than its
FP16/BF16 counterpart in this example. Across matched fixed budgets, mean clustering
loss differences between precisions stayed below 0.08%, without a consistent FP32 gain.

![V2 animation: precision changes the denominator of a speedup claim](../docs/assets/animations/v2/v2_02_precision.gif)

*Upload this GIF to Medium. All bars share the same absolute time scale. Large FP32
ratios compare against a slower FP32 baseline; they do not make FP32 the fastest setup.*

The FP32 control explicitly disabled PyTorch TF32 and set Triton's default FP32 dot
arithmetic to IEEE. Merely supplying FP32 tensors would not have established that
arithmetic setting for Flash's Triton kernels. Neither upstream algorithm was patched.

### Finding 3: Flash-KMeans won a real product-search comparison

The learned centroids became the coarse quantizer of a FAISS CPU IVF-Flat index. I
injected the centroids directly, without retraining them. All indexes stored and
searched the same FP32 gallery vectors using four CPU threads. The precision labels
describe centroid training, not a different search-vector precision.

An IVF index first chooses buckets, then searches the images inside them. Searching
fewer buckets is cheaper, but makes it easier to miss a useful image. I swept 1, 4,
16 and 64 buckets, also called `nprobe`.

Here is a concrete result from the natural workload, FP16 and 1,024 clusters:

| Buckets searched | Flash product recall@10 | E-means product recall@10 |
|---|---:|---:|
| 1 | **35.87%** | 34.81% |
| 16 | 60.73% | 60.92% |

Recall@10 means that a query's correct product appeared in the first ten results.
Flash won the one-bucket comparison in all five seeds. Its mean advantage was 1.06
percentage points; the pointwise seed-bootstrap interval for e-means minus Flash was
−1.50 to −0.53 points. On the long-tail FP16 workload with 1,024 clusters, Flash also
won all five seeds at one bucket and four buckets.

E-means had already met the clustering-loss target in those comparisons. The lower
average distance to a centroid did not ensure better matching-product recall under a
tight search budget.

![V2 animation: Flash wins some searches with few buckets; the gap narrows with more search](../docs/assets/animations/v2/v2_03_search_tradeoff.gif)

*Upload this GIF to Medium. Five-seed mean product recall on the same query/gallery
split. Equal bucket counts do not ensure equal numbers of candidate images or equal
search time.*

At 16 buckets, average e-means differences across all 12 conditions ranged from −0.15
to +0.31 percentage points. Eleven of twelve pointwise 95% seed-bootstrap intervals
included zero. The remaining small positive interval was not adjusted for the many
comparisons. I would not claim a general product-search quality advantage from this.

Query-time ratios stayed near parity. Including index population reduced FP16/BF16
fit-plus-build speedups to roughly 1.09–1.43x. The shared embedding extraction took
about ten minutes, while individual warm cluster fits took milliseconds. A training
speedup is not automatically an equally large end-to-end application speedup.

### Finding 4: the V1 rare-group failure did not recur here

V1's synthetic test showed a known failure mechanism: revival could overwrite a real,
isolated small cluster. Disabling revival preserved that group in that condition.

In V2, disabling revival made validation loss worse in all 20 matched BF16 five-epoch
ablation fits. For the long-tail workload at k=1,024, it increased overall loss by
2.50%, and increased the underrepresented category's loss on the original validation
distribution by 2.51%.

![V2 animation: revival has different outcomes in an isolated synthetic group and real product embeddings](../docs/assets/animations/v2/v2_04_revival.gif)

*Upload this GIF to Medium. The two panels use different datasets and metrics. They
show why a fix that helped one geometry should not be applied to every embedding set.*

This does not invalidate V1. An underrepresented semantic category is not necessarily
a separate isolated mode in feature space. The matched-budget clustering ablation is
valid; no-revival search indexes were evaluated at five epochs, whereas default search
indexes used their selected crossing budgets, so those search results cannot isolate
the causal effect of revival.

### What the extension says about the paper

The paper's BF16 e-means versus FP16 Flash pairing gave us 1.60–3.97x median
warm-fit speedups, with condition-median crossing budgets of 2.0–2.8 epochs. That
supports the fewer-pass training result on a new application. It does not reproduce
the paper's 10–45x headline factor in that precision pairing on this laptop.

The authors' [official reproduction setup](https://github.com/facebookresearch/faiss/tree/main/benchs/e_means)
uses much larger datasets on H100 hardware and CuTe kernels. V2 uses roughly 50,000
fitting images on an RTX 3060 with Triton. This is an application/hardware transfer
study, not a direct contradiction of their measured configurations. The FP32 control
should not be used to imply that their primary comparison was reproduced.

### The contribution I want the community to be able to reuse

The project now offers two complementary experiments: V1's broad benchmark and curation
study, plus V2's official accelerated baseline and product-search evaluation. The
contribution is the reproducible evidence, including negative results:

- A consumer-GPU FP16/BF16/IEEE-FP32 comparison with explicit arithmetic settings.
- Shared starts, held-out evaluation, locked uv environments and frozen source snapshots.
- Separate measurements of clustering loss, matching-product recall, rare-product recall
  and exact-neighbor recovery.
- Concrete Flash wins alongside e-means's training-efficiency wins.
- Eight reusable explanatory clips across V1 and V2, with GIFs, MP4s, static alternatives
  and captions.

This is a useful external benchmark contribution, not a new clustering algorithm, a
newly discovered revival mechanism, or a claim of upstream acceptance. The study is
limited to one image dataset, a fixed encoder, one laptop, two cluster counts and five
optimizer seeds. Intervals describe seed variation on that fixed setup; most search
comparisons are exploratory, and the 1,220 fits are not 1,220 independent datasets.

An independent audit verified all 1,220 saved centroid hashes, the frozen source,
feature/split identities and shared starts. A Windows progress-heartbeat file-lock
warning did not stop the controller: all fits and all 140 indexes completed. The
original V1 publication and evidence files are archived rather than replaced.

**Code and both experiment versions:** GITHUB_REPO_URL

**Full V2 analysis:** `experiments/v2_flash/analysis/REPORT.md` in the repository,
with paired CSVs, raw JSON, four scientific figures, the audit and source snapshot.
For a quick visual explanation, use the 56-second V2 video or the complete 108-second
V1 + V2 video supplied with the project.

*V2 completed-results addendum: 21 November 2026. All V1 findings above are retained.
No downstream search or speed benefit is claimed beyond the measured conditions.*
