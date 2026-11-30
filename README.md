# e-means vs. k-means: from clustering to image search

Latest: [V2.1 findings](#version-21-addendum-another-encoder-another-visual-domain) · [Run each version independently](docs/REPRODUCING.md) · [All animations](docs/ANIMATIONS.md).

**Three completed experiment versions.** V1 covers general clustering and dataset curation; V2 adds official Flash-KMeans and product-image search; V2.1 adds crossed datasets/encoders and matched search budgets. Earlier findings and animations are retained below.

## Version 1: original benchmark and curation study


**An independent FAISS benchmark on a 6 GB laptop GPU, with rare-cluster stress tests and a real image-curation experiment.**

![Python](https://img.shields.io/badge/Python-3.10%E2%80%933.12-3776AB)
![Environment](https://img.shields.io/badge/environment-uv-6E56CF)
![FAISS](https://img.shields.io/badge/FAISS-1.16.0-009688)

![Two measured outcomes: a GPU scale advantage and an isolated rare-group failure](docs/assets/benchmark_overview.png)

[Short report](REPORT.md) · [Full results](results/INDEX.md) · [Protocol](docs/PROTOCOL.md) · [Run guide](docs/RUNNING.md)

## What this project found

**2,970 completed clustering fits · 62 downstream evaluations · 8 validation tests passed**

- In a separate **100,000-vector GPU scale extension**, five e-means epochs were **1.28x faster** than 25 Lloyd iterations, with **1.9% lower held-out MSE**. Five paired seeds; this is an exploratory condition.
- In a targeted **isolated rare-group CPU test**, default e-means had **81.2% higher held-out MSE** with k-means++ starts. Disabling revival preserved the rare group in that condition.
- Smaller workloads frequently favored Lloyd on runtime. Image-embedding and downstream curation results are included in the linked reports; they do not establish a universal e-means advantage.

At 25% retention on balanced training data, median test accuracy was 81.2% with e-means, 81.7% with Lloyd and 81.1% with random selection (84.5% using all available training data). This is a frozen-feature linear-probe result, not full image-model retraining.

These are local measurements, not a reproduction of the paper's GPU speedup claims. GPU Lloyd is a full-batch reference sharing the official assignment primitive, **not Flash-KMeans**. Intervals and complete wins/losses appear in [REPORT.md](REPORT.md).

<details>
<summary>Watch the measured trade-offs — 12-second animation</summary>

![Animated reveal of completed measurements: the exploratory larger GPU case favors e-means while the rare-group CPU case favors Lloyd](docs/assets/animations/04_measured_results.gif)

These bars reveal completed measurements from two different conditions. They are **not training curves**. The scale extension is exploratory; the intervals vary optimizer seeds on fixed data.

</details>

## Quick start

Tested on Windows with an NVIDIA RTX 3060 Laptop GPU, 6 GB VRAM, an 8-core/16-thread CPU and about 16 GB RAM. Requires an **existing Python 3.10–3.12** installation. No system CUDA toolkit is required for the tested wheel setup.

```powershell
# From the repository root. Use -Python <path> if needed.
.\scripts\bootstrap.ps1

# Validate the implementation and run a small integration study.
.\scripts\uv.ps1 run --frozen --extra vision --group dev pytest -q
.\scripts\uv.ps1 run --frozen --extra vision python -m emeans_bench run --suite smoke --seeds 2 --include-oracle --output results/my-smoke
```

For the verified Windows Triton GPU path:

```powershell
.\scripts\uv-gpu.ps1 sync --frozen --extra triton --python python
.\scripts\uv-gpu.ps1 run --frozen --extra triton python -m emeans_bench run --device cuda --gpu-backend triton --suite scale --seeds 5 --initializations random --output results/my-gpu-scale
```

All packages live in uv environments, `.venv` and `.venv-gpu`. uv, package caches, model weights and runtime caches remain inside the project. Existing Python and NVIDIA driver installations are reused; shell profiles and the system package environment are not modified. Keep `--extra triton` on GPU uv commands to retain that optional dependency.

## Download datasets

Run these commands from the repository root. Downloads, extracted images, embeddings and model weights stay inside the project and are ignored by Git. The download commands below prepare data without starting a clustering benchmark.

| Dataset | Used by | Approximate archive download |
|---|---|---:|
| [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) | V1 image embeddings and dataset curation | 170 MB |
| [Stanford Online Products](https://ftp.cs.stanford.edu/cs/cvgl/Stanford_Online_Products.zip) | V2, matched-budget comparison and V2.1 product retrieval | 3.08 GB |
| [Oxford Flowers102](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/) | V2.1 flower-category retrieval | 345 MB |

```powershell
# V1: download CIFAR-10 and ResNet-18 weights, then extract the V1 embeddings.
.\scripts\bootstrap.ps1
.\scripts\uv.ps1 run --frozen --extra vision python -m emeans_bench prepare-images

# V2 / budget comparison: download and verify SOP plus ResNet-18 weights.
# Uses an existing Python 3.10 interpreter; creates reproduce/.venv if needed.
.\scripts\reproduce.ps1 -Experiment v2 -Stage assets `
    -Dataset sop -Encoder resnet18 -Detached

# V2.1: download and verify Flowers102 plus the requested encoder's weights.
.\scripts\reproduce.ps1 -Experiment v2_1 -Stage assets `
    -Dataset flowers102 -Encoder resnet18 -Detached

# Optional: prepare the DINOv2 variant directly, without a previous experiment.
.\scripts\reproduce.ps1 -Experiment v2_1 -Stage assets `
    -Dataset sop -Encoder dinov2_s14 -Detached
```

Choose the command for the study you want; each works independently. For the newer experiments, `-Stage assets` downloads and verifies raw assets and prepares their image folders; `-Stage all` also creates splits, extracts features and runs the experiment. It automatically downloads any missing assets, so a separate download step is optional. Finish a download before starting a run that uses the same files. Repeating the same assets command reuses verified downloads and resumes partial transfers where supported.

SOP needs about **3.11 GB more for extracted images**; allow at least **8 GiB for raw preparation**, plus room for environments, features and new results. Weights are additional downloads. V2/V2.1 raw assets are cached in `data/reproduce/assets/`; V1 uses `data/raw/`. Model/runtime caches are in `.cache/`. The detached launcher prints its status-file path and keeps download logs beside it.

See [the independent reproduction guide](docs/REPRODUCING.md#download-datasets-without-running-the-benchmark) for preparation stages, exact cache locations and full-run commands. Dataset and model terms remain separate from the benchmark code license.

## Experiments

### Watch the update rules

![Actual FAISS centroid states: Lloyd updates after a full pass while e-means updates within mini-batches](docs/assets/animations/01_update_rules.gif)

This illustrative replay compares **rows read, not elapsed time**. The rare-group replay, real image-curation clip, measured-results reveal and static alternatives are in the [animation gallery](docs/ANIMATIONS.md).

[Watch or download the full 52-second explainer](publishing/media/study_explainer.mp4) · [Captions](publishing/media/study_explainer.srt)

| Track | Question |
|---|---|
| General benchmark | How do loss and runtime change with geometry, dimension, workload size and initialization? |
| Rare-group diagnostics | Does count-based revival remove a valid isolated small cluster? |
| Image embeddings | Do the findings hold on frozen ResNet-18 representations of CIFAR-10? |
| Image curation | What happens when a classifier uses a representative 10% or 25% subset? |

Fairness controls include identical initial centroids, fixed thread limits, all training rows, one restart, fresh final assignments, held-out evaluation, randomized fit order and paired bootstrap intervals. Compare both five passes each and five e-means epochs versus 25 Lloyd iterations. The validation-target grid is a separate estimate from independent fits, not a continuously monitored training trace.

### Watch the rare-cluster failure

![Actual 8D benchmark replay projected into 2D: default revival moves the rare-group centroid while disabling revival preserves it](docs/assets/animations/02_rare_revival.gif)

This replays seed 0 from the stored k-means++ starts. Pink points identify the real rare group: 0.6% of rows, below the nominal 1.25% revival share for k=8. The display is a 2D projection of the actual 8D run. Playback pauses around the first revival and **does not represent elapsed training time**.

### Watch image dataset curation

The curation study includes uniform-random and full-data controls, balanced and 100:1 long-tailed training, validation-selected logistic regression, and balanced test evaluation. It trains a frozen-feature linear probe, not a new image encoder.

![Actual selected CIFAR-10 source images, followed by the measured classifier accuracies for representative subsets, random subsets and full data](docs/assets/animations/03_image_curation.gif)

The highlighted 1,250 representatives and displayed thumbnails come from the saved e-means selection at 25% retention, seed 0. The accuracy bars show five-seed medians; the full-data reference is one classifier grid. The paired intervals do not establish an e-means accuracy advantage. Images: [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html).

## Repository map

```text
emeans_bench/        datasets, optimizers, metrics, reports and curation
scripts/            local uv wrappers, detached runner and publication builder
tests/              benchmark correctness and evaluation invariants
gpu/                CUDA dependency graph and lockfile
docs/               protocol, research notes, run guide and figures
results/            raw records, paired summaries, reports and source artifacts
publishing/media/   animation videos and captions used by the README/gallery
```

[Run all experiments](docs/RUNNING.md) · [Application opportunities](docs/USE_CASES.md) · [Research sources](docs/RESEARCH.md)

## Reuse and contribute

The label-free representative selector returns exact source indices and enforces a unique, exact-size subset. Reproduce a result, contribute a new workload, or test an application outcome such as search recall or labeling efficiency. The rare-group mechanism is already documented in [FAISS issue #5907](https://github.com/facebookresearch/faiss/issues/5907); this project provides independent measurements rather than claiming a new discovery.

The [original research](https://arxiv.org/abs/2611.09501) and [official FAISS implementation](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means) provide the algorithm. This repository provides the evaluation harness and application study.

*Results snapshot: 21 November 2026. All planned experiment phases completed. All tables use completed result files only. Repeated fits share fixed datasets; the fit count is not a count of independent datasets.*


## Version 2 addendum: official Flash-KMeans and product-image search

V2 extends the V1 results above. It compares **official Flash-KMeans 0.3.1** with
**official FAISS 1.16.0 e-means** on a new application: finding matching products in
Stanford Online Products. V1's GPU baseline was a local Lloyd reference, so the two
versions' speedup numbers describe different comparisons.

**1,220 fit configurations · 140 search indexes · 3 precisions · 5 paired seeds**

### What each method did better

| Question | What our measurements support |
|---|---|
| Who reached the Flash@25 validation-loss target sooner? | **E-means in all 60/60 paired cases.** Median warm-fit speedups: FP16 **1.58–4.08x**, BF16 **1.75–4.34x**, IEEE FP32 **7.71–18.37x** across the four workload/cluster settings. |
| Who completed equal numbers of low-precision passes sooner? | **Flash-KMeans in all 200/200 FP16/BF16 same-pass comparisons.** The solutions had different loss; equal passes are a different comparison from equal quality. |
| Who found more matching products when searching very few buckets? | **Flash in several conditions.** Natural workload, FP16, k=1,024, one bucket: **35.87% vs 34.81%** mean product recall@10; Flash won all five seeds. |
| Who had better product search overall? | **No clear general winner.** At 16 buckets, mean e-means recall differences ranged from −0.15 to +0.31 percentage points; 11/12 pointwise seed-bootstrap intervals included zero. |
| Did FP32 consistently improve loss? | **No.** Fixed-budget group-mean differences between precisions stayed below 0.08%; large FP32 speedup ratios used a slower FP32 baseline. |
| Did disabling revival help the V2 rare-category case? | **No.** It worsened loss in all 20 matched five-epoch BF16 ablations. V1's isolated synthetic failure remains a separate, valid finding. |

The measured contribution is a reproducible picture of **training efficiency versus
application quality**, including the settings where Flash wins. It is an external
benchmark on one dataset and laptop, rather than a new clustering algorithm or an
upstream-accepted contribution. See [community scope](docs/COMMUNITY_CONTRIBUTION.md).

### Watch V2: cheaper training to the same target

![Measured FP16 training comparison: e-means reaches the target with a median two epochs and a 3.74x paired warm-fit speedup](docs/assets/animations/v2/v2_01_training.gif)

Natural workload, k=1,024: median warm times **167.3 ms for Flash@25** and **44.4 ms
for e-means**. Speedup is the median of paired ratios, not the ratio of those medians.
Animation reveals completed measurements; playback is not training time. Uploads,
warmup, budget-search cost and scoring are excluded from the warm-fit speedup.

### Watch V2: a real Flash-KMeans search win

![Searching one bucket favors Flash product recall; searching more buckets narrows the difference](docs/assets/animations/v2/v2_03_search_tradeoff.gif)

Recall means that a correct product appears among the first ten results. Both indexes
use the same queries/gallery and FP32 vectors. Equal bucket counts can scan different
numbers of candidate images. Lower clustering MSE did not guarantee higher product recall.

| V2 experiment | Setup |
|---|---|
| Features | 120,053 images; frozen ImageNet ResNet-18; normalized 512D FP32 vectors |
| Natural clustering split | 53,597 fitting images; 5,954 validation images |
| Long-tail training | Retain 5% of one supercategory; keep the same test queries/gallery |
| Search | 3,000 queries; 57,502 gallery images; test product identities absent from training |
| Precision | FP16 → BF16 → IEEE FP32, with both algorithms in every phase; TF32 off |
| Initialization | Identical source rows for both methods, every precision and budget |
| Selection | First independently trained e-means budget meeting paired Flash@25 validation MSE |
| Downstream index | FAISS CPU IVF-Flat, supplied centroids, no retraining, four CPU threads |

At a fixed five-epoch budget, e-means had **0.20–0.79% lower validation MSE** than
Flash@25 across condition averages, with lower loss in all 60 matched cases. This
is a small quality gain alongside a larger reduction in training work. Including
index construction reduced FP16/BF16 fit-plus-build gains to roughly **1.09–1.43x**;
embedding extraction was shared preprocessing and took about ten minutes.

The paper-like **BF16 e-means vs FP16 Flash** comparison gave **1.60–3.97x**
median warm-fit speedups. Our laptop workload does not reproduce the paper's 10–45x
headline under its original conditions: we use smaller data and RTX 3060/Triton,
rather than H100/CuTe. The large FP32 control ratios should not be presented as that
reproduction.

[V2 full report and four scientific figures](experiments/v2_flash/analysis/REPORT.md)
· [Paired training results](experiments/v2_flash/analysis/paired_crossings.csv)
· [Paired search results](experiments/v2_flash/analysis/paired_search.csv)
· [Independent integrity audit](experiments/v2_flash/analysis/audit.json)
· [Frozen campaign source](experiments/v2_flash/results/comparison/source_snapshot.zip)
· [V2 protocol](experiments/v2_flash/PROTOCOL.md)

The [animation gallery](docs/ANIMATIONS.md#version-2-addendum) also includes precision
and revival explanations, static posters and captions. Attach the
[56-second V2 video](publishing/media/v2/v2_explainer.mp4), or the
[108-second V1 + V2 video](publishing/media/study_explainer_v1_v2.mp4), to a social post.

### Watch V2: precision and revival controls

![Measured precision controls: large IEEE FP32 ratios are distinct from the reduced-precision comparison](docs/assets/animations/v2/v2_02_precision.gif)

The precision control includes FP16, BF16 and IEEE FP32. The fastest reduced-precision comparison and the FP32 control answer different implementation questions.

![The V2 product-image revival ablation: disabling revival increased loss in all 20 paired controls](docs/assets/animations/v2/v2_04_revival.gif)

The V2 product-image ablation favored default revival in all 20 paired controls. V1's isolated rare-group failure remains separate evidence; neither result establishes a universal revival policy.

### Rebuild the addendum and media

All media dependencies are already locked in the project-local uv environment.

```powershell
.\scripts\uv.ps1 sync --frozen --extra vision --extra media --group dev --python python
.\scripts\uv.ps1 run --frozen --extra vision --extra media python scripts/build_animations_v2.py
.\scripts\uv.ps1 run --frozen --extra vision --extra media python scripts/build_release.py
```

No benchmark is rerun by these source-bundle commands. V1's research results remain
under `results/`; V2's measured source and raw results remain under
`experiments/v2_flash/results/comparison/`. Social drafts and publishing backups stay
local. Environments, caches, downloaded images and large fitted-centroid arrays are
excluded from the GitHub source bundle.

To reproduce the benchmark in a fresh output directory without changing the completed
campaign, follow [V2 setup](experiments/v2_flash/README.md), then run:

```powershell
.\experiments\v2_flash\start-comparison.ps1 -ResultsDirectory results\v2-reproduction
```

<!-- V2.1 RELEASE ADDENDUM -->

## Version 2.1 addendum: another encoder, another visual domain

**840 fresh fits · 120 paired comparisons · two datasets × two encoders · three precisions.** V2.1 extends the earlier studies above. It preserves their protocols, measurements and animations.

We asked whether the training advantage transfers to **DINOv2-S/14** and **Oxford Flowers102**, and whether search quality changes when actual gallery-distance budgets or calibrated response-time ceilings are matched. SOP measures matching product identities; Flowers measures matching flower categories.

| Question | Our measured finding |
|---|---|
| Who reached the Flash@25 validation-loss target? | E-means reached **114/120** targets and reached **101/120** sooner. SOP: **60/60 reached, 59/60 sooner**. Flowers: **54/60 reached, 42/60 sooner**. |
| How large was the SOP training advantage? | Condition-median warm-fit speedups: FP16 **1.41–3.90×**, BF16 **1.60–4.15×**, IEEE FP32 **7.06–17.01×**. The paper-like BF16 e-means / FP16 Flash comparison gave **1.59–4.12×**. |
| Where did Flash win on time? | Flowers / ResNet-18 / FP16 / k=32: **21.14 ms vs 23.28 ms**, Flash faster in all five seeds. At five passes each, Flash was faster in **80/80 FP16/BF16 pairs**, with different solution losses. |
| Where did e-means miss the quality target? | Six Flowers/DINOv2 cases, all seed 12 across two k and three precisions, still missed at ten epochs. They repeat two initializations across precision modes. |
| Who searched better at equal candidate budgets? | On SOP at 0.5% and 1% gallery budgets, Flash had higher median R@10 in **11/12 settings**. At 10%, settings split **6–6** and differences were small. Flowers had wins for both methods. |
| What changed with the encoder? | Exact R@10: SOP **64.57% → 68.27%**; Flowers **93.53% → 100.00%**, ResNet-18 → DINOv2. These are fixed-query hit rates, not classification accuracies. |

Warm-fit speedups exclude upload, warmup/compilation, feature extraction and index construction. Adding measured upload and CPU index construction reduced the SOP FP16/BF16 gains to about **1.03–1.32×**; build timing is indicative rather than a dedicated repeated benchmark. Target speedups exclude failed crossings, which remain in the counts. Independent test-loss differences are usually small; lower clustering loss does not guarantee higher retrieval recall.

### Watch V2.1: the training advantage and a Flash timing win

![Measured warm-fit comparison: e-means is faster on SOP, while Flash wins the small Flowers condition](docs/assets/animations/v2_1/v21_01_training_boundaries.gif)

SOP / ResNet-18 / FP16 / k=1,024: median warm times **170.47 ms vs 43.66 ms**, Flash vs selected e-means. Flowers / ResNet-18 / FP16 / k=32 reverses the timing outcome. Medians of paired speedup ratios need not equal ratios of median times.

### Watch V2.1: equal candidate budgets expose both winners

![At the same 28-vector gallery budget, Flash wins the DINOv2 example and e-means wins the ResNet example](docs/assets/animations/v2_1/v21_02_equal_candidates.gif)

The animation shows five-seed mean category R@10 at exactly 28 gallery distances per query. Centroid-routing costs are outside this count. It illustrates selected cases; all conditions remain in the report.

### Watch V2.1: the encoder changes retrieval quality

![Exact search compares ResNet-18 and DINOv2 on the same held-out images within each dataset](docs/assets/animations/v2_1/v21_03_encoders.gif)

Exact flat search removes clustering from this comparison. Flowers' 100% R@10 means one relevant category match among ten results for each of 510 queries. Architecture, pretraining and preprocessing change together; pretraining-image overlap has not been audited.

### Watch V2.1: a common latency ceiling can favor either index

![Two calibrated latency examples show an e-means recall win and a Flash recall win, with limitations](docs/assets/animations/v2_1/v21_04_latency_ceilings.gif)

Both methods met held-out p95 ceilings in **112/120 pairs at 0.10 ms**, **116/120 at 0.25 ms**, and **120/120 at 0.50 ms**. A common ceiling permits different observed latencies. The selected examples depend on the nprobe grid, calibration headroom and laptop timing variation; failed deadlines remain visible.

[Complete V2.1 findings and all technical details](experiments/v2_1/analysis/DETAILED_FINDINGS.md) · [All 24 training conditions and search tables](experiments/v2_1/results/REPORT.md) · [Protocol](experiments/v2_1/PROTOCOL.md) · [Current experiment instructions](experiments/v2_1/README.md)

### Run any version without completing another

Use an existing Python 3.10 installation. The standalone launcher creates its own project-local uv environment and downloads only requested assets. The supported GPU path is Windows + NVIDIA; no system Python packages or CUDA toolkit are installed.

```powershell
# Offline checks: no images, checkpoint or earlier experiment outputs needed.
.\scripts\reproduce.ps1 -Experiment v2_1 -Stage check

# Real Flowers/ResNet smoke: seven fresh fits and one retrieval pair, detached.
.\scripts\reproduce.ps1 -Experiment v2_1 -Stage all -Profile smoke `
    -Dataset flowers102 -Encoder resnet18 -Detached

# Full crossed V2.1 grid, detached. Run timed campaigns one at a time.
.\scripts\reproduce.ps1 -Experiment v2_1 -Stage all -Profile full -Detached
```

V1, V2 and the budget comparison have independent entry points through the same launcher. Each version and dataset/encoder cell prepares its own prerequisites. Fixed source-row protocols replace dependencies on earlier runs' output files; the budget reproduction fits its own centers at the published selected budgets. New outputs go to `results/reproductions/`, preserving published measurements.

[Fresh-checkout setup, independent commands and data sizes](docs/REPRODUCING.md) · [Clean-copy validation record](reproduce/validation/clean_checkout.json) · [Real-data smoke report](reproduce/validation/flowers_smoke_report.md)

### Media, release contents and limits

All **12 clips** remain available: four V1, four V2 and four V2.1. [The gallery](docs/ANIMATIONS.md) links GIFs, 1080-square H.264 MP4s, posters and SRT/VTT captions. [V2.1 video: 60 seconds](publishing/media/v2_1/study_explainer_v21.mp4) · [All three versions: 168 seconds](publishing/media/study_explainer_v1_v2_v21.mp4).

`dist/e-means-github.zip` contains the benchmark source, independent setup, protocols, all versions' reported findings and README animations. `dist/e-means-evidence.zip` holds the larger per-query prediction archives; attach it as an optional GitHub release asset. The source export is also available in `dist/platforms/github/` and `dist/platforms/github.zip`. Social post drafts, post templates, link settings and publishing backups stay local and are excluded from the repository and source ZIP. GIFs, posters and animation provenance remain in `docs/assets/animations/`; videos and captions remain in `publishing/media/`.

These results come from one RTX 3060 laptop setup and two fixed datasets. Five optimizer seeds quantify initialization sensitivity, not broad dataset/hardware replication. Flowers changes domain and scale together and is small enough for timing overhead to matter. V2.1 adds no new long-tail intervention; V1/V2 retain that evidence. The findings support faster convergence on SOP without reproducing a general 10–45× claim on these workloads.

**Licensing:** Original benchmark code is covered by [MIT](LICENSE). Upstream dependencies, preserved source snapshots, datasets and checkpoints retain their respective terms; see [third-party notices](THIRD_PARTY_NOTICES.md).
