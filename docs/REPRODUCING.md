# Run each experiment independently

Use the standalone entry point below from a checkout or an extracted GitHub bundle. **You do not need to complete V1 before V2, V2 before the budget experiment, or either before V2.1.** Each command prepares its own inputs and saves new outputs. Dataset/encoder cells can also run separately.

The measured campaigns remain in `results/` and `experiments/*/results/`; their original source snapshots and measurements are retained. Current standalone code lives in `reproduce/`. Reusing functions or immutable row-index protocols does not require running an earlier experiment.

## Requirements and local setup

The supported GPU setup is Windows x64, an existing **Python 3.10** interpreter and an NVIDIA driver. The measured machine has an RTX 3060 Laptop GPU with 6 GiB VRAM. GPU execution is required for V2/V2.1/budget fits; V1's CPU smoke test and the offline protocol checks do not require a GPU. Linux GPU support has not been validated.

```powershell
# Optional explicit setup; reproduce.ps1 performs this if its environment is absent.
.\scripts\bootstrap-repro.ps1 -Python python
```

If `python` resolves to another version, pass the path to an existing Python 3.10 executable with `-Python`. Python downloads are disabled. uv is downloaded into `.tools/uv/` if absent; packages install into `reproduce/.venv/`, with caches, model weights, temporary files and datasets inside the checkout. V1 uses its separate root `.venv/`. No system packages, global Python environment or CUDA toolkit are installed.

## Download datasets without running the benchmark

The root [README download section](../README.md#download-datasets) lists all three datasets and their approximate sizes. The following downloads are optional: a complete `-Stage all` command fetches its own missing inputs.

```powershell
# SOP + ResNet-18, for V2. No training or feature extraction yet.
.\scripts\reproduce.ps1 -Experiment v2 -Stage assets `
    -Dataset sop -Encoder resnet18 -Detached

# Flowers102 + ResNet-18, for V2.1.
.\scripts\reproduce.ps1 -Experiment v2_1 -Stage assets `
    -Dataset flowers102 -Encoder resnet18 -Detached

# Both datasets and both encoders for the full crossed V2.1 study.
.\scripts\reproduce.ps1 -Experiment v2_1 -Stage assets -Profile full -Detached
```

Run these commands separately and let one finish before another uses the same raw cache. Assets are shared across configurations, so V2.1 and the budget experiment can reuse verified SOP downloads without consuming any earlier fitted model or result. Downloads and raw preparation do not use the GPU; environment setup still installs the experiment's locked dependencies locally.

The shared cache layout is:

```text
data/reproduce/assets/sop/                SOP ZIP, extracted images and readiness receipt
data/reproduce/assets/flowers102/         Flowers archive, labels, split metadata and jpg/
data/reproduce/assets/models/             DINOv2 checkpoint
data/reproduce/assets/vendor/             Pinned DINOv2 source
.cache/torch/hub/checkpoints/              ResNet-18 checkpoint
data/reproduce/<configuration>/           Asset receipts, partitions and extracted features
```

SOP is checked against the pinned archive size and SHA256; Flowers assets use the published MD5 values. ResNet-18 has a pinned SHA256. DINOv2 uses a pinned source revision and records the downloaded weights' SHA256 on first use; it does not assert an author-published checkpoint digest. Receipts record verified inputs. Repeat the same command to reuse cached inputs and resume partial transfers where the source supports it.

After the assets stage finishes, run `-Stage all` with your chosen dataset, encoder and profile to complete the experiment. That stage handles split construction and feature extraction as well. For V1, `python -m emeans_bench prepare-images` downloads CIFAR-10 and the checkpoint and also extracts features; see the README command, which uses the separate root uv environment.

## Independent commands

```powershell
# V1: unit checks, then a small CPU benchmark with generated data.
.\scripts\reproduce.ps1 -Experiment v1 -Stage check
.\scripts\reproduce.ps1 -Experiment v1 -Stage fixture

# Offline tests of all newer protocols; no images, models or completed fits needed.
.\scripts\reproduce.ps1 -Experiment v2_1 -Stage check

# Small synthetic GPU integration tests, each independent of the others.
.\scripts\reproduce.ps1 -Experiment v2 -Stage fixture -Detached
.\scripts\reproduce.ps1 -Experiment budget -Stage fixture -Detached
.\scripts\reproduce.ps1 -Experiment v2_1 -Stage fixture -Detached

# Real-world V2.1 smoke test from an empty data directory.
.\scripts\reproduce.ps1 -Experiment v2_1 -Stage all -Profile smoke `
    -Dataset flowers102 -Encoder resnet18 -Detached

# A different V2.1 cell can be run directly; it does not require the Flowers run.
.\scripts\reproduce.ps1 -Experiment v2_1 -Stage all -Profile smoke `
    -Dataset sop -Encoder dinov2_s14 -Precision fp16 -Detached

# Independently rebuild V2 or the matched-budget comparison.
.\scripts\reproduce.ps1 -Experiment v2 -Stage all -Profile smoke -Detached
.\scripts\reproduce.ps1 -Experiment budget -Stage all -Profile smoke -Detached

# Complete V2.1 grid: 840 fits, 120 pairs.
.\scripts\reproduce.ps1 -Experiment v2_1 -Stage all -Profile full -Detached
```

Run timed GPU experiments one at a time; independently runnable does not mean overlapping timings are comparable. The commands above are examples to run separately.

`fixture` uses generated vectors and the real solver/search paths. It checks integration and is not evidence about image retrieval. The V2.1 real-data Flowers/ResNet smoke command runs **seven fits and one selected pair**, using BF16, seed 10 and k=32. The full profile expands the fixed grid. Dataset/encoder/precision selectors limit the requested experiment and its downloads; another cell is never a prerequisite.

The V1 full CPU path additionally prepares CIFAR-10 embeddings, runs the general/image suite and curation. Its individual CPU/GPU suites remain available through `python -m emeans_bench`; see the root README for GPU commands. Different suite/seed selections are new reproductions, not a claim to recreate every historical campaign row.

## What is prepared automatically

| Experiment | Inputs prepared | Full fit configurations |
|---|---|---:|
| V1 | Generated data; CIFAR-10/features for the full CPU path | Depends on suite and seed count |
| V2 | SOP, ResNet-18 weights/features, natural and long-tail partitions | 1,220 |
| Budget comparison | SOP/features, its own newly fitted Flash/e-means centers, fixed new query roles | 120 |
| V2.1 | Requested SOP/Flowers assets and requested ResNet/DINOv2 features | 840 |

The budget reproduction rebuilds the **published validation-selected epoch specifications** from `reproduce/protocols/budget_selected.json`, checking current validation attainment again. It does not consume saved V2 centroids or fitting times, and it does not repeat the original epoch-selection sweep. This distinction is recorded in its report.

The bundled `*rows.npz` files contain source-row indices only: no images, embeddings, labels or earlier fit results. Labels and image paths come from downloaded official metadata. The V2.1 SOP file fixes the same query exclusions used in the measured study without requiring the budget run's output file. SHA256/MD5 receipts verify raw assets and input hashes.

Raw downloads can be cached across experiments in `data/reproduce/assets/`; reuse is optional, and the runner downloads missing assets. Features, split receipts and outputs are isolated by run configuration. The SOP archive is **3.08 GB**, with about **3.11 GB** of extracted images; allow at least 8 GiB for its raw preparation plus environments/features. Flowers is about **345 MB** compressed. Encoder weights and caches add space. Data and weights are not bundled for redistribution.

## Progress, outputs and resume

The launcher prints the exact status path. By default:

```text
results/reproductions/<experiment>-<profile>-<dataset>-<encoder>-<precision>/status.json
```

Fixture directories start with `fixture-`. Add `-ResultsDirectory results/my-run` for another isolated output. Completed measurements under `experiments/*/results/` are never overwritten by this interface.

`all` runs checks → requested assets → splits → GPU compatibility → embeddings → fresh fitting workers → validation selection → independent test scoring where defined → search → report. A stage can be invoked separately for debugging after its own prerequisites exist. Each complete experiment/cell can prepare those prerequisites without another experiment.

Rerunning the same configuration resumes verified fits and search pairs. Frozen source/input/configuration changes stop a resume; use another output directory rather than mixing protocols. Do not edit code while a timed run is active. Timing warmup/compilation and file/image preparation are excluded from reported fit times; full campaign duration includes them.

Each output includes its report, source/input/environment manifest, fit records, centers, predictions and raw timing traces. V2 preserves its original fixed-probe/no-revival design; V2.1 uses independent clustering-test images and calibrated search budgets. They are different protocols, not interchangeable result tables.

## Validation evidence

The release validation copies source and protocols into a new directory **without any `experiments/`, data, feature, result or environment directories**. It creates fresh CPU/GPU uv environments, runs V1 tests/smoke, the three newer synthetic integrations and a real Flowers/ResNet smoke test. Downloaded software-package caches and checksum-verified raw Flowers archives are reused to avoid a stalled official download. The raw images are extracted anew and the checkpoint is fetched into the clean checkout. No previous embeddings, fitted centers or experiment outputs are supplied. The validation record identifies cache reuse explicitly; it is not a test of fresh network delivery for every raw asset.

See [the validation record](../reproduce/validation/clean_checkout.json) and [the real-data smoke report](../reproduce/validation/flowers_smoke_report.md). Synthetic smoke outputs establish executable paths, not independent replication of the full scientific findings. Only the real Flowers/ResNet cell is tested end-to-end in this clean-copy release check, with the stated raw-archive cache reuse; the remaining large image/encoder cells retain their completed campaign evidence and shared-path tests.

Separate raw-metadata checks reconstructed all SOP partitions without loading earlier features or fits: [V2](../reproduce/validation/sop_v2.json), [budget comparison](../reproduce/validation/sop_budget.json), [V2.1](../reproduce/validation/sop_v2_1.json). Their counts and V2.1 identity-isolation checks match the published protocols. The clean-copy real-data test reuses verified raw archives as stated above; it does not benchmark download speed.

The freshly extracted Flowers/ResNet feature matrix matched the recorded campaign's SHA256 byte-for-byte on the tested machine. This is an extraction-equivalence check; smoke timing values remain new measurements and are not pooled into the original 840-fit campaign.
