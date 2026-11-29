# V2.1 reviewed findings

Completed 29 November 2026, 19:55 IST. This report analyzes the completed run without changing its frozen protocol, raw results or publications.

## Plain-language findings

E-means usually builds a comparable clustering solution with fewer passes and less warmed GPU time on product embeddings. Flash often finds slightly more relevant images when the number of gallery distances is fixed. Encoder choice is a major driver of retrieval quality on these images. Small Flowers fits expose limits to a universal e-means speed or loss claim.

The audit verified all source/input/publication hashes, all 840 centroid hashes, all 120 selected pairs and all 120 prediction-archive hashes. It recomputed 3,443 prediction sets and 2,457 latency-summary checks, and checked 3,600 measured gallery-distance counters. No mismatches were found. These checks validate saved artifacts; they do not establish statistical significance or prove freedom from implementation defects.

## What ran

| Item | SOP | Flowers102 |
|---|---:|---:|
| Total images | 120,053 | 8,189 |
| Fit | 53,597 | 1,020 |
| Model-selection validation | 5,954 | 510 |
| Independent clustering test | 2,654 images / 500 identities | 510 images |
| Search calibration queries | 500 | 102 |
| Final retrieval queries | 3,000 | 510 |
| Gallery | 54,348 | 5,537 |
| k | 256, 1,024 | 32, 64 |
| Target label | Product identity | Flower category |

Both datasets used ResNet-18 (512 dimensions) and DINOv2-S/14 (384 dimensions), five shared initialization seeds, FP16/BF16/IEEE FP32, Flash budgets 5/25, and e-means budgets 1/2/3/5/10. Four feature spaces × two k × three precisions × five seeds × seven budgets = 840 configurations. Each selected cell compares Flash@25 with validation-selected e-means, making 120 pairs and 240 retrieval indexes.

The detached campaign took 94.6 minutes (18:20–19:55 IST), including downloads, checks, extraction, fresh worker startup and analysis. New feature preparation took 11.3 minutes; the 840-fit stage took 53.1 minutes; retrieval took 24.3 minutes. These campaign times include overhead excluded from the warmed per-fit numbers.

## Clustering: all 24 conditions

Speedup is the median of paired Flash-time/e-means-time ratios, conditional on reaching the validation target. Values above one favor e-means. Test loss is independently evaluated; negative percentage differences favor e-means. Target misses use a declared 10-epoch fallback for test/retrieval but never count as target speedup wins.

| Dataset / encoder / precision / k | Target reached | Reached and faster | Median target speedup | Median independent-test MSE change, E vs Flash |
|---|---:|---:|---:|---:|
| Flowers102 / DINOv2 / BF16 / k=32 | 4/5 | 4/5 | 1.212x | -0.586% |
| Flowers102 / DINOv2 / BF16 / k=64 | 4/5 | 2/5 | 1.085x | -0.229% |
| Flowers102 / DINOv2 / FP16 / k=32 | 4/5 | 4/5 | 1.302x | -0.471% |
| Flowers102 / DINOv2 / FP16 / k=64 | 4/5 | 3/5 | 1.045x | +0.124% |
| Flowers102 / DINOv2 / FP32 / k=32 | 4/5 | 4/5 | 1.222x | -0.278% |
| Flowers102 / DINOv2 / FP32 / k=64 | 4/5 | 4/5 | 2.264x | +0.560% |
| Flowers102 / ResNet-18 / BF16 / k=32 | 5/5 | 3/5 | 1.039x | -1.030% |
| Flowers102 / ResNet-18 / BF16 / k=64 | 5/5 | 5/5 | 1.467x | -0.755% |
| Flowers102 / ResNet-18 / FP16 / k=32 | 5/5 | 0/5 | 0.924x | -0.823% |
| Flowers102 / ResNet-18 / FP16 / k=64 | 5/5 | 4/5 | 1.319x | -1.185% |
| Flowers102 / ResNet-18 / FP32 / k=32 | 5/5 | 5/5 | 1.275x | -1.172% |
| Flowers102 / ResNet-18 / FP32 / k=64 | 5/5 | 4/5 | 1.907x | -0.847% |
| SOP / DINOv2 / BF16 / k=256 | 5/5 | 5/5 | 1.880x | -0.188% |
| SOP / DINOv2 / BF16 / k=1024 | 5/5 | 5/5 | 3.603x | -0.240% |
| SOP / DINOv2 / FP16 / k=256 | 5/5 | 5/5 | 1.413x | -0.160% |
| SOP / DINOv2 / FP16 / k=1024 | 5/5 | 5/5 | 3.561x | -0.366% |
| SOP / DINOv2 / FP32 / k=256 | 5/5 | 5/5 | 9.045x | +0.048% |
| SOP / DINOv2 / FP32 / k=1024 | 5/5 | 5/5 | 15.835x | -0.279% |
| SOP / ResNet-18 / BF16 / k=256 | 5/5 | 5/5 | 1.598x | +0.017% |
| SOP / ResNet-18 / BF16 / k=1024 | 5/5 | 5/5 | 4.148x | -0.134% |
| SOP / ResNet-18 / FP16 / k=256 | 5/5 | 4/5 | 1.429x | +0.061% |
| SOP / ResNet-18 / FP16 / k=1024 | 5/5 | 5/5 | 3.904x | -0.166% |
| SOP / ResNet-18 / FP32 / k=256 | 5/5 | 5/5 | 7.063x | +0.098% |
| SOP / ResNet-18 / FP32 / k=1024 | 5/5 | 5/5 | 17.013x | -0.161% |

SOP: 60/60 reached the target, 59/60 were faster; independent-test loss favored e-means in 41/60 pairs. Flowers: 54/60 reached, 42/60 reached sooner; independent-test loss favored e-means in 45/60 pairs. These are repeated conditions on fixed data, not independent population samples.

All six target misses are Flowers + DINOv2, seed 12, across two k and three precision modes. They represent two repeated initializations across precision modes. At the fixed 10-epoch fallback, their validation MSE is 0.82–1.30% above Flash@25 and test MSE is 0.70–1.53% above it. The remaining seeds do not establish guaranteed convergence by ten epochs.

A clear timing loss for e-means is Flowers / ResNet-18 / FP16 / k=32: Flash@25 has median warm time 21.14 ms versus 23.28 ms for selected e-means. Flash was faster in all five seeds, although e-means had lower independent test loss. A larger case is SOP / ResNet-18 / FP16 / k=1,024: 170.47 ms for Flash versus 43.66 ms for selected e-means, with a 3.904x median paired speedup.

### Equal-pass control

At five passes each, Flash was faster in 80/80 FP16/BF16 pairs. E-means had lower validation loss in 72/80 of those pairs. FP32 Flash was faster in 20/40 pairs. Equal passes and equal target quality answer different questions.

### Cost beyond the fit

Add GPU upload and CPU index construction to the selected-fit cost; keep feature extraction and search separate. This excludes warmup/compilation, feature extraction, application I/O and the cost of trying all budgets. Index-add costs are observational timings rather than a repeated dedicated build benchmark. Index construction inherits the current FAISS thread setting (both methods within a pair share it); this setting can change between pairs, unlike explicitly controlled search timings. Treat the combined cost figures as indicative.

| Feature space | FP16/BF16 fit + upload + build speedup range across condition medians |
|---|---:|
| sop / resnet18 | 1.032–1.318x |
| sop / dinov2_s14 | 1.068–1.278x |
| flowers102 / resnet18 | 0.937–1.235x |
| flowers102 / dinov2_s14 | 0.966–1.161x |

## Retrieval at the same candidate budget

Each search examines exactly B gallery vectors: SOP budgets 272/544/1,087/2,718/5,435; Flowers budgets 28/56/111/277/554. All centroids are routed with nprobe=k, and native max_codes caps are verified. Centroid comparisons and other costs are excluded from B, so this is equal gallery-distance work, not equal total time.

| Dataset | Gallery fraction | Conditions with E / Flash / tied median R@10 | Range of paired median differences, E − Flash (pp) |
|---|---:|---:|---:|
| sop | 0.5% | 1 / 11 / 0 | -0.767 to +0.033 |
| sop | 1% | 1 / 11 / 0 | -0.733 to +0.100 |
| sop | 2% | 3 / 9 / 0 | -0.467 to +0.067 |
| sop | 5% | 2 / 8 / 2 | -0.300 to +0.167 |
| sop | 10% | 6 / 6 / 0 | -0.100 to +0.133 |
| flowers102 | 0.5% | 4 / 5 / 3 | -2.157 to +2.941 |
| flowers102 | 1% | 4 / 7 / 1 | -1.765 to +0.784 |
| flowers102 | 2% | 3 / 5 / 4 | -0.588 to +1.373 |
| flowers102 | 5% | 4 / 3 / 5 | -0.784 to +0.980 |
| flowers102 | 10% | 3 / 5 / 4 | -0.588 to +0.980 |

These are descriptive medians over five optimizer seeds. They are not corrected hypothesis tests. Recall at large candidate budgets often converges; the small Flowers DINOv2 query set can approach a 100% category-hit ceiling.

## Concrete search examples

Recall columns below are means across eligible paired seeds. The difference column is the median of paired differences, so it need not equal the difference between the two means. Examples were selected after inspecting results and are illustrations, not a preregistered primary outcome.

| Condition | Budget | Flash mean R@10 | E mean R@10 | Paired median difference, pp | E / Flash seed wins |
|---|---|---:|---:|---:|---:|
| Flowers102 / DINOv2 / BF16 / k=32 | 0.5% gallery | 94.549% | 92.157% | -2.157 | 0 / 5 |
| Flowers102 / ResNet-18 / FP16 / k=32 | 0.5% gallery | 69.020% | 71.294% | +2.941 | 4 / 1 |
| SOP / DINOv2 / FP16 / k=1024 | 0.5% gallery | 60.240% | 59.573% | -0.767 | 1 / 4 |
| SOP / ResNet-18 / FP16 / k=256 | 0.1 ms p95 ceiling | 41.167% | 48.180% | +8.167 | 5 / 0 |
| SOP / DINOv2 / FP16 / k=1024 | 0.25 ms p95 ceiling | 65.953% | 64.907% | -2.233 | 1 / 4 |

## Shared latency ceilings

Choices use calibration queries only, a fixed nprobe grid and 90% p95 headroom. Both methods must meet the final held-out p95 ceiling to qualify for a quality comparison. This matches an allowance; it does not make their observed response times identical. At 0.1 / 0.25 / 0.5 ms, both methods met test deadlines in 112/120, 116/120 and 120/120 pairs respectively.

The +8.167 pp example uses SOP / ResNet-18 / FP16 / k=256 at a 0.1 ms ceiling. E-means used nprobe=2 in four seeds while Flash used nprobe=1 in all five. E-means test p95 was roughly 0.058–0.094 ms; Flash was roughly 0.055–0.065 ms. This is a feasible-setting/grid effect under the chosen ceiling, not evidence that e-means is always faster or wins at identical observed latency. Threshold crossings, headroom, laptop noise and the coarse nprobe grid affect these outcomes.

| Pair | Ceiling ms | Method | Calibration feasible | Held-out p95 ms |
|---|---:|---|---|---:|
| flowers102_resnet18_bf16_k64_s10 | 0.25 | emeans | True | 0.261130 |
| flowers102_resnet18_bf16_k64_s12 | 0.25 | emeans | True | 0.265100 |
| flowers102_resnet18_fp16_k32_s12 | 0.25 | flash | True | 0.252365 |
| flowers102_resnet18_fp16_k32_s13 | 0.25 | flash | True | 0.257165 |
| sop_resnet18_bf16_k1024_s10 | 0.1 | flash | True | 0.100725 |
| sop_resnet18_bf16_k1024_s13 | 0.1 | flash | False | not evaluated |
| sop_resnet18_bf16_k1024_s14 | 0.1 | emeans | True | 0.100700 |
| sop_resnet18_fp16_k1024_s10 | 0.1 | flash | True | 0.103325 |
| sop_resnet18_fp16_k1024_s10 | 0.1 | emeans | True | 0.100425 |
| sop_resnet18_fp16_k1024_s13 | 0.1 | flash | True | 0.103100 |
| sop_resnet18_fp16_k1024_s13 | 0.1 | emeans | False | not evaluated |
| sop_resnet18_fp32_k1024_s10 | 0.1 | flash | False | not evaluated |
| sop_resnet18_fp32_k1024_s10 | 0.1 | emeans | True | 0.103300 |
| sop_resnet18_fp32_k1024_s12 | 0.1 | flash | True | 0.100325 |
| sop_resnet18_fp32_k1024_s13 | 0.1 | emeans | True | 0.101100 |

## Encoder comparison using exact flat search

This comparison removes the clustering index entirely and uses the same evaluation queries/gallery within each dataset. It measures the representation's retrieval quality on these fixed images, without identifying whether architecture, pretraining data or preprocessing caused a change.

| Dataset | Encoder | Exact R@1 | Exact R@10 |
|---|---|---:|---:|
| sop | resnet18 | 48.833% | 64.567% |
| sop | dinov2_s14 | 52.267% | 68.267% |
| flowers102 | resnet18 | 78.039% | 93.529% |
| flowers102 | dinov2_s14 | 99.412% | 100.000% |

DINOv2 increases SOP exact R@10 by 3.70 pp and Flowers exact R@10 by 6.47 pp. Its Flowers R@1 rises by 21.37 pp. The 100% Flowers R@10 result is a category-hit result on 510 fixed queries, not perfect classification or universal flower recognition. Pretraining overlap has not been audited.

## Relationship to the paper

The [original paper](https://arxiv.org/abs/2611.09501) reports beating Lloyd@25 loss in 1.4–2.6 epochs, with 10–45x GPU speedups on its embedding workloads. Our paired target mechanism tests the same type of claim on different data, hardware and a discrete integer grid. The official FAISS implementation and Flash 0.3.1 are used; this is not an exact reproduction of all paper benchmarks.

| Dataset | Encoder | k | BF16 E vs FP16 Flash target reached | Median target speedup |
|---|---|---:|---:|---:|
| sop | resnet18 | 256 | 5/5 | 1.592x |
| sop | resnet18 | 1024 | 5/5 | 4.118x |
| sop | dinov2_s14 | 256 | 5/5 | 1.871x |
| sop | dinov2_s14 | 1024 | 5/5 | 3.585x |
| flowers102 | resnet18 | 32 | 5/5 | 1.098x |
| flowers102 | resnet18 | 64 | 5/5 | 1.171x |
| flowers102 | dinov2_s14 | 32 | 4/5 | 1.186x |
| flowers102 | dinov2_s14 | 64 | 4/5 | 1.071x |

The local results support an advantage in passes to comparable loss on SOP, with a paper-like mixed-precision speedup of 1.59–4.12x across condition medians. They do not reproduce a general 10–45x wall-clock gain. IEEE FP32 has larger 7.06–17.01x gains on SOP; those compare FP32 implementations rather than each method's fastest reduced-precision configuration. Flowers adds concrete failures and overhead-sensitive cases. These observations limit transfer of the headline rather than refute the paper's reported measurements on its own workloads.

## Technical details and limits

Hardware: NVIDIA RTX 3060 Laptop GPU, 6 GiB, Windows; PyTorch 2.9.1+cu128, CUDA 12.8, torchvision 0.24.1+cu128, FAISS CPU 1.16.0, Flash-KMeans 0.3.1, triton-windows 3.5.1.post24 and NumPy 2.2.6. Environment and caches remain project-local; no system installation is performed.

Embeddings are frozen FP32, without AMP/TF32, L2-normalized. ResNet uses ImageNet1K V1 and bilinear resize 256 / crop 224; DINOv2-S/14 uses bicubic resize 256 / crop 224 and CLS features, source revision 7764ea0f912e53c92e82eb78a2a1631e92725fc8, optional xFormers disabled. SOP ResNet embeddings alone are reused; all clustering timings are new.

Clustering: same initial source rows within paired cells; default revival policy; throughput batch law; no early exit in Flash. E-means retains FP32 input/state with reduced-precision assignment casts; Flash keeps requested input/centroid dtype. FP32 uses IEEE Triton operations and TF32 off. The scoring path ranks centers in FP32 and sums squared residuals in FP64. Loss is mean squared Euclidean vector distance, not classification accuracy or per-coordinate MSE. Raw losses are only comparable within a feature space.

Each fit has a fresh subprocess, warmup and up to three synchronized timing calls; one call is used if the first lasts at least two seconds. Median timing excludes warmup, upload, common scoring, feature extraction and index construction. Time-to-target is the first independently fitted grid budget meeting validation MSE, not a continuous convergence trace. Test loss is scored only after model selection is saved. No clustering-test or final query outcomes select the model.

Search: CPU IVFFlat indexes from saved centroids without retraining, FP32 L2. Target R@10 means at least one same-label image among ten returned results; exact-neighbor ANN recall@10 instead counts overlap with flat-search neighbors. Save R@1, target R@10, macro-category/per-category values and missing slots. Query timings use one CPU thread, 20 warmups and three randomized passes over up to 200 calibration/512 evaluation queries (102/510 for Flowers). Batch throughput uses four threads and three repeats. Query times exclude image encoding, network and service queuing.

SOP queries use identities absent from training and excluded from both previous studies' query identities. The independent clustering-test identities are excluded from retrieval. Flowers shares category labels across disjoint image splits by design. Domain and dataset scale change together, k differs, and encoder architecture/pretraining/preprocessing change together. This run does not add a new long-tail or rare-class retention intervention. V1/V2 retain their separate evidence on those topics.

Only one laptop GPU/CPU setup, two datasets and five optimizer seeds were evaluated. No independent external reproduction or multiple-testing correction is claimed. Avoid interpreting a seed-win count as population confidence, small MSE differences as necessarily significant, or the largest selected example as a universal advantage.

## Artifacts

- [Frozen protocol](../PROTOCOL.md), [plan](../plan.json), [run manifest](../results/run_manifest.json).
- [Audit](audit.json), [derived findings](findings.json), [compact overview](overview.json).
- [Original exhaustive results table](../results/REPORT.md), [raw training CSV](../results/training.csv), [raw retrieval CSV](../results/retrieval.csv).
- Figures are included below and exported individually as PNG and SVG.

![Clustering speed](training_speed.png)

![Candidate budget effects](candidate_budgets.png)

![Exact retrieval by encoder](encoder_quality.png)
