# V2.1 protocol, fixed before timed fits

## Questions and scope

1. Does the difference in clustering time and independently tested loss persist in another feature space and visual domain?
2. Which index returns more relevant images at the same measured gallery-distance budget?
3. Which returns better recall under a calibrated single-query p95 response-time ceiling, and do those settings meet the ceiling on held-out queries?

This is a crossed extension of V2, using its official solvers and shared scoring functions. It is not a reproduction of every benchmark, hardware configuration or scale in the e-means paper. There is no new long-tail intervention here; V1/V2 retain those results. The previous budget study is also preserved separately.

## Dataset roles

All six image partitions are disjoint. Splits are fixed once per dataset and shared by encoders, precision modes, algorithms and seeds. Split generation uses the seed in `plan.json` and records source hashes.

**SOP:** retain the original 53,597 fitting images and 5,954 validation images. From official test products never used as queries in either V2 or the saved budget study, choose 500 product identities for an independent clustering-test set, 500 distinct identities for calibration queries and 3,000 further identities for evaluation queries. All images of the clustering-test identities are withheld from retrieval. Use one query per chosen retrieval identity; its remaining images stay in the gallery. The gallery contains all other official-test images, in one fixed shuffled order. Some images queried in previous studies may appear in this gallery. The new query/gallery split differs from V2; absolute recalls are not directly comparable across those studies.

**Flowers102:** official training images are fitting data (1,020). Split the official validation images into five per category for model selection (510) and five per category for independent clustering testing (510). From official test images choose one per category for search calibration (102), five per category for evaluation (510), and use the remaining 5,537 images as the gallery. Category overlap is intentional: this is category retrieval with disjoint images. It does not test generalization to unseen flower categories.

Ground truth is product identity for SOP and flower category for Flowers102. A query succeeds at R@10 if any of its ten returned images has the same target label; this is a hit rate, not the fraction of all relevant images retrieved. Also retain R@1, exact-neighbor ANN recall@10, category-macro R@10 and per-category values. Missing result slots cannot count as hits. SOP category summaries use its 12 supercategories; Flowers uses its 102 categories.

## Frozen features and asset provenance

ResNet-18 uses ImageNet1K V1, 256-pixel resize, bilinear interpolation and 224-pixel center crop. Existing SOP ResNet features are reused after SHA256 verification. DINOv2-S/14 uses official pretrained CLS features, bicubic resize to 256 and center crop to 224. Both use their official ImageNet normalization, FP32 inference without AMP or TF32, and L2-normalized outputs. The encoder factor includes architecture, pretraining and preprocessing. It is not an architecture-only intervention. No audit of pretraining-data overlap has been performed.

The DINOv2 source is pinned to `7764ea0f912e53c92e82eb78a2a1631e92725fc8`; source code and checkpoint are stored under `data/v2_1/`. xFormers is disabled, using PyTorch attention. Flowers assets use the published torchvision MD5 values; all downloaded files also receive SHA256 receipts. DINO source/checkpoint SHA256 values are recorded after the initial HTTPS download and checked on reuse; these are recorded hashes, not asserted author-published hashes. Imported DINO Python files are individually hashed.

Sources: [official SOP page](https://cvgl.stanford.edu/projects/lifted_struct/), [official Flowers102 page](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/), [Flowers loader and asset checksums](https://github.com/pytorch/vision/blob/v0.24.1/torchvision/datasets/flowers102.py), [pinned DINOv2 backbone](https://github.com/facebookresearch/dinov2/blob/7764ea0f912e53c92e82eb78a2a1631e92725fc8/dinov2/hub/backbones.py), [DINOv2 evaluation transforms](https://github.com/facebookresearch/dinov2/blob/7764ea0f912e53c92e82eb78a2a1631e92725fc8/dinov2/data/transforms.py).

## Clustering comparisons

Use paired seeds 10–14 and shared initial source rows within each dataset. k is 256/1,024 for SOP and 32/64 for Flowers. Flash fits run at 5 and 25 Lloyd iterations; e-means runs at 1, 2, 3, 5 and 10 epochs with the existing throughput batch law. This produces 840 fits. The 5-iteration control permits an additional fixed-pass comparison; it is not used to select the primary retrieval indexes.

Use official Flash-KMeans 0.3.1 and FAISS 1.16.0 QuantizedEmeans with Triton assignments. Flash keeps inputs/centers in the requested computation dtype; e-means keeps FP32 input/state and casts per batch for reduced-precision assignment. These implementation differences are recorded. All three modes are FP16, BF16 and IEEE FP32; TF32 is off, with `TRITON_F32_DEFAULT=ieee`. Frozen embedding precision remains FP32 in every mode. The Windows Triton distribution and all installed versions are captured in the manifest.

Each fit runs in a fresh subprocess. Reuse the existing V2 warmed timing procedure: up to three calls, one if the first takes at least two seconds; record each call and its median. Compilation/warmup, upload, common loss scoring and feature extraction are outside fit timing. Keep their available cost records separate. Initial centroids, algorithm-source digests, recipes, revivals, native output dtypes and peak GPU memory are recorded. Existing historical fit timings are never reused.

Within each paired cell, select the first **measured** e-means budget whose validation MSE meets Flash@25. This is a discrete budget crossing, not interpolated continuous time-to-target. If none crosses, retain the predeclared 10-epoch fallback and mark target attainment false; do not claim a time-to-target speedup. Persist all 120 selections before materializing clustering-test features for scoring. Score selected e-means and Flash@25 on that independent test set using the shared FP32 nearest-center/FP64 residual scorer. Report target attainment counts alongside conditional speedups. Compare raw MSE only within a dataset/encoder feature space.

Flowers uses only 1,020 fitting images and different k. Its timings can be dominated by launch overhead and need not show the large-scale benefit reported by the authors. The domain and scale change together; do not attribute a difference solely to visual domain.

## Retrieval comparisons

Build CPU FAISS IVFFlat indexes from saved centroids, without retraining. Retain index-add/build cost separately. Each algorithm uses the same gallery and insertion order. Obtain exact-neighbor ground truth from FP32 flat L2 search. GPU clustering speed and CPU search latency are different measurements.

**Candidate budgets:** 0.5%, 1%, 2%, 5% and 10% of the gallery, rounded up with a minimum of ten. Set nprobe=k and native `max_codes` to this budget. Verify actual measured gallery-distance counts equal query count × budget on every timed call. These counts exclude centroid comparisons and other work; matching them does not promise equal total computation or latency. Report batch throughput separately using four CPU threads, three repeats.

**Latency ceilings:** 0.1, 0.25 and 0.5 milliseconds per query at p95. On calibration queries only, scan the fixed nprobe grid (clamped to k), keeping settings whose calibration p95 is at most 90% of the ceiling. Choose highest calibration target R@10, breaking ties by lower p95 then lower nprobe. Freeze choices before evaluating final queries. If no setting is feasible, record that outcome. Report held-out p50/p95/p99 and whether the ceiling was met; compare quality under a ceiling only when both methods actually meet it on the test set. Preserve all failures rather than silently dropping them from counts.

Single-query timing uses one CPU thread, 20 warmup queries and three randomized passes over up to 200 calibration/512 evaluation queries. Flowers has only 102 calibration queries, so use all of them. Alternate method ordering across seeds/settings. This reduces systematic ordering effects but does not eliminate laptop thermal or background-load effects. Per-query predictions, source-row maps, exact-neighbor references and raw latency traces are saved. Five optimizer seeds show initialization sensitivity; they are not five independent dataset samples. Report within-condition medians and paired outcomes without treating all queries or fits as independent replications.

## Execution and preservation

Only workspace-local uv, environment, cache and data paths are used. No system packages are installed. The runner blocks heavy stages while the older budget study reports an active run. GPU preflight checks both encoders at planned extraction batch size, BF16 support and both clustering kernels at both feature dimensions/all precisions. Failed checks stop the pipeline with a saved error.

At timing start, freeze source, installed distributions and input hashes, and save a source ZIP. Resume only matching runs. A per-profile OS lock prevents simultaneous controllers. Results remain in this experiment's directory; smoke results are separate. Protected publication hashes are checked before and after execution. New posts, animations and README changes can be made later, once results are reviewed.
