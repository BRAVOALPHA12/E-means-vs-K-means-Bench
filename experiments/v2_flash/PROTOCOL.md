# Version 2 experiment protocol

This is a product-image search application study on an RTX 3060 Laptop GPU (6 GB).
Version 1 remains preserved. The immutable run plan is `comparison_plan.json`.

## Data and separation

Stanford Online Products contains 120,053 images and disjoint official training/test
product identities. A seeded supercategory-stratified 10% holdout of training images
is used for clustering validation. Clustering never uses official test images.
Three thousand test products each supply one query; all other test images form the
57,502-image gallery. Every query has a matching product in the gallery.

Frozen ImageNet ResNet-18 produces L2-normalized 512-dimensional FP32 features, using
the cached official weights and their transforms, without augmentation or fine-tuning.
This model is not trained specifically for product retrieval. Extraction time is
recorded separately and is shared preprocessing, excluded from clustering speedups.

The natural workload uses 53,597 fitting images and 5,954 validation images. A
prespecified category-long-tail workload retains 5% of supercategory 1 in both splits,
giving 50,034 fitting and 5,558 validation images. The original validation distribution
is also scored per category. This is a controlled distribution shift, not a claim
that the original data has an extreme long tail.

## Algorithms, precision and computation

Use released, unmodified Flash-KMeans 0.3.1 and FAISS 1.16.0 e-means. Windows uses
triton-windows instead of the generic Triton distribution. GPU execution is sequential:
FP16, then BF16, then FP32, with both algorithms in every precision. Flash's input and
centroids use the requested dtype; e-means keeps FP32 state and casts assignments per
batch through the official CastQuantizer for FP16/BF16. FP32 e-means uses no quantizer.
These upstream differences in accumulation and centroid storage remain and are recorded.

FP32 matmul uses IEEE arithmetic: PyTorch TF32 is disabled and the documented Triton
`TRITON_F32_DEFAULT=ieee` setting overrides Flash's otherwise implicit TF32 dot default.
This environment setting does not change upstream source. The paper's BF16 e-means
against FP16 Flash pairing is summarized separately from the matched precision results.

Use k=256 and 1024, seeds 10–14, and shared starting rows from seeded CUDA permutations.
Save the initial row positions and FP32 centroid hashes to verify identical starts.
Flash budgets are 1, 2, 3, 5, 10, 25 full Lloyd iterations, with early stopping disabled.
E-means budgets are 1.0–3.0 in 0.2 increments, then 4, 5 and 10 epochs, each a fresh fit
with its own complete annealing schedule. The throughput batch law follows the authors'
small-scale timing recipe. A BF16 e-means run at five epochs with revival disabled is
an explicitly labeled diagnostic, not a replacement for the default algorithm.

Each configuration runs in a fresh process. Warm up the exact shape, then measure
CUDA-synchronized wall time, excluding uploads and scoring. E-means warms the identical
budget; Flash warms two iterations. Use three timed calls if the first is under two
seconds, otherwise one, as in the official reproduction protocol. Save every call's
time, upload time, GPU peak allocated memory, recipes and training row visits. Alternate
algorithm order by seed. Extraction and index build costs are recorded separately.

## Quality, search and fair outcomes

The shared scorer ranks nearest centroids in FP32 with TF32 off and recomputes residual
distances directly in FP64. Report final nearest-centroid MSE, not last-batch objectives.
For each seed, find the first measured e-means budget meeting paired Flash@25 validation
MSE. If none crosses, report that failure and evaluate the fixed maximum ten-epoch
budget; do not assign it a speedup. Conditional speedup medians show their crossed-seed
denominators. Raw fit results include every seed, including losses and slower runs.

Select downstream centroids before observing test-query results. Inject them into
FAISS CPU IVF-Flat without retraining the quantizer. Compare identical queries and
galleries at nprobe=1,4,16,64 with four CPU threads. Report exact-neighbor recall@10
separately from product-label recall@1/@10, category macro recall, rare-product recall
(at most three matching gallery images), and underrepresented-category recall. Record
list imbalance, gallery candidates scanned, index build time and median batch query
throughput. Amortized batch time per query is not single-query tail latency.

Sanity checks verify all-list IVF agrees with exact search, missing IDs cannot count
as hits, fractional epochs are honored, FP32 Flash matches an independent Lloyd
reference, all three precisions run at production dimensions, and real images embed.

The study uses roughly 50,000 fitting images and Triton on a laptop, whereas the
authors' primary timings use much larger workloads and H100/CuTe. It tests transfer
to this application and hardware; it cannot directly confirm or contradict their
reported hardware-specific speedup factors. Report failure to meet a target, slower
time at matched quality, and lower search recall explicitly when they occur.

Primary methodological references:

- [e-means paper](https://arxiv.org/abs/2611.09501)
- [Official timing and scoring implementation](https://github.com/facebookresearch/faiss/blob/main/benchs/e_means/paper_xb.py)
- [Official Flash-KMeans](https://github.com/svg-project/flash-kmeans)
- [Stanford Online Products](https://cvgl.stanford.edu/projects/lifted_struct/)

The controller snapshots this source and protocol, locks dependencies, records dataset
and feature hashes, checkpoints every fit, and writes final CSV/JSON summaries.
