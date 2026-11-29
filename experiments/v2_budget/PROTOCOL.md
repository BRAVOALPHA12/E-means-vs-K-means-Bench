# V2.1: search at matched candidate budgets and latency ceilings

This is an addendum to the completed V2 campaign. It reads the saved ResNet-18
features, labels, shared-start fits and selected centroids. It does not download
anything, train clusters, change V1/V2 results, or regenerate any publication.

## Frozen comparison

Use all 60 matched pairs selected by the original V2 validation-loss rule: three
training precisions, two training distributions, two cluster counts, five seeds.
Flash uses 25 iterations; e-means uses its already-selected crossing budget. The
120 reconstructed indexes all store and search FP32 vectors. Neither index is
retrained. The main comparison concerns already-selected centroids, not equal
training budgets or selecting a new winning clustering configuration.

## New calibration and evaluation queries

Select 3,500 product identities that were never queries in V2. Draw one query image
per identity from the original gallery. Reserve 500 queries for calibration and
3,000 for final evaluation. Calibration and evaluation identities are disjoint and
all are absent from clustering training. Remove their query images from the old
57,502-image gallery, leaving 54,002 gallery images. Every query retains a matching
gallery image. Previous V2 query images remain excluded.

Persist every source row and shuffle gallery insertion order once with a shared
seed. This prevents original metadata/product ordering from systematically favoring
the prefixes visited by truncated-list searches. The original V2 query/gallery
split is not modified. Absolute recall values are not directly comparable to V2
because this addendum has fresh queries and a slightly smaller gallery.

## Candidate budgets: exact gallery-distance counts

For budgets 64,128,256,512,1024,2048,4096, use native FAISS 1.16.0 IVF-Flat
`SearchParametersIVF(nprobe=k, max_codes=budget)`. Ordering all coarse lists ensures
enough candidates are available. Verify native `indexIVF_stats.ndis` equals
queries × budget on every measured batch. Preflight additionally verifies the cap
per individual query, including partial-list scans and budgets below a list size.
If the installed implementation does not honor the cap exactly, stop rather than
publish an allegedly matched-budget comparison.

The budget counts gallery-vector distance evaluations. Coarse routing/ranking costs
are excluded from that count, equal in dimensionality/count within a paired k, and
included in measured end-to-end search time. Fully ranking all k lists is a deliberate
fixed-candidate experiment, not a claim that this is the fastest production routing
policy. All operations use native, unmodified FAISS search.

Warm each exact query batch, then take three paired, alternately ordered timed calls
using four FAISS CPU threads. Report batch throughput separately from query latency.

## Latency ceilings: calibrate, freeze, evaluate

Use native IVF searches at nprobe=1,2,4,8,16,32,64,128. Each method independently
selects its setting using calibration queries only: maximize calibration product
recall@10 subject to calibration single-query p95 <=90% of the shared ceiling.
The ceilings are 0.1,0.25,0.5 ms, fixed before measuring evaluation outcomes. Break
ties by lower p95, then lower nprobe. If no setting is feasible, record infeasibility.

Single-query calibration times use a fixed shared sample of 200 queries, one CPU
thread, three randomized passes and a warmed index. Final single-query times use
a disjoint fixed sample of 512 evaluation queries and the same three-pass procedure.
Timing covers the native Python FAISS search call, routing, scanning, allocation and
result return; it excludes metric computation and file writes. Save every measured
query duration and its ID. Report p50 and p95 over the recorded individual calls,
not batch time divided by query count. Batched search is measured separately.

Calibration does not guarantee a test-time deadline. Report achieved evaluation p95,
deadline violations and the number of pairs in which both methods meet the ceiling.
Do not describe a comparison with violations as successfully matched in latency.
These are warmed CPU measurements on this laptop, not network/service-level SLAs.

Retain nprobe=1,4,16,64 as controls on the new evaluation queries. The fixed-candidate
and latency-ceiling modes use different routing settings; compare algorithms within
each mode rather than conflating their timings.

## Outcomes, uncertainty and preservation

Primary quality is product-label recall@10; also report recall@1, exact-neighbor
recall@10, rare-product recall (<=3 matching gallery images), supercategory macro
recall and the underrepresented category. Save per-query top-ten IDs and hit flags.
Compute paired effects over five optimizer seeds, with pointwise seed-bootstrap
intervals; also expose paired query-bootstrap intervals conditional on these seeds.
These are exploratory comparisons on one fixed dataset, not independent datasets
or multiple-comparison-corrected discovery claims.

The original selected centroid and fit files, feature/split receipts, plan and
dependency lock are hashed. This folder's source and plan are snapshotted before
evaluation. Each pair checkpoints separately and can resume only with identical
source/input hashes. Record publication-file hashes before and after the run.
All dependencies are reused from the existing project-local uv environment; caches
and generated files remain within this project. A hidden detached controller writes
status, raw predictions, CSV/JSON summaries and a report under `results/` here.

Primary implementation reference:
[FAISS 1.16.0 IVF search](https://github.com/facebookresearch/faiss/blob/v1.16.0/faiss/IndexIVF.cpp).
