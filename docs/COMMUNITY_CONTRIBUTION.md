# Community contribution: what the three versions add

This is an independent benchmark and application study. It is useful to practitioners
who need to choose an optimizer, precision and search budget on consumer hardware.
It is not a new clustering algorithm or a claim that either library is universally better.

## Evidence another developer can reuse

- V1: geometry/size/initialization tests, a documented rare-mode stress case, CIFAR-10
  embeddings and representative-subset curation with random/full-data controls.
- V2: official Flash-KMeans versus e-means on product-image search, paired starts,
  five optimizer seeds, FP16/BF16/IEEE-FP32 controls and a fixed underrepresented category.
- V2.1: SOP/Flowers102 crossed with ResNet-18/DINOv2, fresh paired fits, independent
  clustering-test images, exact gallery-distance caps and calibrated latency ceilings.
- A separate 60-pair budget follow-up reuses V2 centers on new queries; the fresh crossed
  study has 840 fit configurations, 120 paired selections and 240 retrieval indexes.
- Separate training-loss, training-runtime, exact-neighbor recovery and matching-product
  metrics, plus raw JSON, paired CSVs, source snapshots and uv lockfiles.
- Wins for both methods: e-means reached the loss target sooner; Flash completed equal
  low-precision passes faster and won several searches examining very few buckets.
- Twelve captioned explanations and static scientific figures for teaching and review.
- Independent experiment entry points, bundled row-index protocols and per-query
  predictions in an optional release sidecar, with a documented artifact-integrity audit.

## What makes the scope defensible

The product-search counterexamples are independent measurements, not a newly discovered
theorem about the relation between clustering MSE and recall. The V1 rare-revival mechanism
was already reported in [FAISS #5907](https://github.com/facebookresearch/faiss/issues/5907).
The paper also discusses nearest-neighbor applications; this project adds a particular
product-identity workload and consumer-GPU/precision measurements rather than claiming
the first downstream retrieval evaluation.

V2.1 adds a second retrieval dataset and encoder, while V1 retains its separate CIFAR-10
curation study. There is still one hardware setup and five optimizer seeds on each fixed
retrieval cell. Repeated seeds are not independent datasets. Search comparisons are
descriptive or exploratory and pointwise, without multiple-testing correction. Warm
training speedups exclude common embedding work, initialization, warmup and the budget
sweep. An underrepresented semantic category does not guarantee an isolated feature-space mode.

Flowers changes domain and scale together. Encoder architecture, pretraining and
preprocessing change together, and pretraining overlap has not been audited. Equal
candidate counts exclude centroid routing; a common latency ceiling allows different
observed response times. V2.1 adds no new long-tail intervention. The six target misses
and concrete Flash wins remain in the published tables.

## A concrete way to contribute

Start with an external benchmark repository containing all three versions and the measured
trade-offs. Others can add hardware, datasets or encoders through the same recorded
protocol, and compare results without changing the original evidence. Particularly
useful extensions are a metric-trained product encoder, more hardware, independent
external replication and equal-budget default/no-revival search. Every version can run
without another version's output files; see the [independent reproduction guide](REPRODUCING.md).

A clean source-only checkout passed the real Flowers/ResNet smoke path with freshly
extracted features, reusing verified raw Flowers archives and package caches. It does
not demonstrate an independent external rerun of the entire scientific grid. The saved
prediction and timing audit checks artifact consistency, rather than proving significance.

If maintainers are interested, offer a small benchmark/example or documentation PR
with the reproduction command, package versions, arithmetic settings, shared-start
policy, data splits and raw measurements. A lower search recall in one configuration
is a benchmark observation, not automatically a library bug. Upstream acceptance is
not claimed. See the [FAISS contribution guidance](https://github.com/facebookresearch/faiss/blob/main/CONTRIBUTING.md)
and [Flash-KMeans](https://github.com/svg-project/flash-kmeans) before proposing changes.

[V1 report](../REPORT.md) · [V2 report](../experiments/v2_flash/analysis/REPORT.md)
· [V2.1 findings](../experiments/v2_1/analysis/DETAILED_FINDINGS.md)
· [V2.1 protocol](../experiments/v2_1/PROTOCOL.md) · [Animations](ANIMATIONS.md)
