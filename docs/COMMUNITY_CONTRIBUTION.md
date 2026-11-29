# Community contribution: what the two versions add

This is an independent benchmark and application study. It is useful to practitioners
who need to choose an optimizer, precision and search budget on consumer hardware.
It is not a new clustering algorithm or a claim that either library is universally better.

## Evidence another developer can reuse

- V1: geometry/size/initialization tests, a documented rare-mode stress case, CIFAR-10
  embeddings and representative-subset curation with random/full-data controls.
- V2: official Flash-KMeans versus e-means on product-image search, paired starts,
  five optimizer seeds, FP16/BF16/IEEE-FP32 controls and a fixed underrepresented category.
- Separate training-loss, training-runtime, exact-neighbor recovery and matching-product
  metrics, plus raw JSON, paired CSVs, source snapshots and uv lockfiles.
- Wins for both methods: e-means reached the loss target sooner; Flash completed equal
  low-precision passes faster and won several searches examining very few buckets.
- Eight captioned explanations and static scientific figures for teaching and review.

## What makes the scope defensible

The product-search counterexamples are independent measurements, not a newly discovered
theorem about the relation between clustering MSE and recall. The V1 rare-revival mechanism
was already reported in [FAISS #5907](https://github.com/facebookresearch/faiss/issues/5907).
The paper also discusses nearest-neighbor applications; this project adds a particular
product-identity workload and consumer-GPU/precision measurements rather than claiming
the first downstream retrieval evaluation.

There is one fixed image dataset, one frozen encoder and one laptop. Repeated seeds are
not independent datasets. Search intervals are exploratory and pointwise. Warm training
speedups exclude common embedding work, initialization, warmup and the budget sweep.
An underrepresented semantic category does not guarantee an isolated feature-space mode.

## A concrete way to contribute

Start with an external benchmark repository containing both versions and the measured
trade-offs. Others can add hardware, datasets or encoders through the same recorded
protocol, and compare results without changing the original evidence. Particularly
useful extensions are a metric-trained product encoder, more hardware, query-level
predictions for paired recall analysis, and equal-budget default/no-revival search.

If maintainers are interested, offer a small benchmark/example or documentation PR
with the reproduction command, package versions, arithmetic settings, shared-start
policy, data splits and raw measurements. A lower search recall in one configuration
is a benchmark observation, not automatically a library bug. Upstream acceptance is
not claimed. See the [FAISS contribution guidance](https://github.com/facebookresearch/faiss/blob/main/CONTRIBUTING.md)
and [Flash-KMeans](https://github.com/svg-project/flash-kmeans) before proposing changes.

[V1 report](../REPORT.md) · [V2 report](../experiments/v2_flash/analysis/REPORT.md)
· [V2 protocol](../experiments/v2_flash/PROTOCOL.md) · [Animations](ANIMATIONS.md)
