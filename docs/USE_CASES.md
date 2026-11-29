# Application and open-source contribution opportunities

These are proposed experiments and possible contribution directions, not promises that
maintainers will accept an integration. Image dataset curation is the selected first case.

| Use case | Where clustering helps | Outcome to measure | Concrete open-source contribution |
|---|---|---|---|
| **Image dataset curation** | Pick representative images from cached embeddings | Accuracy versus retained images, tail recall, selection time | Reusable representative selector, paired benchmark and an example for a dataset tooling project |
| FAISS approximate-search index training | Learn the coarse partition used to route nearest-neighbor queries | Index-training time, Recall@10, query latency, tail-query recall at matched nprobe | A benchmark/example comparing centroid-training methods at fixed search quality |
| Human-labeling batch selection | Reduce redundant images in each batch sent for annotation | Accuracy gained per labeled image, class coverage and selection overhead | A pluggable cluster-based sampling strategy with an active-learning example |
| Near-duplicate candidate grouping | Restrict expensive pair comparisons to nearby groups | Duplicate precision/recall and candidate-generation time, including cross-cluster misses | A candidate-generation benchmark and regression cases; clustering alone does not prove duplicates |
| Image collection exploration | Organize large folders into visual groups and representatives | Semantic coherence, representative coverage and rare-category survival | An optional clustering adapter and example in an image dataset explorer |
| Text/document collection sampling | Select varied documents or examples from sentence embeddings | Topic coverage, rare-topic retention, downstream quality and runtime | A modality-independent sampling interface using a second real embedding dataset |

The chosen curation contribution is a small artifact that can stand on its own: a label-free
selector returning exact source indices, deterministic sampling and fill behavior, reusable
metrics, tests for unique/exact-budget selection, a documented CLI and raw experimental data.
Its value depends on downstream accuracy and rare-class retention, not merely lower inertia.

For an upstream FAISS contribution, first compare the isolated-rare-group diagnostics with
[existing issue #5907](https://github.com/facebookresearch/faiss/issues/5907) and proposals.
The rare-cluster problem is already discussed in research;
rediscovering it does not establish a novel bug. Useful new evidence could include consumer
GPU/Windows measurements, clear version-dependent defaults, or regression cases that isolate
a previously untested behavior. Draft any issue/PR only after the evidence and scope are clear.

FAISS already exposes clustering primitives for downstream indexing:
[official clustering/PCA/quantization documentation](https://github.com/facebookresearch/faiss/wiki/Faiss-building-blocks:-clustering,-PCA,-quantization).
