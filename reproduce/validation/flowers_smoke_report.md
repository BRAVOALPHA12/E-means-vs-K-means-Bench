# V2.1 results

These measurements extend V1 and V2. They do not replace earlier results.

GPU clustering timings exclude feature extraction, upload, scoring and CPU index construction. Each fit records those costs separately where measured. Search runs on CPU, using the same gallery for both algorithms.

| Dataset | Encoder | Precision | k | Target reached | Median target speedup | Test MSE E / Flash |
|---|---|---|---:|---:|---:|---:|
| flowers102 | resnet18 | bf16 | 32 | 1/1 | 1.334x | 0.98488 |

MSE ratios below one favor e-means; speedups above one favor e-means. Speedups summarize only crossed pairs; target failures remain in the counts. Five seeds measure initialization sensitivity on these datasets, not population-wide certainty.

## Matched search budgets

| Dataset / encoder / precision / k | Mode | Budget | Eligible pairs | Median R@10 difference (E − Flash), percentage points |
|---|---|---:|---:|---:|
| flowers102 / resnet18 / bf16 / 32 | candidate_budget | 0.005 | 1/1 | +0.980 |
| flowers102 / resnet18 / bf16 / 32 | candidate_budget | 0.01 | 1/1 | -0.980 |
| flowers102 / resnet18 / bf16 / 32 | candidate_budget | 0.02 | 1/1 | -1.373 |
| flowers102 / resnet18 / bf16 / 32 | candidate_budget | 0.05 | 1/1 | -0.588 |
| flowers102 / resnet18 / bf16 / 32 | candidate_budget | 0.1 | 1/1 | +0.392 |
| flowers102 / resnet18 / bf16 / 32 | latency_ceiling_ms | 0.1 | 0/1 | not feasible |
| flowers102 / resnet18 / bf16 / 32 | latency_ceiling_ms | 0.25 | 1/1 | -0.588 |
| flowers102 / resnet18 / bf16 / 32 | latency_ceiling_ms | 0.5 | 1/1 | -0.588 |

Candidate budgets count actual gallery distances and exclude coarse centroid comparisons; they are not equal wall-clock budgets. All index-build times, calibration profiles, selected nprobe, held-out p50/p95/p99, batch throughput and deadline failures remain in per-pair retrieval JSON and prediction NPZ files.

## Interpretation limits

SOP measures unseen product identities; Flowers102 measures known flower categories with different images. Flowers is smaller and uses different k, so this is a domain-and-scale extension. The encoder factor combines architecture, pretraining and official preprocessing. No audit of pretraining-image overlap was performed. Compare raw MSE only within each dataset/encoder space. No new long-tail intervention is included in this crossed extension.

V1, V2, the existing-index budget study and all publication drafts are preserved. See the local protocol for sources and split definitions.
