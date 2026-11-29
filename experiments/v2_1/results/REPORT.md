# V2.1 results

These measurements extend V1 and V2. They do not replace earlier results.

GPU clustering timings exclude feature extraction, upload, scoring and CPU index construction. Each fit records those costs separately where measured. Search runs on CPU, using the same gallery for both algorithms.

| Dataset | Encoder | Precision | k | Target reached | Median target speedup | Test MSE E / Flash |
|---|---|---|---:|---:|---:|---:|
| flowers102 | dinov2_s14 | bf16 | 32 | 4/5 | 1.212x | 0.99414 |
| flowers102 | dinov2_s14 | bf16 | 64 | 4/5 | 1.085x | 0.99771 |
| flowers102 | dinov2_s14 | fp16 | 32 | 4/5 | 1.302x | 0.99529 |
| flowers102 | dinov2_s14 | fp16 | 64 | 4/5 | 1.045x | 1.00124 |
| flowers102 | dinov2_s14 | fp32 | 32 | 4/5 | 1.222x | 0.99722 |
| flowers102 | dinov2_s14 | fp32 | 64 | 4/5 | 2.264x | 1.00560 |
| flowers102 | resnet18 | bf16 | 32 | 5/5 | 1.039x | 0.98970 |
| flowers102 | resnet18 | bf16 | 64 | 5/5 | 1.467x | 0.99245 |
| flowers102 | resnet18 | fp16 | 32 | 5/5 | 0.924x | 0.99177 |
| flowers102 | resnet18 | fp16 | 64 | 5/5 | 1.319x | 0.98815 |
| flowers102 | resnet18 | fp32 | 32 | 5/5 | 1.275x | 0.98828 |
| flowers102 | resnet18 | fp32 | 64 | 5/5 | 1.907x | 0.99153 |
| sop | dinov2_s14 | bf16 | 256 | 5/5 | 1.880x | 0.99812 |
| sop | dinov2_s14 | bf16 | 1024 | 5/5 | 3.603x | 0.99760 |
| sop | dinov2_s14 | fp16 | 256 | 5/5 | 1.413x | 0.99840 |
| sop | dinov2_s14 | fp16 | 1024 | 5/5 | 3.561x | 0.99634 |
| sop | dinov2_s14 | fp32 | 256 | 5/5 | 9.045x | 1.00048 |
| sop | dinov2_s14 | fp32 | 1024 | 5/5 | 15.835x | 0.99721 |
| sop | resnet18 | bf16 | 256 | 5/5 | 1.598x | 1.00017 |
| sop | resnet18 | bf16 | 1024 | 5/5 | 4.148x | 0.99866 |
| sop | resnet18 | fp16 | 256 | 5/5 | 1.429x | 1.00061 |
| sop | resnet18 | fp16 | 1024 | 5/5 | 3.904x | 0.99834 |
| sop | resnet18 | fp32 | 256 | 5/5 | 7.063x | 1.00098 |
| sop | resnet18 | fp32 | 1024 | 5/5 | 17.013x | 0.99839 |

MSE ratios below one favor e-means; speedups above one favor e-means. Speedups summarize only crossed pairs; target failures remain in the counts. Five seeds measure initialization sensitivity on these datasets, not population-wide certainty.

## Matched search budgets

| Dataset / encoder / precision / k | Mode | Budget | Eligible pairs | Median R@10 difference (E − Flash), percentage points |
|---|---|---:|---:|---:|
| flowers102 / dinov2_s14 / bf16 / 32 | candidate_budget | 0.005 | 5/5 | -2.157 |
| flowers102 / dinov2_s14 / bf16 / 32 | candidate_budget | 0.01 | 5/5 | -0.784 |
| flowers102 / dinov2_s14 / bf16 / 32 | candidate_budget | 0.02 | 5/5 | -0.392 |
| flowers102 / dinov2_s14 / bf16 / 32 | candidate_budget | 0.05 | 5/5 | +0.000 |
| flowers102 / dinov2_s14 / bf16 / 32 | candidate_budget | 0.1 | 5/5 | -0.196 |
| flowers102 / dinov2_s14 / bf16 / 32 | latency_ceiling_ms | 0.1 | 5/5 | -0.196 |
| flowers102 / dinov2_s14 / bf16 / 32 | latency_ceiling_ms | 0.25 | 5/5 | -0.196 |
| flowers102 / dinov2_s14 / bf16 / 32 | latency_ceiling_ms | 0.5 | 5/5 | -0.196 |
| flowers102 / dinov2_s14 / bf16 / 64 | candidate_budget | 0.005 | 5/5 | +0.000 |
| flowers102 / dinov2_s14 / bf16 / 64 | candidate_budget | 0.01 | 5/5 | +0.196 |
| flowers102 / dinov2_s14 / bf16 / 64 | candidate_budget | 0.02 | 5/5 | +0.000 |
| flowers102 / dinov2_s14 / bf16 / 64 | candidate_budget | 0.05 | 5/5 | +0.000 |
| flowers102 / dinov2_s14 / bf16 / 64 | candidate_budget | 0.1 | 5/5 | +0.000 |
| flowers102 / dinov2_s14 / bf16 / 64 | latency_ceiling_ms | 0.1 | 5/5 | +0.000 |
| flowers102 / dinov2_s14 / bf16 / 64 | latency_ceiling_ms | 0.25 | 5/5 | +0.000 |
| flowers102 / dinov2_s14 / bf16 / 64 | latency_ceiling_ms | 0.5 | 5/5 | +0.000 |
| flowers102 / dinov2_s14 / fp16 / 32 | candidate_budget | 0.005 | 5/5 | -1.373 |
| flowers102 / dinov2_s14 / fp16 / 32 | candidate_budget | 0.01 | 5/5 | -0.392 |
| flowers102 / dinov2_s14 / fp16 / 32 | candidate_budget | 0.02 | 5/5 | -0.588 |
| flowers102 / dinov2_s14 / fp16 / 32 | candidate_budget | 0.05 | 5/5 | -0.392 |
| flowers102 / dinov2_s14 / fp16 / 32 | candidate_budget | 0.1 | 5/5 | -0.196 |
| flowers102 / dinov2_s14 / fp16 / 32 | latency_ceiling_ms | 0.1 | 5/5 | -0.392 |
| flowers102 / dinov2_s14 / fp16 / 32 | latency_ceiling_ms | 0.25 | 5/5 | +0.000 |
| flowers102 / dinov2_s14 / fp16 / 32 | latency_ceiling_ms | 0.5 | 5/5 | +0.000 |
| flowers102 / dinov2_s14 / fp16 / 64 | candidate_budget | 0.005 | 5/5 | -0.392 |
| flowers102 / dinov2_s14 / fp16 / 64 | candidate_budget | 0.01 | 5/5 | +0.000 |
| flowers102 / dinov2_s14 / fp16 / 64 | candidate_budget | 0.02 | 5/5 | +0.000 |
| flowers102 / dinov2_s14 / fp16 / 64 | candidate_budget | 0.05 | 5/5 | +0.000 |
| flowers102 / dinov2_s14 / fp16 / 64 | candidate_budget | 0.1 | 5/5 | +0.000 |
| flowers102 / dinov2_s14 / fp16 / 64 | latency_ceiling_ms | 0.1 | 5/5 | +0.000 |
| flowers102 / dinov2_s14 / fp16 / 64 | latency_ceiling_ms | 0.25 | 5/5 | +0.000 |
| flowers102 / dinov2_s14 / fp16 / 64 | latency_ceiling_ms | 0.5 | 5/5 | +0.000 |
| flowers102 / dinov2_s14 / fp32 / 32 | candidate_budget | 0.005 | 5/5 | -1.569 |
| flowers102 / dinov2_s14 / fp32 / 32 | candidate_budget | 0.01 | 5/5 | -0.784 |
| flowers102 / dinov2_s14 / fp32 / 32 | candidate_budget | 0.02 | 5/5 | -0.588 |
| flowers102 / dinov2_s14 / fp32 / 32 | candidate_budget | 0.05 | 5/5 | +0.000 |
| flowers102 / dinov2_s14 / fp32 / 32 | candidate_budget | 0.1 | 5/5 | +0.000 |
| flowers102 / dinov2_s14 / fp32 / 32 | latency_ceiling_ms | 0.1 | 5/5 | -0.196 |
| flowers102 / dinov2_s14 / fp32 / 32 | latency_ceiling_ms | 0.25 | 5/5 | -0.196 |
| flowers102 / dinov2_s14 / fp32 / 32 | latency_ceiling_ms | 0.5 | 5/5 | -0.196 |
| flowers102 / dinov2_s14 / fp32 / 64 | candidate_budget | 0.005 | 5/5 | +0.000 |
| flowers102 / dinov2_s14 / fp32 / 64 | candidate_budget | 0.01 | 5/5 | +0.196 |
| flowers102 / dinov2_s14 / fp32 / 64 | candidate_budget | 0.02 | 5/5 | +0.000 |
| flowers102 / dinov2_s14 / fp32 / 64 | candidate_budget | 0.05 | 5/5 | +0.000 |
| flowers102 / dinov2_s14 / fp32 / 64 | candidate_budget | 0.1 | 5/5 | +0.000 |
| flowers102 / dinov2_s14 / fp32 / 64 | latency_ceiling_ms | 0.1 | 5/5 | +0.000 |
| flowers102 / dinov2_s14 / fp32 / 64 | latency_ceiling_ms | 0.25 | 5/5 | +0.000 |
| flowers102 / dinov2_s14 / fp32 / 64 | latency_ceiling_ms | 0.5 | 5/5 | +0.000 |
| flowers102 / resnet18 / bf16 / 32 | candidate_budget | 0.005 | 5/5 | +0.980 |
| flowers102 / resnet18 / bf16 / 32 | candidate_budget | 0.01 | 5/5 | +0.588 |
| flowers102 / resnet18 / bf16 / 32 | candidate_budget | 0.02 | 5/5 | -0.392 |
| flowers102 / resnet18 / bf16 / 32 | candidate_budget | 0.05 | 5/5 | -0.588 |
| flowers102 / resnet18 / bf16 / 32 | candidate_budget | 0.1 | 5/5 | +0.392 |
| flowers102 / resnet18 / bf16 / 32 | latency_ceiling_ms | 0.1 | 5/5 | -0.588 |
| flowers102 / resnet18 / bf16 / 32 | latency_ceiling_ms | 0.25 | 5/5 | +0.784 |
| flowers102 / resnet18 / bf16 / 32 | latency_ceiling_ms | 0.5 | 5/5 | +0.784 |
| flowers102 / resnet18 / bf16 / 64 | candidate_budget | 0.005 | 5/5 | +0.000 |
| flowers102 / resnet18 / bf16 / 64 | candidate_budget | 0.01 | 5/5 | -1.765 |
| flowers102 / resnet18 / bf16 / 64 | candidate_budget | 0.02 | 5/5 | +0.000 |
| flowers102 / resnet18 / bf16 / 64 | candidate_budget | 0.05 | 5/5 | -0.784 |
| flowers102 / resnet18 / bf16 / 64 | candidate_budget | 0.1 | 5/5 | -0.588 |
| flowers102 / resnet18 / bf16 / 64 | latency_ceiling_ms | 0.1 | 5/5 | -0.196 |
| flowers102 / resnet18 / bf16 / 64 | latency_ceiling_ms | 0.25 | 3/5 | -0.392 |
| flowers102 / resnet18 / bf16 / 64 | latency_ceiling_ms | 0.5 | 5/5 | +0.000 |
| flowers102 / resnet18 / fp16 / 32 | candidate_budget | 0.005 | 5/5 | +2.941 |
| flowers102 / resnet18 / fp16 / 32 | candidate_budget | 0.01 | 5/5 | -0.196 |
| flowers102 / resnet18 / fp16 / 32 | candidate_budget | 0.02 | 5/5 | +0.196 |
| flowers102 / resnet18 / fp16 / 32 | candidate_budget | 0.05 | 5/5 | +0.784 |
| flowers102 / resnet18 / fp16 / 32 | candidate_budget | 0.1 | 5/5 | +0.980 |
| flowers102 / resnet18 / fp16 / 32 | latency_ceiling_ms | 0.1 | 5/5 | -0.196 |
| flowers102 / resnet18 / fp16 / 32 | latency_ceiling_ms | 0.25 | 3/5 | -0.784 |
| flowers102 / resnet18 / fp16 / 32 | latency_ceiling_ms | 0.5 | 5/5 | -0.392 |
| flowers102 / resnet18 / fp16 / 64 | candidate_budget | 0.005 | 5/5 | +0.784 |
| flowers102 / resnet18 / fp16 / 64 | candidate_budget | 0.01 | 5/5 | -0.588 |
| flowers102 / resnet18 / fp16 / 64 | candidate_budget | 0.02 | 5/5 | +1.373 |
| flowers102 / resnet18 / fp16 / 64 | candidate_budget | 0.05 | 5/5 | +0.784 |
| flowers102 / resnet18 / fp16 / 64 | candidate_budget | 0.1 | 5/5 | -0.196 |
| flowers102 / resnet18 / fp16 / 64 | latency_ceiling_ms | 0.1 | 5/5 | +0.784 |
| flowers102 / resnet18 / fp16 / 64 | latency_ceiling_ms | 0.25 | 5/5 | +0.196 |
| flowers102 / resnet18 / fp16 / 64 | latency_ceiling_ms | 0.5 | 5/5 | +0.196 |
| flowers102 / resnet18 / fp32 / 32 | candidate_budget | 0.005 | 5/5 | +2.549 |
| flowers102 / resnet18 / fp32 / 32 | candidate_budget | 0.01 | 5/5 | +0.784 |
| flowers102 / resnet18 / fp32 / 32 | candidate_budget | 0.02 | 5/5 | +0.196 |
| flowers102 / resnet18 / fp32 / 32 | candidate_budget | 0.05 | 5/5 | +0.980 |
| flowers102 / resnet18 / fp32 / 32 | candidate_budget | 0.1 | 5/5 | +0.588 |
| flowers102 / resnet18 / fp32 / 32 | latency_ceiling_ms | 0.1 | 5/5 | +1.176 |
| flowers102 / resnet18 / fp32 / 32 | latency_ceiling_ms | 0.25 | 5/5 | +0.196 |
| flowers102 / resnet18 / fp32 / 32 | latency_ceiling_ms | 0.5 | 5/5 | +0.000 |
| flowers102 / resnet18 / fp32 / 64 | candidate_budget | 0.005 | 5/5 | -1.569 |
| flowers102 / resnet18 / fp32 / 64 | candidate_budget | 0.01 | 5/5 | -1.765 |
| flowers102 / resnet18 / fp32 / 64 | candidate_budget | 0.02 | 5/5 | -0.392 |
| flowers102 / resnet18 / fp32 / 64 | candidate_budget | 0.05 | 5/5 | +0.392 |
| flowers102 / resnet18 / fp32 / 64 | candidate_budget | 0.1 | 5/5 | -0.392 |
| flowers102 / resnet18 / fp32 / 64 | latency_ceiling_ms | 0.1 | 5/5 | +0.000 |
| flowers102 / resnet18 / fp32 / 64 | latency_ceiling_ms | 0.25 | 5/5 | +0.000 |
| flowers102 / resnet18 / fp32 / 64 | latency_ceiling_ms | 0.5 | 5/5 | +0.784 |
| sop / dinov2_s14 / bf16 / 256 | candidate_budget | 0.005 | 5/5 | -0.633 |
| sop / dinov2_s14 / bf16 / 256 | candidate_budget | 0.01 | 5/5 | -0.100 |
| sop / dinov2_s14 / bf16 / 256 | candidate_budget | 0.02 | 5/5 | +0.067 |
| sop / dinov2_s14 / bf16 / 256 | candidate_budget | 0.05 | 5/5 | +0.000 |
| sop / dinov2_s14 / bf16 / 256 | candidate_budget | 0.1 | 5/5 | +0.033 |
| sop / dinov2_s14 / bf16 / 256 | latency_ceiling_ms | 0.1 | 5/5 | +0.000 |
| sop / dinov2_s14 / bf16 / 256 | latency_ceiling_ms | 0.25 | 5/5 | +0.267 |
| sop / dinov2_s14 / bf16 / 256 | latency_ceiling_ms | 0.5 | 5/5 | +0.367 |
| sop / dinov2_s14 / bf16 / 1024 | candidate_budget | 0.005 | 5/5 | -0.067 |
| sop / dinov2_s14 / bf16 / 1024 | candidate_budget | 0.01 | 5/5 | -0.567 |
| sop / dinov2_s14 / bf16 / 1024 | candidate_budget | 0.02 | 5/5 | -0.167 |
| sop / dinov2_s14 / bf16 / 1024 | candidate_budget | 0.05 | 5/5 | +0.000 |
| sop / dinov2_s14 / bf16 / 1024 | candidate_budget | 0.1 | 5/5 | +0.033 |
| sop / dinov2_s14 / bf16 / 1024 | latency_ceiling_ms | 0.1 | 5/5 | +0.200 |
| sop / dinov2_s14 / bf16 / 1024 | latency_ceiling_ms | 0.25 | 5/5 | -2.100 |
| sop / dinov2_s14 / bf16 / 1024 | latency_ceiling_ms | 0.5 | 5/5 | +0.200 |
| sop / dinov2_s14 / fp16 / 256 | candidate_budget | 0.005 | 5/5 | -0.367 |
| sop / dinov2_s14 / fp16 / 256 | candidate_budget | 0.01 | 5/5 | -0.200 |
| sop / dinov2_s14 / fp16 / 256 | candidate_budget | 0.02 | 5/5 | -0.033 |
| sop / dinov2_s14 / fp16 / 256 | candidate_budget | 0.05 | 5/5 | -0.300 |
| sop / dinov2_s14 / fp16 / 256 | candidate_budget | 0.1 | 5/5 | -0.033 |
| sop / dinov2_s14 / fp16 / 256 | latency_ceiling_ms | 0.1 | 5/5 | +0.067 |
| sop / dinov2_s14 / fp16 / 256 | latency_ceiling_ms | 0.25 | 5/5 | -0.100 |
| sop / dinov2_s14 / fp16 / 256 | latency_ceiling_ms | 0.5 | 5/5 | -0.733 |
| sop / dinov2_s14 / fp16 / 1024 | candidate_budget | 0.005 | 5/5 | -0.767 |
| sop / dinov2_s14 / fp16 / 1024 | candidate_budget | 0.01 | 5/5 | -0.700 |
| sop / dinov2_s14 / fp16 / 1024 | candidate_budget | 0.02 | 5/5 | -0.267 |
| sop / dinov2_s14 / fp16 / 1024 | candidate_budget | 0.05 | 5/5 | -0.067 |
| sop / dinov2_s14 / fp16 / 1024 | candidate_budget | 0.1 | 5/5 | -0.100 |
| sop / dinov2_s14 / fp16 / 1024 | latency_ceiling_ms | 0.1 | 5/5 | -1.800 |
| sop / dinov2_s14 / fp16 / 1024 | latency_ceiling_ms | 0.25 | 5/5 | -2.233 |
| sop / dinov2_s14 / fp16 / 1024 | latency_ceiling_ms | 0.5 | 5/5 | -0.067 |
| sop / dinov2_s14 / fp32 / 256 | candidate_budget | 0.005 | 5/5 | +0.033 |
| sop / dinov2_s14 / fp32 / 256 | candidate_budget | 0.01 | 5/5 | -0.400 |
| sop / dinov2_s14 / fp32 / 256 | candidate_budget | 0.02 | 5/5 | -0.167 |
| sop / dinov2_s14 / fp32 / 256 | candidate_budget | 0.05 | 5/5 | +0.033 |
| sop / dinov2_s14 / fp32 / 256 | candidate_budget | 0.1 | 5/5 | +0.033 |
| sop / dinov2_s14 / fp32 / 256 | latency_ceiling_ms | 0.1 | 5/5 | -0.233 |
| sop / dinov2_s14 / fp32 / 256 | latency_ceiling_ms | 0.25 | 5/5 | +0.100 |
| sop / dinov2_s14 / fp32 / 256 | latency_ceiling_ms | 0.5 | 5/5 | -0.767 |
| sop / dinov2_s14 / fp32 / 1024 | candidate_budget | 0.005 | 5/5 | -0.500 |
| sop / dinov2_s14 / fp32 / 1024 | candidate_budget | 0.01 | 5/5 | -0.733 |
| sop / dinov2_s14 / fp32 / 1024 | candidate_budget | 0.02 | 5/5 | +0.033 |
| sop / dinov2_s14 / fp32 / 1024 | candidate_budget | 0.05 | 5/5 | -0.033 |
| sop / dinov2_s14 / fp32 / 1024 | candidate_budget | 0.1 | 5/5 | -0.067 |
| sop / dinov2_s14 / fp32 / 1024 | latency_ceiling_ms | 0.1 | 5/5 | -0.467 |
| sop / dinov2_s14 / fp32 / 1024 | latency_ceiling_ms | 0.25 | 5/5 | -0.533 |
| sop / dinov2_s14 / fp32 / 1024 | latency_ceiling_ms | 0.5 | 5/5 | -0.033 |
| sop / resnet18 / bf16 / 256 | candidate_budget | 0.005 | 5/5 | -0.500 |
| sop / resnet18 / bf16 / 256 | candidate_budget | 0.01 | 5/5 | -0.033 |
| sop / resnet18 / bf16 / 256 | candidate_budget | 0.02 | 5/5 | -0.333 |
| sop / resnet18 / bf16 / 256 | candidate_budget | 0.05 | 5/5 | -0.067 |
| sop / resnet18 / bf16 / 256 | candidate_budget | 0.1 | 5/5 | -0.033 |
| sop / resnet18 / bf16 / 256 | latency_ceiling_ms | 0.1 | 5/5 | -0.667 |
| sop / resnet18 / bf16 / 256 | latency_ceiling_ms | 0.25 | 5/5 | +0.267 |
| sop / resnet18 / bf16 / 256 | latency_ceiling_ms | 0.5 | 5/5 | -0.333 |
| sop / resnet18 / bf16 / 1024 | candidate_budget | 0.005 | 5/5 | -0.067 |
| sop / resnet18 / bf16 / 1024 | candidate_budget | 0.01 | 5/5 | -0.100 |
| sop / resnet18 / bf16 / 1024 | candidate_budget | 0.02 | 5/5 | -0.467 |
| sop / resnet18 / bf16 / 1024 | candidate_budget | 0.05 | 5/5 | -0.233 |
| sop / resnet18 / bf16 / 1024 | candidate_budget | 0.1 | 5/5 | -0.100 |
| sop / resnet18 / bf16 / 1024 | latency_ceiling_ms | 0.1 | 2/5 | +0.683 |
| sop / resnet18 / bf16 / 1024 | latency_ceiling_ms | 0.25 | 5/5 | +3.233 |
| sop / resnet18 / bf16 / 1024 | latency_ceiling_ms | 0.5 | 5/5 | -0.033 |
| sop / resnet18 / fp16 / 256 | candidate_budget | 0.005 | 5/5 | -0.333 |
| sop / resnet18 / fp16 / 256 | candidate_budget | 0.01 | 5/5 | -0.333 |
| sop / resnet18 / fp16 / 256 | candidate_budget | 0.02 | 5/5 | -0.467 |
| sop / resnet18 / fp16 / 256 | candidate_budget | 0.05 | 5/5 | -0.067 |
| sop / resnet18 / fp16 / 256 | candidate_budget | 0.1 | 5/5 | +0.067 |
| sop / resnet18 / fp16 / 256 | latency_ceiling_ms | 0.1 | 5/5 | +8.167 |
| sop / resnet18 / fp16 / 256 | latency_ceiling_ms | 0.25 | 5/5 | +0.067 |
| sop / resnet18 / fp16 / 256 | latency_ceiling_ms | 0.5 | 5/5 | +0.267 |
| sop / resnet18 / fp16 / 1024 | candidate_budget | 0.005 | 5/5 | -0.133 |
| sop / resnet18 / fp16 / 1024 | candidate_budget | 0.01 | 5/5 | +0.100 |
| sop / resnet18 / fp16 / 1024 | candidate_budget | 0.02 | 5/5 | -0.200 |
| sop / resnet18 / fp16 / 1024 | candidate_budget | 0.05 | 5/5 | -0.100 |
| sop / resnet18 / fp16 / 1024 | candidate_budget | 0.1 | 5/5 | -0.033 |
| sop / resnet18 / fp16 / 1024 | latency_ceiling_ms | 0.1 | 3/5 | -0.567 |
| sop / resnet18 / fp16 / 1024 | latency_ceiling_ms | 0.25 | 5/5 | +3.633 |
| sop / resnet18 / fp16 / 1024 | latency_ceiling_ms | 0.5 | 5/5 | +0.200 |
| sop / resnet18 / fp32 / 256 | candidate_budget | 0.005 | 5/5 | -0.333 |
| sop / resnet18 / fp32 / 256 | candidate_budget | 0.01 | 5/5 | -0.200 |
| sop / resnet18 / fp32 / 256 | candidate_budget | 0.02 | 5/5 | +0.033 |
| sop / resnet18 / fp32 / 256 | candidate_budget | 0.05 | 5/5 | +0.167 |
| sop / resnet18 / fp32 / 256 | candidate_budget | 0.1 | 5/5 | +0.133 |
| sop / resnet18 / fp32 / 256 | latency_ceiling_ms | 0.1 | 5/5 | +1.167 |
| sop / resnet18 / fp32 / 256 | latency_ceiling_ms | 0.25 | 5/5 | +0.333 |
| sop / resnet18 / fp32 / 256 | latency_ceiling_ms | 0.5 | 5/5 | +2.267 |
| sop / resnet18 / fp32 / 1024 | candidate_budget | 0.005 | 5/5 | -0.100 |
| sop / resnet18 / fp32 / 1024 | candidate_budget | 0.01 | 5/5 | -0.433 |
| sop / resnet18 / fp32 / 1024 | candidate_budget | 0.02 | 5/5 | -0.200 |
| sop / resnet18 / fp32 / 1024 | candidate_budget | 0.05 | 5/5 | -0.167 |
| sop / resnet18 / fp32 / 1024 | candidate_budget | 0.1 | 5/5 | +0.100 |
| sop / resnet18 / fp32 / 1024 | latency_ceiling_ms | 0.1 | 2/5 | +4.817 |
| sop / resnet18 / fp32 / 1024 | latency_ceiling_ms | 0.25 | 5/5 | +3.633 |
| sop / resnet18 / fp32 / 1024 | latency_ceiling_ms | 0.5 | 5/5 | -0.067 |

Candidate budgets count actual gallery distances and exclude coarse centroid comparisons; they are not equal wall-clock budgets. All index-build times, calibration profiles, selected nprobe, held-out p50/p95/p99, batch throughput and deadline failures remain in per-pair retrieval JSON and prediction NPZ files.

## Interpretation limits

SOP measures unseen product identities; Flowers102 measures known flower categories with different images. Flowers is smaller and uses different k, so this is a domain-and-scale extension. The encoder factor combines architecture, pretraining and official preprocessing. No audit of pretraining-image overlap was performed. Compare raw MSE only within each dataset/encoder space. No new long-tail intervention is included in this crossed extension.

V1, V2, the existing-index budget study and all publication drafts are preserved. See the local protocol for sources and split definitions.
