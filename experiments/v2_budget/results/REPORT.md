# V2.1: matched search budgets on saved product-image embeddings

Completed all 60 paired comparisons, reusing the original V2 selected centroids.

No new dataset/model download or clustering fit was performed. Original V1/V2 results,
posts, README and publication bundles were left unchanged: **True**.

This addendum uses 500 new calibration queries and 3,000 new evaluation queries, all
from products never used as queries in V2. The shared shuffled gallery has 54,002 images.
Therefore absolute recalls should not be compared directly with the old query split.

## Equal candidate work

Native FAISS caps were verified by distance counters. Routing all coarse lists is
included in batch time, but the budget counts gallery distances only. Positive recall
differences favor e-means; negative differences favor Flash. Intervals vary optimizer seeds.

| Budget | Precision | Distribution | k | E minus F product recall, pp [95% CI] | E wins / F wins |
|---|---|---|---:|---:|---:|
| 64 | bf16 | category_long_tail | 256 | -0.480 [-0.800, -0.213] | 0 / 5 |
| 64 | bf16 | category_long_tail | 1024 | +0.320 [-0.447, +1.020] | 3 / 2 |
| 64 | bf16 | natural | 256 | -0.127 [-0.667, +0.353] | 2 / 3 |
| 64 | bf16 | natural | 1024 | -0.487 [-0.933, -0.040] | 1 / 4 |
| 64 | fp16 | category_long_tail | 256 | +0.147 [-0.180, +0.593] | 3 / 2 |
| 64 | fp16 | category_long_tail | 1024 | -0.207 [-1.120, +0.873] | 2 / 3 |
| 64 | fp16 | natural | 256 | +0.113 [-0.393, +0.553] | 3 / 1 |
| 64 | fp16 | natural | 1024 | -0.013 [-0.440, +0.533] | 2 / 3 |
| 64 | fp32 | category_long_tail | 256 | -0.113 [-0.560, +0.220] | 2 / 3 |
| 64 | fp32 | category_long_tail | 1024 | -0.200 [-1.093, +0.673] | 3 / 2 |
| 64 | fp32 | natural | 256 | -0.053 [-0.567, +0.433] | 2 / 2 |
| 64 | fp32 | natural | 1024 | -0.187 [-1.207, +0.833] | 2 / 3 |
| 128 | bf16 | category_long_tail | 256 | -0.247 [-0.527, +0.073] | 1 / 4 |
| 128 | bf16 | category_long_tail | 1024 | +0.007 [-0.707, +0.733] | 2 / 3 |
| 128 | bf16 | natural | 256 | -0.107 [-0.787, +0.620] | 2 / 3 |
| 128 | bf16 | natural | 1024 | -0.420 [-1.047, +0.153] | 1 / 4 |
| 128 | fp16 | category_long_tail | 256 | -0.107 [-0.547, +0.413] | 2 / 3 |
| 128 | fp16 | category_long_tail | 1024 | -0.007 [-0.747, +1.020] | 2 / 3 |
| 128 | fp16 | natural | 256 | -0.040 [-0.947, +0.733] | 3 / 2 |
| 128 | fp16 | natural | 1024 | -0.427 [-1.020, +0.100] | 1 / 3 |
| 128 | fp32 | category_long_tail | 256 | +0.447 [-0.107, +1.000] | 4 / 1 |
| 128 | fp32 | category_long_tail | 1024 | -0.720 [-1.647, +0.080] | 2 / 3 |
| 128 | fp32 | natural | 256 | -0.193 [-0.933, +0.527] | 3 / 2 |
| 128 | fp32 | natural | 1024 | -0.147 [-0.653, +0.253] | 2 / 3 |
| 256 | bf16 | category_long_tail | 256 | -0.220 [-0.393, -0.047] | 0 / 3 |
| 256 | bf16 | category_long_tail | 1024 | +0.200 [-0.987, +1.480] | 2 / 2 |
| 256 | bf16 | natural | 256 | +0.493 [-0.047, +0.947] | 4 / 1 |
| 256 | bf16 | natural | 1024 | -0.107 [-0.300, +0.107] | 1 / 3 |
| 256 | fp16 | category_long_tail | 256 | -0.740 [-1.273, -0.293] | 0 / 5 |
| 256 | fp16 | category_long_tail | 1024 | +0.113 [-0.633, +0.973] | 2 / 3 |
| 256 | fp16 | natural | 256 | +0.313 [-0.173, +1.067] | 3 / 2 |
| 256 | fp16 | natural | 1024 | -0.407 [-0.807, -0.007] | 1 / 3 |
| 256 | fp32 | category_long_tail | 256 | -0.220 [-0.787, +0.327] | 2 / 3 |
| 256 | fp32 | category_long_tail | 1024 | -0.333 [-1.220, +0.447] | 2 / 3 |
| 256 | fp32 | natural | 256 | -0.120 [-0.320, +0.040] | 2 / 2 |
| 256 | fp32 | natural | 1024 | -0.613 [-1.053, -0.173] | 1 / 4 |
| 512 | bf16 | category_long_tail | 256 | -0.827 [-1.020, -0.660] | 0 / 5 |
| 512 | bf16 | category_long_tail | 1024 | +0.293 [-0.153, +0.640] | 4 / 1 |
| 512 | bf16 | natural | 256 | +0.267 [+0.007, +0.527] | 3 / 2 |
| 512 | bf16 | natural | 1024 | -0.287 [-0.780, +0.207] | 2 / 3 |
| 512 | fp16 | category_long_tail | 256 | -1.067 [-1.547, -0.587] | 0 / 5 |
| 512 | fp16 | category_long_tail | 1024 | +0.087 [-0.313, +0.460] | 3 / 2 |
| 512 | fp16 | natural | 256 | -0.280 [-0.747, +0.233] | 1 / 4 |
| 512 | fp16 | natural | 1024 | -0.673 [-1.053, -0.293] | 0 / 5 |
| 512 | fp32 | category_long_tail | 256 | -0.853 [-1.453, -0.340] | 0 / 4 |
| 512 | fp32 | category_long_tail | 1024 | -0.307 [-0.887, +0.293] | 2 / 3 |
| 512 | fp32 | natural | 256 | -0.193 [-0.973, +0.560] | 2 / 3 |
| 512 | fp32 | natural | 1024 | -0.420 [-0.653, -0.187] | 0 / 5 |
| 1024 | bf16 | category_long_tail | 256 | -0.207 [-0.553, +0.073] | 1 / 4 |
| 1024 | bf16 | category_long_tail | 1024 | -0.160 [-0.340, +0.053] | 1 / 3 |
| 1024 | bf16 | natural | 256 | +0.287 [+0.173, +0.433] | 5 / 0 |
| 1024 | bf16 | natural | 1024 | -0.373 [-0.680, -0.013] | 1 / 4 |
| 1024 | fp16 | category_long_tail | 256 | -0.640 [-1.227, +0.113] | 1 / 4 |
| 1024 | fp16 | category_long_tail | 1024 | -0.373 [-0.460, -0.260] | 0 / 5 |
| 1024 | fp16 | natural | 256 | -0.113 [-0.327, +0.093] | 1 / 3 |
| 1024 | fp16 | natural | 1024 | -0.353 [-0.673, -0.093] | 1 / 4 |
| 1024 | fp32 | category_long_tail | 256 | -0.373 [-0.860, +0.127] | 1 / 4 |
| 1024 | fp32 | category_long_tail | 1024 | +0.040 [-0.333, +0.447] | 3 / 2 |
| 1024 | fp32 | natural | 256 | -0.073 [-0.480, +0.353] | 2 / 3 |
| 1024 | fp32 | natural | 1024 | -0.673 [-0.987, -0.340] | 0 / 5 |
| 2048 | bf16 | category_long_tail | 256 | -0.407 [-0.693, -0.120] | 0 / 5 |
| 2048 | bf16 | category_long_tail | 1024 | -0.133 [-0.400, +0.133] | 2 / 3 |
| 2048 | bf16 | natural | 256 | +0.113 [-0.193, +0.420] | 3 / 2 |
| 2048 | bf16 | natural | 1024 | -0.033 [-0.407, +0.253] | 3 / 2 |
| 2048 | fp16 | category_long_tail | 256 | -0.420 [-0.627, -0.227] | 0 / 5 |
| 2048 | fp16 | category_long_tail | 1024 | -0.193 [-0.360, -0.047] | 0 / 4 |
| 2048 | fp16 | natural | 256 | +0.087 [-0.173, +0.380] | 3 / 2 |
| 2048 | fp16 | natural | 1024 | -0.073 [-0.153, +0.007] | 2 / 3 |
| 2048 | fp32 | category_long_tail | 256 | -0.420 [-0.560, -0.280] | 0 / 5 |
| 2048 | fp32 | category_long_tail | 1024 | -0.160 [-0.293, +0.000] | 1 / 4 |
| 2048 | fp32 | natural | 256 | -0.133 [-0.407, +0.093] | 2 / 3 |
| 2048 | fp32 | natural | 1024 | -0.140 [-0.427, +0.080] | 1 / 3 |
| 4096 | bf16 | category_long_tail | 256 | -0.160 [-0.480, +0.173] | 1 / 3 |
| 4096 | bf16 | category_long_tail | 1024 | -0.033 [-0.120, +0.047] | 2 / 3 |
| 4096 | bf16 | natural | 256 | +0.000 [-0.167, +0.173] | 2 / 3 |
| 4096 | bf16 | natural | 1024 | +0.007 [-0.180, +0.167] | 3 / 2 |
| 4096 | fp16 | category_long_tail | 256 | -0.227 [-0.547, +0.000] | 1 / 3 |
| 4096 | fp16 | category_long_tail | 1024 | -0.153 [-0.240, -0.080] | 0 / 5 |
| 4096 | fp16 | natural | 256 | -0.053 [-0.113, -0.000] | 1 / 4 |
| 4096 | fp16 | natural | 1024 | -0.180 [-0.313, -0.067] | 0 / 4 |
| 4096 | fp32 | category_long_tail | 256 | +0.067 [-0.113, +0.233] | 3 / 2 |
| 4096 | fp32 | category_long_tail | 1024 | -0.007 [-0.173, +0.160] | 2 / 3 |
| 4096 | fp32 | natural | 256 | -0.093 [-0.320, +0.200] | 1 / 4 |
| 4096 | fp32 | natural | 1024 | -0.160 [-0.313, -0.007] | 2 / 3 |

## Shared latency ceilings

Each method chose nprobe using calibration product recall subject to a p95 headroom
constraint. Test deadlines can still fail. The table shows the number of pairs actually
meeting both test deadlines. Differences below condition on those pairs; failures and
infeasible settings remain in the raw CSV/JSON and must not be hidden as matched wins.

| Ceiling, ms | Precision | Distribution | k | Both within test ceiling | Matched recall difference, pp |
|---|---|---|---:|---:|---:|
| 0.1 | bf16 | category_long_tail | 256 | 1/5 | +0.267 |
| 0.1 | bf16 | category_long_tail | 1024 | 0/5 | not available |
| 0.1 | bf16 | natural | 256 | 4/5 | +0.383 |
| 0.1 | bf16 | natural | 1024 | 2/5 | +9.250 |
| 0.1 | fp16 | category_long_tail | 256 | 3/5 | +0.111 |
| 0.1 | fp16 | category_long_tail | 1024 | 0/5 | not available |
| 0.1 | fp16 | natural | 256 | 5/5 | -1.747 |
| 0.1 | fp16 | natural | 1024 | 3/5 | -3.433 |
| 0.1 | fp32 | category_long_tail | 256 | 1/5 | -0.067 |
| 0.1 | fp32 | category_long_tail | 1024 | 0/5 | not available |
| 0.1 | fp32 | natural | 256 | 5/5 | -0.340 |
| 0.1 | fp32 | natural | 1024 | 0/5 | not available |
| 0.25 | bf16 | category_long_tail | 256 | 5/5 | -0.327 |
| 0.25 | bf16 | category_long_tail | 1024 | 4/5 | +0.142 |
| 0.25 | bf16 | natural | 256 | 5/5 | +0.380 |
| 0.25 | bf16 | natural | 1024 | 5/5 | +0.940 |
| 0.25 | fp16 | category_long_tail | 256 | 5/5 | +0.887 |
| 0.25 | fp16 | category_long_tail | 1024 | 5/5 | -1.240 |
| 0.25 | fp16 | natural | 256 | 5/5 | +0.147 |
| 0.25 | fp16 | natural | 1024 | 5/5 | +1.840 |
| 0.25 | fp32 | category_long_tail | 256 | 5/5 | -1.620 |
| 0.25 | fp32 | category_long_tail | 1024 | 5/5 | -0.260 |
| 0.25 | fp32 | natural | 256 | 5/5 | +0.040 |
| 0.25 | fp32 | natural | 1024 | 5/5 | +1.560 |
| 0.5 | bf16 | category_long_tail | 256 | 5/5 | -0.067 |
| 0.5 | bf16 | category_long_tail | 1024 | 4/5 | +0.475 |
| 0.5 | bf16 | natural | 256 | 5/5 | +0.353 |
| 0.5 | bf16 | natural | 1024 | 5/5 | -0.293 |
| 0.5 | fp16 | category_long_tail | 256 | 5/5 | -0.353 |
| 0.5 | fp16 | category_long_tail | 1024 | 3/5 | +0.144 |
| 0.5 | fp16 | natural | 256 | 5/5 | +0.113 |
| 0.5 | fp16 | natural | 1024 | 5/5 | +0.067 |
| 0.5 | fp32 | category_long_tail | 256 | 5/5 | -1.787 |
| 0.5 | fp32 | category_long_tail | 1024 | 5/5 | -0.473 |
| 0.5 | fp32 | natural | 256 | 5/5 | -0.847 |
| 0.5 | fp32 | natural | 1024 | 5/5 | +0.033 |

## Interpretation limits and evidence

Five optimizer seeds and one frozen dataset/encoder/laptop do not establish a universal
winner. Candidate matching and latency constraints are distinct experiments. Single-query
p50/p95 use one CPU thread; batched throughput uses four and is reported separately.
Recall measures product identity; exact-vector recall is also stored. Query intervals
condition on the tested optimizer seeds and are separate from seed-bootstrap intervals.

[Protocol](../PROTOCOL.md) · [Plan/source/input manifest](manifest.json) · [Paired CSV](paired_results.csv)
· [All summary statistics](summary.json) · [Pair records](pairs/) · [Per-query predictions and timings](predictions/)
