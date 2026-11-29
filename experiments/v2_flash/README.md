# Version 2 addendum: official Flash-KMeans and product-image search

V2 extends the original V1 benchmark and curation study. V1 results and media remain
in the root README, report and post drafts. This folder records the completed
Flash-KMeans/product-search extension; the immutable measured campaign lives in
`results/comparison/`, including its original `source_snapshot.zip` and `run_manifest.json`.
Live documentation and publication/preservation helpers can evolve without modifying
that snapshot or any measurement.

**1,220 fits · 140 search indexes · FP16/BF16/IEEE FP32 · five paired seeds.**

- E-means reached the Flash@25 validation-loss target sooner in all 60 paired cases.
- Flash completed equal numbers of low-precision passes sooner and won several
  product-search comparisons that examined very few index buckets.
- Overall search quality was similar. FP32 gave little consistent loss improvement.
- V1's isolated rare-mode failure did not recur in this product-embedding workload;
  disabling revival increased loss in every matched V2 ablation.

[Full analysis and figures](analysis/REPORT.md) · [Original protocol](PROTOCOL.md)
· [Paired training CSV](analysis/paired_crossings.csv) · [Paired search CSV](analysis/paired_search.csv)
· [Both versions' animations](../../docs/ANIMATIONS.md)

## Reproduce independently from a fresh checkout

The current standalone runner prepares its own uv environment, SOP input, ResNet
weights/features and split protocols. It does not require a V1 run, V1 output files,
an existing V2 environment or cached embeddings. Use Windows, an existing Python 3.10
interpreter and an NVIDIA driver; no global packages or CUDA toolkit are installed.

```powershell
# Fast protocol checks without images or model weights.
.\scripts\reproduce.ps1 -Experiment v2 -Stage check

# Synthetic integration smoke with the real GPU solvers and fixed-probe search.
.\scripts\reproduce.ps1 -Experiment v2 -Stage fixture -Detached

# Real SOP smoke, or the complete 1,220-fit grid.
.\scripts\reproduce.ps1 -Experiment v2 -Stage all -Profile smoke -Detached
.\scripts\reproduce.ps1 -Experiment v2 -Stage all -Profile full -Detached
```

Run these examples separately. Natural and long-tail workloads can be selected with
`-Dataset sop` / `-Dataset sop_long_tail`; precision can also be selected independently.
`start-comparison.ps1` forwards to the standalone interface and retains
`-ResultsDirectory` for a custom output. New runs write under `results/reproductions/`,
leaving the original `results/comparison/` untouched.

V2 keeps the original fractional epoch grid, shared starts, 25-iteration target,
fixed-nprobe search and BF16 no-revival control. The extracted backend uses the same
official solver calls. Historical scripts/source snapshots remain for provenance;
the public independent entry point lives in `reproduce/`.

[Full setup, data sizes, resume and validation](../../docs/REPRODUCING.md)

## Publication and preservation

V1's original files are retained in `archives/v1-2026-11-21/protected-files.zip`.
V2's original source is in `results/comparison/source_snapshot.zip`. Source and
documentation improvements do not replace either snapshot or their measurements.
V2.1 extends this study in a separate folder.

The current release builder updates versioned README/media links and packages all
three versions without editing the Medium or LinkedIn drafts. Those drafts remain
at V1+V2 pending the final editorial update.
