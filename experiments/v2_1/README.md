# V2.1: independent dataset and encoder comparison

**Completed: 840 fits, 120 paired comparisons.** This extension crosses SOP/Flowers102 with ResNet-18/DINOv2-S/14, using FP16/BF16/IEEE FP32 and five paired seeds. V1 and V2 remain separate, preserved studies.

| Finding | Completed result |
|---|---|
| Validation targets attained | E-means 114/120; reached sooner in 101/120 |
| SOP | All 60 targets attained; 59 reached sooner |
| Small-data timing loss | Flowers/ResNet/FP16/k=32: Flash faster in all five seeds |
| Equal candidate budgets | Tight SOP budgets often favored Flash; Flowers has wins for both |
| Encoder change | Exact R@10 improves with DINOv2 on both datasets |

[Full reviewed findings](analysis/DETAILED_FINDINGS.md) · [All measured tables](results/REPORT.md) · [Original fixed protocol](PROTOCOL.md) · [V2.1 animations](../../docs/ANIMATIONS.md#version-21-addendum)

## Start from a fresh checkout

**No previous V1, V2 or budget run is required.** The current standalone runner owns its environment, prepares raw assets, reconstructs the published split from bundled row indices, extracts features and runs the requested cell. Existing data/model caches are optional.

Use Windows, an existing Python 3.10 interpreter and an NVIDIA driver for fits. No system CUDA toolkit or global Python packages are installed. If Python 3.10 is not the default, pass `-Python <path>`.

```powershell
# No-data, no-GPU protocol/software checks; creates a local uv environment if absent.
.\scripts\reproduce.ps1 -Experiment v2_1 -Stage check

# Real Flowers/ResNet smoke from empty raw data: seven fits, one pair.
.\scripts\reproduce.ps1 -Experiment v2_1 -Stage all -Profile smoke `
    -Dataset flowers102 -Encoder resnet18 -Detached

# Run SOP/DINOv2 directly; the Flowers run is not a prerequisite.
.\scripts\reproduce.ps1 -Experiment v2_1 -Stage all -Profile smoke `
    -Dataset sop -Encoder dinov2_s14 -Precision fp16 -Detached

# All four feature spaces, all precisions, five seeds: 840 fits, 120 pairs.
.\scripts\reproduce.ps1 -Experiment v2_1 -Stage all -Profile full -Detached
```

The local `run.ps1`/`start.ps1` wrappers forward to this standalone interface; they no longer require V2's virtual environment. Select `-Dataset`, `-Encoder` and `-Precision` independently. Run timed campaigns sequentially. The launcher prints the actual status path under `results/reproductions/`; the original `results/` in this folder is never overwritten by these commands.

The pipeline is checks → requested assets → splits → GPU compatibility → embeddings → fresh fits → validation-only selection → independent clustering test → calibrated retrieval → report. Stages within a run need their own earlier inputs; each complete experiment/cell prepares them without another experiment. Resume verifies configuration, source and input identities. Changing frozen inputs requires a new output directory.

[Detailed independent-run instructions and sizes](../../docs/REPRODUCING.md) · [Clean-copy validation](../../reproduce/validation/clean_checkout.json) · [Real-data smoke report](../../reproduce/validation/flowers_smoke_report.md)

## Recorded campaign and provenance

The measured campaign in `results/` used the original source captured in `results/source_snapshot.zip` and its run manifest. The original SOP/ResNet feature cache was reused then, but all fit timings were new. The current standalone implementation can recreate features from the raw dataset instead.

Live documentation, tests and launchers have since been improved for independent reproduction. They are not a claim that the historical campaign ran with today's launchers. No fit, centroid, prediction or reported measurement was changed. Earlier publication files were preserved before the README update; Medium and LinkedIn drafts remain unchanged.

The source bundle excludes large downloaded images, model weights, feature matrices and centroids. Per-query prediction archives are distributed separately in `dist/e-means-evidence.zip`; the runner regenerates them. See the root README for all three versions and reusable GIF/MP4 media.
