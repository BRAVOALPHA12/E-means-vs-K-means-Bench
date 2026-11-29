# Animated explanations and reusable videos

Twelve clips cover V1, V2 and V2.1. [Watch all three versions (168 seconds)](../publishing/media/study_explainer_v1_v2_v21.mp4), or browse each version below. The original V1/V2 media are preserved.


Four short clips explain the update rules, a recorded failure case, actual image curation,
and the measured trade-offs. They use the same visual palette as the report and work without
audio. Large labels explain the action; SRT/VTT files provide companion captions.

**For LinkedIn:** attach [the complete 52-second MP4](../publishing/media/study_explainer.mp4)
and optionally [its SRT captions](../publishing/media/study_explainer.srt), then paste the
[LinkedIn draft](../publishing/LINKEDIN_POST.txt). The square 1080 x 1080 H.264 export is
designed for the feed. MP4 is a supported format in [LinkedIn's video guidance](https://www.linkedin.com/help/linkedin/answer/a548372).

**For GitHub and Medium:** use the GIF versions below. The README already embeds the update-rule
GIF; the Medium draft includes the update-rule, revival and curation GIFs. Medium supports
direct GIF upload through its [image editor](https://help.medium.com/hc/en-us/articles/215679797-Using-images).
GitHub supports GIF and MP4 attachments and recommends H.264 for broad video compatibility:
[official guidance](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/attaching-files).

## 1. One pass, two update rules — 12 seconds

[![Static poster: full-batch means versus mini-batch updates](assets/animations/01_update_rules_poster.png)](assets/animations/01_update_rules.gif)

[Watch GIF](assets/animations/01_update_rules.gif) · [MP4](../publishing/media/01_update_rules.mp4)
· [SRT](../publishing/media/01_update_rules.srt) · [VTT](../publishing/media/01_update_rules.vtt)

Lloyd computes its centroid means after a full pass. e-means updates within mini-batches.
The illustration contains 2,000 points in 2D and shows the first pass of an official
three-pass e-means recipe. The axis is rows read, **not elapsed time**. This is illustrative
data, not a benchmark speed result. Point colors show current nearest centroids; rings
show the current e-means mini-batch.

## 2. Why a rare group can be revived away — 14 seconds

[![Static poster: default revival removes the rare group's centroid while the ablation preserves it](assets/animations/02_rare_revival_poster.png)](assets/animations/02_rare_revival.gif)

[Watch GIF](assets/animations/02_rare_revival.gif) · [MP4](../publishing/media/02_rare_revival.mp4)
· [SRT](../publishing/media/02_rare_revival.srt) · [VTT](../publishing/media/02_rare_revival.vtt)

This replays **seed 0 of the actual 8D rare-group benchmark**, from the stored k-means++
initial centroids. The display projects toward the rare group and an orthogonal direction;
training remains eight-dimensional. Pink points identify the real rare group. Its 0.6%
full-data share is below the nominal 1.25% revival share for k=8. The dashed line shows the
actual reassignment at the first revival. Playback pauses around that event and is nonlinear.

The traces use FAISS's public incremental lifecycle and are checked against its official
`train()` output. Both default and no-revival traces match exactly for the installed version.
This visualizes one seed; ten-seed aggregate findings remain in the report. The known
mechanism is credited in the [research notes](RESEARCH.md).

## 3. From clusters to training images — 14 seconds

[![Static poster: actual selected CIFAR-10 images and downstream classifier results](assets/animations/03_image_curation_poster.png)](assets/animations/03_image_curation.gif)

[Watch GIF](assets/animations/03_image_curation.gif) · [MP4](../publishing/media/03_image_curation.mp4)
· [SRT](../publishing/media/03_image_curation.srt) · [VTT](../publishing/media/03_image_curation.vtt)

The embedding projection uses the actual 5,000 frozen ResNet-18 feature vectors. The 1,250
highlighted representatives and displayed thumbnails come from the saved e-means selection
at 25% retention, seed 0. The selection is label-free. The bars reveal measured five-seed
accuracy medians; the full-data reference is one classifier grid. They do not show a clear
e-means accuracy advantage. This is a pipeline explanation, not an optimizer trajectory.

Image credit: [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html), Alex Krizhevsky,
Vinod Nair and Geoffrey Hinton. Source-image indices and data hashes appear in the manifest.

## 4. The measured trade-offs — 12 seconds

[![Static poster: exploratory scale advantage and isolated rare-group loss](assets/animations/04_measured_results_poster.png)](assets/animations/04_measured_results.gif)

[Watch GIF](assets/animations/04_measured_results.gif) · [MP4](../publishing/media/04_measured_results.mp4)
· [SRT](../publishing/media/04_measured_results.srt) · [VTT](../publishing/media/04_measured_results.vtt)

The bars reveal final paired summaries, **not training curves**. The two bars represent
different conditions and devices. The scale extension is exploratory. Every result uses
five e-means epochs versus 25 Lloyd iterations; the GPU baseline is a shared-primitive
Lloyd reference, not Flash-KMeans.

## Files, provenance and regeneration

- GIFs: 640 x 640, 10 fps target, looping, kept below 10 MiB per file.
- MP4s: 1080 x 1080, 24 fps, H.264/yuv420p, approximately 1.4 Mbps, fast-start metadata.
- Static PNG posters: 1080 x 1080, useful for thumbnails or a nonmoving explanation.
- Captions: SRT and VTT for individual clips and the combined video.
- [Manifest](assets/animations/manifest.json): exact sizes, durations, hashes, source indices,
  trace checks and the distinction between illustrations and measurements.

The GitHub upload bundle includes these assets. A separate `dist/e-means-social-media.zip`
contains ready-to-share videos, GIFs, posters, captions and posting instructions.

```powershell
# The encoder is bundled inside the uv environment; no system install is required.
.\scripts\uv.ps1 sync --frozen --extra vision --extra media --group dev --python python
.\scripts\uv.ps1 run --frozen --extra vision --extra media python scripts/build_animations.py
.\scripts\uv.ps1 run --frozen --extra vision --extra media python scripts/build_publication.py
```

For the image clip, prepare CIFAR-10 embeddings and run curation first, as described in the
[run guide](RUNNING.md). Rendering can run detached with `scripts/render-media.ps1`; progress
and failures are recorded in `results/animation-status.json`. Regeneration does not alter
the saved benchmark evidence.


## Version 2 addendum

The original four V1 clips above are retained. Four new 14-second clips extend them.
Use [the 56-second V2 video](../publishing/media/v2/v2_explainer.mp4) for the extension,
or [the complete 108-second V1 + V2 video](../publishing/media/study_explainer_v1_v2.mp4)
with [SRT captions](../publishing/media/study_explainer_v1_v2.srt).

### Training to the same loss target

[![Natural workload, FP16, k=1,024. Fewer passes and lower warm training time at the paired validation-loss target.](assets/animations/v2/v2_01_training_poster.png)](assets/animations/v2/v2_01_training.gif)

[GIF](assets/animations/v2/v2_01_training.gif) · [MP4](../publishing/media/v2/v2_01_training.mp4)
· [SRT](../publishing/media/v2/v2_01_training.srt) · [VTT](../publishing/media/v2/v2_01_training.vtt)

Natural workload, FP16, k=1,024. Fewer passes and lower warm training time at the paired validation-loss target.

### Precision changes the baseline

[![Same absolute time scale. FP32's large ratio uses a slower FP32 baseline and does not imply the fastest absolute setup.](assets/animations/v2/v2_02_precision_poster.png)](assets/animations/v2/v2_02_precision.gif)

[GIF](assets/animations/v2/v2_02_precision.gif) · [MP4](../publishing/media/v2/v2_02_precision.mp4)
· [SRT](../publishing/media/v2/v2_02_precision.srt) · [VTT](../publishing/media/v2/v2_02_precision.vtt)

Same absolute time scale. FP32's large ratio uses a slower FP32 baseline and does not imply the fastest absolute setup.

### Where Flash finds more products

[![Product recall changes as the number of searched buckets rises. Flash wins the one-bucket FP16 case in all five seeds.](assets/animations/v2/v2_03_search_tradeoff_poster.png)](assets/animations/v2/v2_03_search_tradeoff.gif)

[GIF](assets/animations/v2/v2_03_search_tradeoff.gif) · [MP4](../publishing/media/v2/v2_03_search_tradeoff.mp4)
· [SRT](../publishing/media/v2/v2_03_search_tradeoff.srt) · [VTT](../publishing/media/v2/v2_03_search_tradeoff.vtt)

Product recall changes as the number of searched buckets rises. Flash wins the one-bucket FP16 case in all five seeds.

### Revival depends on the data

[![V1's isolated synthetic mode and V2's real product embeddings give different ablation outcomes. The panels use different datasets and metrics.](assets/animations/v2/v2_04_revival_poster.png)](assets/animations/v2/v2_04_revival.gif)

[GIF](assets/animations/v2/v2_04_revival.gif) · [MP4](../publishing/media/v2/v2_04_revival.mp4)
· [SRT](../publishing/media/v2/v2_04_revival.srt) · [VTT](../publishing/media/v2/v2_04_revival.vtt)

V1's isolated synthetic mode and V2's real product embeddings give different ablation outcomes. The panels use different datasets and metrics.

Every V2 animation reveals completed measurements. No clip is an optimizer trajectory,
and playback duration is not benchmark runtime. They use code-drawn shapes and text,
rather than redistributing product-image pixels. MP4: 1080-square H.264/yuv420p,
24fps. GIF: 640-square, looping; static 1080-square posters are also provided.

[V2 media provenance and file hashes](assets/animations/v2/manifest.json)
· [Full measured analysis](../experiments/v2_flash/analysis/REPORT.md)

Regenerate V2 with the project-local environment:

```powershell
.\scripts\uv.ps1 run --frozen --extra vision --extra media python scripts/build_animations_v2.py
.\scripts\uv.ps1 run --frozen --extra vision --extra media python scripts/build_publication_v2.py
```

<!-- V2.1 RELEASE ADDENDUM -->

## Version 2.1 addendum

Four 15-second clips extend the eight preserved V1/V2 explainers. These are reveals of completed measurements; playback is not an optimizer trajectory or wall-clock replay.

### 01 training boundaries

[![01 training boundaries](assets/animations/v2_1/v21_01_training_boundaries_poster.png)](assets/animations/v2_1/v21_01_training_boundaries.gif)

[GIF](assets/animations/v2_1/v21_01_training_boundaries.gif) · [MP4](../publishing/media/v2_1/v21_01_training_boundaries.mp4) · [SRT](../publishing/media/v2_1/v21_01_training_boundaries.srt) · [VTT](../publishing/media/v2_1/v21_01_training_boundaries.vtt)

### 02 equal candidates

[![02 equal candidates](assets/animations/v2_1/v21_02_equal_candidates_poster.png)](assets/animations/v2_1/v21_02_equal_candidates.gif)

[GIF](assets/animations/v2_1/v21_02_equal_candidates.gif) · [MP4](../publishing/media/v2_1/v21_02_equal_candidates.mp4) · [SRT](../publishing/media/v2_1/v21_02_equal_candidates.srt) · [VTT](../publishing/media/v2_1/v21_02_equal_candidates.vtt)

### 03 encoders

[![03 encoders](assets/animations/v2_1/v21_03_encoders_poster.png)](assets/animations/v2_1/v21_03_encoders.gif)

[GIF](assets/animations/v2_1/v21_03_encoders.gif) · [MP4](../publishing/media/v2_1/v21_03_encoders.mp4) · [SRT](../publishing/media/v2_1/v21_03_encoders.srt) · [VTT](../publishing/media/v2_1/v21_03_encoders.vtt)

### 04 latency ceilings

[![04 latency ceilings](assets/animations/v2_1/v21_04_latency_ceilings_poster.png)](assets/animations/v2_1/v21_04_latency_ceilings.gif)

[GIF](assets/animations/v2_1/v21_04_latency_ceilings.gif) · [MP4](../publishing/media/v2_1/v21_04_latency_ceilings.mp4) · [SRT](../publishing/media/v2_1/v21_04_latency_ceilings.srt) · [VTT](../publishing/media/v2_1/v21_04_latency_ceilings.vtt)

[V2.1: 60-second video](../publishing/media/v2_1/study_explainer_v21.mp4) · [All versions: 168-second video](../publishing/media/study_explainer_v1_v2_v21.mp4) · [Provenance](assets/animations/v2_1/manifest.json)

Render V2.1 with `scripts/build_animations_v21.py`, then combine exports with `scripts/combine_v21_media.py`, using the root uv environment with the media extra. Existing Medium/LinkedIn drafts have not been rewritten for this addendum.
