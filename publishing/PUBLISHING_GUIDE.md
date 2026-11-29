# Publish the project and article

The posting folders are in `dist/platforms/`. Each contains its own media copies, so you can use one folder without finding files in another.

| Destination | Folder | ZIP | Start with |
|---|---|---|---|
| GitHub | `dist/platforms/github/` | `dist/platforms/github.zip` | `README.md` |
| Medium | `dist/platforms/medium/` | `dist/platforms/medium.zip` | `MEDIUM_POST.md` and `MEDIA_INDEX.md` |
| LinkedIn | `dist/platforms/linkedin/` | `dist/platforms/linkedin.zip` | `LINKEDIN_POST.txt` and `MEDIA_INDEX.md` |

`dist/e-means-social-media.zip` contains all three folders together. The separate GitHub ZIP is also available as `dist/e-means-github.zip`. No content has been published to an external service.

## Choose the visuals

All 12 clips use the same pastel style, with mint for e-means and peach for Lloyd or Flash-KMeans. Titles explain the question; numbers show the measured result. Hardware specifications and interpretation details remain in the research documentation.

Each social folder includes:

- `media/v1/`: update rules, rare groups, image curation and general benchmark results.
- `media/v2/`: Flash training, precision controls, search trade-offs and revival controls.
- `media/v2_1/`: training boundaries, equal candidate budgets, encoder effects and latency ceilings.
- `media/combined/`: 52-second V1, 56-second V2, 60-second V2.1, 108-second V1+V2 and 168-second complete videos, with matching captions.
- `media/figures/`: the scientific figures used in the study.

MP4s are square 1080p H.264; GIFs are 640 pixels square. Each clip has a PNG poster and SRT/VTT captions. `MEDIA_INDEX.md` links the individual assets.

For LinkedIn, attach an MP4 and optionally its SRT captions, then paste the post. For Medium, upload the GIFs or figures at their places in the article; local Markdown paths do not upload files. GitHub's README embeds all 12 GIFs at their original repository paths.

## Current draft status

The existing Medium and LinkedIn drafts cover V1 and V2. Their wording is preserved pending the final editorial update for V2.1. All three versions' media are already included in the posting folders. The exported Medium copy uses local media links for preview; the canonical article remains unchanged.

`GITHUB_REPO_URL` and `MEDIUM_ARTICLE_URL` remain placeholders because those destinations have not been created. When they are available, add their HTTPS URLs to `publishing/links.json`:

```json
{
  "github_url": "",
  "medium_url": ""
}
```

Then rebuild the exports:

```powershell
.\scripts\uv.ps1 run --offline --no-sync python scripts/build_release.py
.\scripts\uv.ps1 run --offline --no-sync python scripts/verify_release.py
```

This inserts configured URLs into the platform copies and preserves the canonical post files. It refreshes documentation and ZIPs from completed evidence without rerunning the experiments. The larger per-query evidence archives remain in `dist/e-means-evidence.zip` as an optional GitHub release asset. Datasets, weights, environments and caches are excluded from the GitHub bundle.

## Regenerate the animations

Use the existing project-local uv environment with the vision and media extras:

```powershell
.\scripts\refresh-animation-copy-detached.ps1
```

For a hidden detached process, launch this wrapper with PowerShell `Start-Process -WindowStyle Hidden`. Progress and logs are in `.cache/media-copy-refresh/`. The refresh renders all three versions, combines videos, rebuilds posting folders and checks media hashes, unchanged post drafts and preserved measurements. V1's illustrative traces are regenerated; no benchmark campaign is rerun.

The [animation gallery](../docs/ANIMATIONS.md) holds provenance, dataset-image credits and interpretation notes. Earlier publication snapshots remain in `archives/`.
