# V2 budget addendum: equal work and shared latency ceilings

The completed historical study in `results/` reevaluated 60 pairs of saved V2 centers, without training new ones. It used fresh product-identity queries and measured actual native FAISS candidate caps. Its frozen source snapshot and report remain unchanged.

## Reproduce independently

The current standalone interface downloads/validates SOP as needed, builds its own ResNet features, **fits its own centers**, and runs the budget comparison. No earlier V2 run or centroid cache is required.

```powershell
# Small synthetic integration test; no dataset/model download.
.\scripts\reproduce.ps1 -Experiment budget -Stage fixture -Detached

# Real SOP smoke; one seed, BF16, smaller k in each distribution.
.\scripts\reproduce.ps1 -Experiment budget -Stage all -Profile smoke -Detached

# All 60 paired search comparisons, with 120 independently fitted models.
.\scripts\reproduce.ps1 -Experiment budget -Stage all -Profile full -Detached
```

The new fitting budgets come from the **published validation-selected specifications** bundled in `reproduce/protocols/budget_selected.json`; current target attainment is checked again. The reproduction does not rerun the old budget-selection sweep and does not reuse historical timings. It records this distinction in its report.

`start-detached.ps1` forwards to the standalone full run. Original Python scripts remain for historical source inspection. New outputs go under `results/reproductions/`, preserving this folder's measured `results/`.

[Independent setup, data sizes and outputs](../../docs/REPRODUCING.md) · [Measured report](results/REPORT.md) · [Original protocol](PROTOCOL.md)
