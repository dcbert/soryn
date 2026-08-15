# Soryn documentation

Implementation contracts for Soryn — a single-node, NVIDIA-first TUI that answers:

> **What is the GPU waiting on — and should I tune software or upgrade hardware?**

`SPEC.md` is the original research note that started the project. It is **historical**. Do not implement from it. Implement from the files below.

## Reading order

| Order | File | Purpose |
|------:|------|---------|
| 1 | [00-product.md](00-product.md) | Users, jobs, non-goals, north-star walkthroughs |
| 2 | [glossary.md](glossary.md) | Locked vocabulary (GPU busy ≠ SM activity ≠ MFU) |
| 3 | [01-research.md](01-research.md) | Competitive analysis + metric science + LLM signatures |
| 4 | [02-metrics-catalog.md](02-metrics-catalog.md) | Every metric: source, units, caveat, verdict, phase |
| 5 | [03-insights-engine.md](03-insights-engine.md) | Every rule as a state machine (windows, FP/FN, copy) |
| 6 | [04-architecture.md](04-architecture.md) | Collectors, GPM sampling, UI thread, budgets |
| 7 | [phase-0-foundation.md](phase-0-foundation.md) | As-built audit. No new features. |
| 8 | [phase-1-mvp-tui.md](phase-1-mvp-tui.md) | Presentation honesty and density |
| 9 | [phase-2-diagnosis.md](phase-2-diagnosis.md) | GPM + insight v2 + comparison (the product leap) |
| 10 | [phase-3-advanced.md](phase-3-advanced.md) | Optional DCGM, config, export, app hooks |

## Status

| Layer | Status |
|-------|--------|
| Phase 0–3 code | Implemented in `src/soryn/` (0.1.0 alpha) |
| These specs | Written August 2026; still the contract for later changes |

## Rules for later implementers

1. If a feature is **Reject** in the catalog or a phase file, do not add it “because nvitop has it”.
2. If GPM or DCGM is missing, show `—`. Never invent `0`.
3. Never label `nvmlDeviceGetUtilizationRates.gpu` as SM activity, occupancy, or MFU.
4. Never fire offload / transfer insights on a single 20 ms PCIe sample.
5. Throttle insights outrank software advice. Never recommend a bigger GPU while a thermal or power bit is set.
6. Tokens/s and MFU require an application hook. They are not derived from util %.
