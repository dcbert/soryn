# Changelog

## 0.1.0 — 2026-08-15

First public alpha.

- NVML + psutil collectors, immutable snapshots, worker-thread TUI
- PCIe throughput next to VRAM, theoretical % from the **max** negotiated link
- Insight engine v2 (sample holds, offload / transfer / starve / imbalance / throttle)
- NVML GPM when the device supports it (no DCGM daemon)
- Optional JSONL / Prometheus export and vLLM `/metrics` hook
- DCGM is an injected-adapter hook only; official bindings are not wrapped yet
