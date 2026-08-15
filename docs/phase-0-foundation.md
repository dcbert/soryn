# Phase 0 — Foundation (as-built)

**Status**: Implemented in `src/soryn/`. **No new features in this phase.**  
This file is an audit against [00-product.md](00-product.md) and [03-insights-engine.md](03-insights-engine.md) so Phase 1–3 do not rediscover gaps.

---

## 1. Goal (what Phase 0 was for)

A package that can:

- Init NVML once, sample every visible GPU, shut down cleanly.
- Sample host CPU / RAM / disk without blocking the UI thread after prime.
- Produce an immutable `Snapshot`.
- Print it (`soryn --once`) and paint a first TUI.
- Survive missing NVML / missing metrics.

It succeeded. Live `--once` on a GeForce Blackwell workstation returns driver 610.57.04, CUDA 13.3, VRAM including reserved, PCIe Gen1 (max Gen5 x16) pipe 63.02 GB/s, and attributed PIDs.

---

## 2. Non-goals (respected)

GPM, DCGM, config file, themes, export, process kill, tokens/s, AMD.

---

## 3. Tree → responsibility

| Path | Role |
|------|------|
| `soryn/main.py` | CLI: `--interval`, `--once`, `--json`; pretty printer |
| `soryn/monitor.py` | Owns collectors; history deque; insight attach |
| `soryn/config.py` | Interval, history, v1 thresholds |
| `soryn/pcie.py` | Encoding tables, `kbps_to_gbps`, theoretical GB/s |
| `soryn/formatters.py` | Bytes, bars, sparklines, threshold names |
| `soryn/models/metrics.py` | Frozen Snapshot / GPUState / PCIeLink / Insight |
| `soryn/collectors/nvml_gpu.py` | NVML + process names |
| `soryn/collectors/system.py` | psutil |
| `soryn/collectors/insights.py` | **v1** rule engine |
| `soryn/app.py` + `screens/` + `widgets/` | Textual UI |

Tests: 41 passing (`tests/test_*`), including a headless Textual mount.

---

## 4. Feature verdicts

### Keep (correct and useful)

| Feature | E | U | Correctness | Notes |
|---------|---|---|-------------|-------|
| Immutable Snapshot + `to_dict` | High | High | High | Expand derived PCIe; don’t invent zeros |
| Worker-thread collect | High | High | High | Matches [04](04-architecture.md) |
| Per-metric NVML isolation | High | High | High | NotSupported swallowed |
| Memory-info v2 reserved | High | High | High | Confirmed ~400 MiB on 5080 |
| Theoretical PCIe from **max** gen/width | High | High | High | ASPM-safe; unit-tested |
| Current vs max label in `--once` | High | High | High | TUI must say the same words (Phase 1) |
| Throttle decode; `gpu_idle` ≠ throttling | High | High | High | |
| Process list + psutil names | High | High | High | Sentinel VRAM → None |
| System CPU prime + disk deltas | High | High | High | First disk sample unknown |
| `--once` / `--json` | High | High | High | Collector debugger |
| Help screen (offload paragraph) | Med | High | Med | Must update labels in Phase 1 |
| Unit tests for pcie/insights/fake NVML | High | High | High | v1 offload-on-first-sample test must change with v2 |

### Fix (directionally right — not this phase’s job except notes)

| Feature | Bug | Fix phase |
|---------|-----|-----------|
| `offload_tax` | `previous is None` counts as corroboration | Phase 1 hotfix + Phase 2 v2 |
| `transfer_bound` | Single 20 ms PCIe sample | Phase 2 |
| `mem_bandwidth_bound` copy | Always “raise batch”; implies decode as fact | Phase 1 copy / Phase 2 |
| `vram_headroom` copy | “batch or sequence length” | Phase 1 copy / Phase 2 |
| `idle` | Any PID (chrome) hides idle; also isn’t a “workload” | Phase 1 `compute_pids` |
| `gpu_imbalance` | Util-only | Phase 2 |
| Labels in TUI | “Util” not “GPU busy” | Phase 1 |
| GPM absent | SM/tensor/DRAM only via later DCGM in old SPEC | Phase 2 GPM |
| Desktop PIDs | No dimming | Phase 1 |

### Reject / do not add retroactively to Phase 0

Enc/JPG/OFA, process kill, fake MFU, `perf` IMC, DCGM, C2C-as-PCIe.

---

## 5. Data model (as-built)

`GPUState` has classic NVML fields + `PCIeLink` + `processes` + `errors`.  
`PCIeLink.theoretical_gbps` uses `gen_max or gen_current` and `width_max or width_current`.  
`Insight` is `(severity, code, message, gpu_index)` — **no confidence, no hold count** (v2 adds these).

---

## 6. Insight v1 map

| Code | v2 fate | See |
|------|---------|-----|
| `nvml_unavailable` | Keep | [03](03-insights-engine.md) §3.1 |
| `no_gpus` | Keep | §3.2 |
| `idle` | Fix (`compute_pids`) | §3.3 |
| `mem_bandwidth_bound` | Fix copy + N | §3.8 |
| `transfer_bound` | Replace | §3.10 |
| `vram_critical` | Keep + N=2 | §3.6 |
| `offload_tax` | Replace | §3.7 |
| `thermal_throttle` | Keep | §3.4 |
| `power_throttle` | Keep | §3.5 |
| `vram_headroom` | Fix copy | §3.14 |
| `gpu_imbalance` | Replace | §3.12 |

Missing vs v2: `compute_bound`, `cpu_starved`, `link_downshift`.

---

## 7. Tests that lock Phase-0 correctness

Keep:

- `test_theoretical_uses_max_not_idle_downshift`
- PCIe gen4 x16 ≈ 31.5 GB/s
- Fake NVML two-GPU + optional metric drop
- System collector live collect
- App headless mount

Rewrite when v2 lands:

- `test_offload_tax_with_rising_ram` (still valid as a *true* case if it passes two snapshots — check: it uses prev RAM, so offload can fire on **first evaluate with a previous**. That is 2 samples, not 3, and does not require `pcie_sustained` over 3. Still too eager.)
- Any test that expects offload without 3 PCIe-busy samples

---

## 8. Acceptance (Phase 0 — already met)

- [x] `pip install -e ".[dev]"` · `soryn --once` · `pytest` green  
- [x] No GPU / NVML failure does not crash  
- [x] Theoretical PCIe ignores idle Gen1  
- [x] TUI starts (`run_test`)

Not met (by design, later phases): W1 insight honesty, GPM, v2 holds.

---

## 9. Open questions Phase 0 must not silently “fix”

- Does GPM work on GeForce Blackwell? **Probe in Phase 2.** Do not assume from architecture generation.
- Should chrome be hidden or dimmed? **Dim** (product lock).
- Kill processes? **No.**

---

## 10. Next

[phase-1-mvp-tui.md](phase-1-mvp-tui.md) — labels, density, two insight hotfixes. Not a rewrite.
