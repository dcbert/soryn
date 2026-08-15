# 02 — Metrics catalog

Every quantity Soryn may show. Adding a metric without a row here is a spec bug.

**Scoring**: Effectiveness = does it change tune-vs-buy? Utility = how often, for whom? Correctness = can we state it without lying?  
**Verdict**: `core` (overview) · `secondary` (detail / Phase 2) · `advanced` (Phase 3) · `reject`.

UI never says “util” alone. Labels are locked in [glossary.md](glossary.md).

---

## 1. Compute

### GPU busy %

| | |
|--|--|
| **UI label** | GPU busy |
| **Source** | `nvmlDeviceGetUtilizationRates.gpu` |
| **Units / window** | 0–100, driver sample period (typically ~1/6–1 s, not under our control) |
| **Floor** | All NVML devices |
| **Effectiveness** | High — “is anything running?” |
| **Utility** | High — every user, every glance |
| **Correctness** | Any kernel counts. Not SM activity, occupancy, or MFU. Desktop GL can lift this a few %. |
| **Phase** | 0 (exists) |
| **Verdict** | **core** |

### Memory controller %

| | |
|--|--|
| **UI label** | Mem-ctrl |
| **Source** | `nvmlDeviceGetUtilizationRates.memory` |
| **Units / window** | 0–100, same window as GPU busy |
| **Floor** | All NVML devices |
| **Effectiveness** | High — cheapest DRAM-vs-compute split |
| **Utility** | High for LLM decode; med otherwise |
| **Correctness** | Bandwidth time, **not** VRAM full. Prefer GPM DRAM when both exist (show both on detail). |
| **Phase** | 0 |
| **Verdict** | **core** |

### SM activity

| | |
|--|--|
| **UI label** | SM act |
| **Source** | GPM id 2; DCGM `DCGM_FI_PROF_SM_ACTIVE` |
| **Units / window** | 0–100, GPM interval (≥ 100 ms) |
| **Floor** | GPM: Hopper+ *if supported*. Else DCGM PROF. |
| **Effectiveness** | High — closer to useful compute than GPU busy |
| **Utility** | High when available; zero if probe fails |
| **Correctness** | Probe. First sample `None`. Do not backfill with GPU busy. |
| **Phase** | 2 (GPM) / 3 (DCGM fallback) |
| **Verdict** | **secondary** (promote to core on cards that have it) |

### SM occupancy

| | |
|--|--|
| **UI label** | Occupancy |
| **Source** | GPM id 3; DCGM `DCGM_FI_PROF_SM_OCCUPANCY` |
| **Effectiveness** | Med — launch/register diagnosis |
| **Utility** | Med — experts; confusing on overview |
| **Correctness** | Low occupancy is not always a bug (decode). |
| **Phase** | 2 detail |
| **Verdict** | **secondary** |

### Tensor / FP16 / FP32 / FP64 pipe

| | |
|--|--|
| **UI label** | Tensor, FP16, FP32, FP64 |
| **Source** | GPM 5–7, 9, 11–13; DCGM `PIPE_TENSOR/FP*` |
| **Effectiveness** | High for “are Tensor Cores alive?” during train/prefill |
| **Utility** | High on Hopper+ train; med on GeForce if GPM exists |
| **Correctness** | Pipe active ≠ MFU. Decode may be low tensor + high DRAM — that is expected. |
| **Phase** | 2 detail, sparkline on overview only if space |
| **Verdict** | **secondary** |

### SM / memory clocks vs max

| | |
|--|--|
| **UI label** | SM 742/3090 MHz · MEM … |
| **Source** | `GetClockInfo` / `GetMaxClockInfo` (`NVML_CLOCK_SM`, `MEM`) |
| **Effectiveness** | High when far from max **and** busy |
| **Utility** | High with throttle |
| **Correctness** | Idle clocks drop on purpose. Compare to max only when GPU busy > ~20% or power is high. |
| **Phase** | 0 |
| **Verdict** | **core** (compact on card) |

### Encoder / decoder / JPEG / OFA

| | |
|--|--|
| **Effectiveness** | Low for AI |
| **Utility** | Low (video) |
| **Correctness** | Fine APIs; wrong default surface |
| **Verdict** | **reject** as first-class. May appear on an “all sensors” debug line later. |

---

## 2. VRAM

### Used / total / free / reserved

| | |
|--|--|
| **UI label** | VRAM 1.4 / 15.9 GiB (9%) · reserved 430 MiB |
| **Source** | `GetMemoryInfo` ; prefer v2 (`nvmlMemory_v2`) for reserved |
| **Units** | Bytes; display binary GiB |
| **Effectiveness** | High — capacity / OOM / headroom |
| **Utility** | High |
| **Correctness** | Reserved ≠ offload. `%` is used/total, not (used+reserved)/total unless we document it — **use used/total**. |
| **Phase** | 0 (reserved wired via v2) |
| **Verdict** | **core** |

### Per-process VRAM

| | |
|--|--|
| **Source** | Compute / graphics / MPS running-process lists |
| **Effectiveness** | High — which job |
| **Utility** | High |
| **Correctness** | Unavailable sentinels → `—`. Graphics PIDs on GeForce are real but usually not the AI job. Dim, don’t drop, on overview. |
| **Phase** | 0 |
| **Verdict** | **core** |

### BAR1 used / total

| | |
|--|--|
| **Effectiveness** | Med — host mapping |
| **Utility** | Low on overview |
| **Correctness** | Easy to confuse with VRAM. Detail only. |
| **Phase** | 0 collected, 1+ detail |
| **Verdict** | **secondary** |

---

## 3. Interconnect

### PCIe current and max generation / width

| | |
|--|--|
| **UI label** | PCIe Gen1 x16 (max Gen5 x16) |
| **Source** | `GetCurrPcieLinkGeneration/Width`, `GetMaxPcieLinkGeneration/Width` |
| **Effectiveness** | High — slot vs idle downshift |
| **Utility** | High |
| **Correctness** | Current downshifts (ASPM). Max is device+**system**, not silicon-only. Do not use `GetGpuMaxPcieLinkGeneration` as the % denominator. |
| **Phase** | 0 |
| **Verdict** | **core** |

### Theoretical payload bandwidth

| | |
|--|--|
| **UI label** | pipe 63.02 GB/s |
| **Source** | Derived — see `soryn/pcie.py` tables |
| **Effectiveness** | High as denominator |
| **Utility** | High |
| **Correctness** | Unidirectional payload. Not memcpy reality. Gen unknown < 1 or width 0 → no %. |
| **Phase** | 0 |
| **Verdict** | **core** |

### NVML PCIe TX / RX

| | |
|--|--|
| **UI label** | TX / RX  … GB/s (… % of pipe) |
| **Source** | `GetPcieThroughput` TX=0 RX=1 |
| **Units / window** | KB/s over **~20 ms** → SI GB/s via `kbps * 1024 / 1e9` |
| **Effectiveness** | High for H2D/D2H and offload |
| **Utility** | High |
| **Correctness** | Spike ≠ sustained. Virtualization may fail. % uses **max** link. |
| **Phase** | 0 |
| **Verdict** | **core** |

### GPM PCIe TX / RX

| | |
|--|--|
| **Units** | **MiB/s** over GPM interval |
| **Effectiveness** | High for sustained |
| **Utility** | High when GPM exists |
| **Correctness** | Do not add to NVML KB/s. Prefer for insight “sustained” if present. |
| **Phase** | 2 |
| **Verdict** | **secondary** (feeds insights; may replace sparkline source) |

### PCIe replay counter

| | |
|--|--|
| **Effectiveness** | High if climbing (bad link) |
| **Utility** | Low (rare) |
| **Correctness** | Level is less useful than delta. Show delta on detail. |
| **Phase** | 0 collected |
| **Verdict** | **secondary** |

### NVLink TX / RX totals

| | |
|--|--|
| **Source** | GPM 60/61; DCGM PROF; older NVML link counters |
| **Effectiveness** | High on multi-GPU NVLink boxes |
| **Utility** | Zero on a single-GPU GeForce; high on DGX-class |
| **Correctness** | Hide the row if unsupported, don’t show 0. |
| **Phase** | 2 |
| **Verdict** | **secondary** |

### P2P / topology label

| | |
|--|--|
| **Source** | `nvmlDeviceGetP2PStatus` / topology queries |
| **Effectiveness** | High when two+ GPUs |
| **Utility** | High on multi-GPU; none on 1 GPU |
| **Correctness** | “NVLink / PCIe P2P / host-only”. Don’t infer from NVLink counters alone. |
| **Phase** | 2 |
| **Verdict** | **secondary** |

---

## 4. Power, thermal, reliability

### Power draw vs enforced limit

| | |
|--|--|
| **Source** | `GetPowerUsage` mW; `GetEnforcedPowerLimit` (fallback `GetPowerManagementLimit`) |
| **Effectiveness** | High with cap |
| **Utility** | High |
| **Correctness** | Draw/limit is headroom, not “efficiency”. |
| **Phase** | 0 |
| **Verdict** | **core** |

### Temperature + slowdown / shutdown thresholds

| | |
|--|--|
| **Source** | `GetTemperature(GPU)`; `GetTemperatureThreshold(SLOWDOWN/SHUTDOWN)` |
| **Effectiveness** | High near threshold |
| **Utility** | High |
| **Correctness** | Colour against slowdown, not against 100 °C. |
| **Phase** | 0 |
| **Verdict** | **core** |

### Clock throttle reasons

| | |
|--|--|
| **Source** | `GetCurrentClocksThrottleReasons` bitmask |
| **Effectiveness** | **Highest** — outranks software advice |
| **Utility** | High when set; `gpu_idle` is not a problem |
| **Correctness** | Treat `gpu_idle` as non-throttling (Phase 0 already). |
| **Phase** | 0 |
| **Verdict** | **core** |

### Fan %

| | |
|--|--|
| **Effectiveness** | Med |
| **Utility** | Med on air-cooled GeForce; N/A on many SXM |
| **Correctness** | NOT_SUPPORTED is common. `—` not 0. |
| **Phase** | 0 |
| **Verdict** | **secondary** |

### ECC / retired pages

| | |
|--|--|
| **Effectiveness** | High if incrementing |
| **Utility** | Datacenter; often off on GeForce |
| **Phase** | 3 |
| **Verdict** | **advanced** |

---

## 5. Host

### CPU overall + per-core + load

| | |
|--|--|
| **Source** | psutil |
| **Effectiveness** | High for `cpu_starved` |
| **Utility** | High |
| **Correctness** | Prime before first display. Load avg Unix-only. |
| **Phase** | 0 |
| **Verdict** | **core** (overall + load on strip; per-core on detail) |

### RAM used / total / available + swap

| | |
|--|--|
| **Effectiveness** | High for offload corroboration |
| **Utility** | High |
| **Correctness** | Available ≠ free. Rising used (delta ≥ 256 MiB/sample default) is the offload corroborator. |
| **Phase** | 0 |
| **Verdict** | **core** |

### Disk read / write B/s

| | |
|--|--|
| **Effectiveness** | High for data-loader / checkpoint |
| **Utility** | High on train; med on infer |
| **Correctness** | First interval 0 is unknown, not idle. |
| **Phase** | 0 |
| **Verdict** | **core** (strip) |

### Host DRAM bandwidth (perf IMC / STREAM)

| | |
|--|--|
| **Effectiveness** | Med in theory |
| **Utility** | Low (root, platform) |
| **Verdict** | **reject** v1–v3. Proxy with RAM + PCIe. |

---

## 6. Process context

### PID, name, kind, VRAM

Already core. Kind: compute / graphics / mps.

### Per-PID SM %

| | |
|--|--|
| **Source** | `GetProcessUtilization` / `GetProcessesUtilizationInfo` |
| **Effectiveness** | High when several compute PIDs share a card |
| **Utility** | High |
| **Correctness** | Windowed; zeros if timestamp wrong. Optional column. |
| **Phase** | 1–2 |
| **Verdict** | **secondary** → core when reliable |

### Command line / env / tree / signals

| | |
|--|--|
| **Utility** | High in nvitop; out of Soryn’s job |
| **Verdict** | **reject** v1–v3 (tree/signals). Command line may appear on process screen Phase 2 if cheap via psutil. |

---

## 7. Derived (not sensors)

| Name | Inputs | Verdict | Notes |
|------|--------|---------|-------|
| VRAM % | used/total | core | |
| Power % | draw/limit | secondary | |
| PCIe % | gbps / theoretical(max) | core | |
| Insights | see [03](03-insights-engine.md) | core (max 3 on overview) | |
| Sparkline series | history ring | secondary Phase 2 | |
| MFU | model FLOPs / peak | **reject** without hook | |
| Tokens/s, TTFT | app | **advanced** Phase 3 hook | |
| “You need a bigger GPU” | — | **reject** as a default derived | |

---

## 8. Overview surface (core only)

Must fit 80×24 for one GPU:

1. GPU busy bar + %  
2. VRAM bar + used/total + %  
3. Power / temp / throttle chip  
4. PCIe current (max) + TX/RX + %  
5. Top 3 processes (name, VRAM; desktop dimmed)  
6. ≤ 3 insights  

Everything else is detail, Phase 2 comparison, or rejected.

---

## 9. Related

[01-research.md](01-research.md) · [03-insights-engine.md](03-insights-engine.md) · [phase-1-mvp-tui.md](phase-1-mvp-tui.md)
