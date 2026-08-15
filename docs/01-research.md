# 01 — Research

Evidence behind the product lock, the catalog, and the insight engine. Phase files link here; they do not re-litigate physics.

Primary sources (retrieved August 2026):

- [NVML Device Queries](https://docs.nvidia.com/deploy/nvml-api/group__nvmlDeviceQueries.html) (API guide dated 26 May 2026)
- [NVML GPM enums](https://docs.nvidia.com/deploy/nvml-api/group__nvmlGpmEnums.html) and [GPM functions](https://docs.nvidia.com/deploy/nvml-api/group__nvmlGpmFunctions.html)
- `nvidia-smi dmon --help` GPM metric list; Lei Mao, *NVIDIA NVML GPU Statistics*, 25 Dec 2025
- [DCGM field identifiers](https://docs.nvidia.com/datacenter/dcgm/latest/dcgm-api/dcgm-api-field-ids.html) and [profiling module](https://docs.nvidia.com/datacenter/dcgm/latest/learn/modules/profiling.html)
- nvitop (XuehaiPan), nvtop, gpustat, dgxtop feature sets
- LLM serving literature: prefill vs decode, KV-cache growth, host–GPU copies as TTFT tax, memory wall

Live calibration used a GeForce Blackwell workstation (RTX 5080 class): driver **610.57.04**, CUDA **13.3**, PCIe **max Gen5 x16**, idle current **Gen1/Gen2**, VRAM **~15.9 GiB**.

---

## 1. Why existing tools are incomplete *for this job*

They are not bad. They optimize a different job: **show device state**. Soryn’s job is **name the wait**.

| Tool | What it owns | What it leaves as homework |
|------|----------------|----------------------------|
| `nvidia-smi` / `dmon` | Ground-truth NVML, optional GPM columns | No host composition, no history, no sentences |
| **nvtop** | Density, graphs, multi-vendor | No AI reading; PCIe not first-class |
| **nvitop** | Process tree, env, signals, per-PID SM | Still a device monitor; kill is a feature we will not copy in v1 |
| **gpustat** | One-line scripts | No diagnosis |
| **DCGM / exporter** | PROF, MIG, fleet | Daemon, profiling tax, not a laptop TUI |
| **Nsight** | Kernel truth | Not always-on |
| **dgxtop / picomon** | Polished sysmon UX | Narrow hardware or generic host |

**Do not copy** from nvitop: process kill, env dumping, being a prettier `nvidia-smi`.  
**Do steal**: per-PID SM when the API works; TTL-style cache discipline; never parse `nvidia-smi` text.

---

## 2. Metric science

### 2.1 GPU busy % is not useful work

`nvmlUtilization_t.gpu` is documented as: percent of the sample period during which **one or more kernels were executing**.

Implications:

- A badly occupancy-bound kernel that burns the clock reports ~100%.
- A decode step that is DRAM-bound also reports high busy if a kernel is resident.
- A GPU waiting on the CPU reports ~0% even if the *job* is “running”.
- **MFU cannot be inferred.** Peak FLOPs need a model graph and a peak table.

Soryn label: **GPU busy %**.

### 2.2 Memory controller % is not VRAM fullness

`.memory` is the fraction of time the **memory controller** was active. It is the cheapest proxy for “DRAM-bound vs compute-bound” on pre-GPM hardware.

- High busy + high mem-ctrl → likely bandwidth-bound (classic small-batch decode).
- High VRAM % + low mem-ctrl → capacity pressure without bandwidth saturation (idle loaded model).
- Never substitute mem-ctrl for used/total bytes.

GPM **DRAM activity** (id 10) and DCGM `DCGM_FI_PROF_DRAM_ACTIVE` are the same idea with a cleaner definition (“cycles the device memory interface is active”). Prefer them when present.

### 2.3 PCIe: three different numbers people mix up

| Source | Window | Unit | Use |
|--------|--------|------|-----|
| `nvmlDeviceGetPcieThroughput` | ~20 ms byte counter, 1 KB granularity | KB/s | Instant “is the bus moving” |
| GPM 20 / 21 | Interval between the two GPM samples (≥ 100 ms) | **MiB/s** | Sustained pipe |
| Derived theoretical | max gen × max width × encoding table | GB/s (SI, payload) | Denominator for % |

Observed on a GeForce Blackwell card at idle: **current Gen1 or Gen2**, **max Gen5 x16**. Using current gen as the denominator would make a 1 GB/s blip look like 25–50% “saturation”. Phase 0 already uses **max device+slot** for theoretical % — keep that.

ASPM downshift while **busy** (GPU busy high, gen still << max) is a different bug: bad slot, bifurcation, or a cable. That is insight `link_downshift` (Phase 2), not the idle case.

Real H2D memcpy typically lands around **70–85%** of payload ceiling (protocol, IOMMU, BAR, pinned-memory quality). Treat 15% of ceiling as “busy enough to notice”, not “the pipe is full”. Require duration.

`GetPcieThroughput` is **not supported in some virtualization** setups. Degrade.

### 2.4 VRAM accounting

Memory-info v1: `used`, `free`, `total`.  
Memory-info v2 (`nvmlMemory_v2` / `GetMemoryInfo(handle, version)`): adds **reserved**.

On that card, v2 reported ~400 MiB reserved while used/free still summed with it. Reserved is **not** offload.

Per-process `usedGpuMemory` can be `0xFFFFFFFFFFFFFFFF` (not available). Treat as `None`, never as 16 EiB.

BAR1 on that card tracked roughly the framebuffer aperture (~16 GiB total). Useful for “is the CPU mapping a lot of GPU memory”, not for offload detection.

### 2.5 GPM — the Phase-0 miss

`nvmlGpmSampleAlloc` / `SampleGet` / `MetricsGet` / `SampleFree`.

Official floor: **Hopper or newer, fully supported devices**. Ada and Ampere stay on classic NVML. **GeForce Blackwell (RTX 50) is unconfirmed.** The collector must probe and store `gpm_available: bool`. If `SampleGet` returns NOT_SUPPORTED, never retry every tick (backoff / once-per-process).

Required method: keep a **rolling pair** of samples per GPU on the collector thread. Each `collect()` takes one new sample and computes metrics against the previous. Interval default 1 s ≫ 100 ms. **Forbidden**: `sleep(100)` inside `collect()` on any thread that can delay the UI worker’s exclusive slot beyond the poll budget.

First tick: all GPM fields `None`. UI: `—`.

GPM IDs Soryn cares about (from `nvidia-smi dmon --help` / `nvmlGpmMetricId_t`):

| ID | dmon name | Role |
|----|-----------|------|
| 2 | smutil | SM activity |
| 3 | smoccu | Occupancy |
| 5 | tenact | Tensor pipe |
| 6–7, 9 | dfmact, hmmact, immact | Tensor flavors |
| 10 | dramac | DRAM activity |
| 11–13 | fp64/32/16 | Precision mix |
| 20–21 | pcitx/pcirx | Sustained PCIe (MiB/s) |
| 60–61 | nvlrx/nvltx | NVLink totals |

Ids 1 (graphics), 30–50 (NVDEC/NVJPG/OFA), 166–169 (NVENC) are **reject** as AI first-class. Optional detail-only if a user is debugging video, not default.

C2C metrics (100–159) and host-memory cache hit/miss (160–165) matter on Grace. Phase 3+ if we ever detect that platform. Do not interpret C2C as PCIe offload.

### 2.6 DCGM

Strengths GPM does not fully replace: MIG instances, NVSwitch, ECC storms, health watches, coordinated field groups, `dcgmi dmon` in the datacenter image.

Profiling fields (`DCGM_FI_PROF_*`) cannot all be collected together; the profiling module documents mutual exclusion. Watching them has a documented overhead on the order of **1–5%** if enabled carelessly (exporter blogs; treat as “not free”).

Soryn policy: DCGM is **opt-in** (`--dcgm`). Default path never starts `nv-hostengine` for the user. If the daemon is already up, Phase 3 may attach.

### 2.7 Per-process SM

`nvmlDeviceGetProcessUtilization` / `nvmlDeviceGetProcessesUtilizationInfo` return windowed SM/mem/enc/dec per PID. nvitop uses this. The window depends on `lastSeenTimeStamp`; a wrong timestamp yields zeros.

Phase 1/2: add SM% when the call works. Do not block the card sample if it fails.

### 2.8 Host side

psutil CPU must be primed (`interval=None` once in `start()`). Disk rates are deltas; first post-start sample may be 0 — do not call that “no disk”. Load average is Unix-only.

System DRAM bandwidth via `perf` uncore / Intel MLC needs privileges and is platform-specific. **Rejected** for v1–v3. Proxy: high host RAM + sustained PCIe.

---

## 3. Workload signatures (training and inference)

LLM inference is a **pipeline**. Low GPU busy usually means the GPU is **waiting**.

| Signature | NVML/GPM picture | Tune | Buy |
|-----------|------------------|------|-----|
| **Decode, in-VRAM** | High mem-ctrl/DRAM, busy mid-high, tensor modest, PCIe quiet, VRAM climbing with context | Batch, paged KV, quant, prefix cache | VRAM or memory bandwidth (HBM vs GDDR), not FLOPS |
| **Prefill** | High SM/tensor, high power, short | Packing, chunked prefill | FLOPS |
| **Offload** | VRAM ≥ ~85% **and** PCIe high **≥ 3 samples** **and** host RAM rising or tight | Fewer offload layers, smaller ctx/batch | VRAM or C2C (Grace), not a “faster” GPU |
| **Data-loader** | Low busy, high PCIe, high disk and/or CPU | Workers, `pin_memory`, local SSD, fewer H2D copies | Storage / CPU |
| **CPU-starved serve** | Low busy, **low** PCIe, high CPU, RAM stable | Tokenization, batcher, less Python per token | CPU cores |
| **Collective stall** | One GPU 99%, others idle, or all mid with high NVLink | Overlap comms, better split | NVLink vs PCIe P2P topology |
| **Thermal/power** | Throttle bits, clocks off the max | Cooling, raise limit | Cooler / PSU |

**Prefill vs decode cannot be proven from NVML.** Copy must use *looks like*. Tokens/s and MFU stay behind optional app hooks (Phase 3).

Host–GPU copies are a documented TTFT killer (weight load, KV fetch). A 32B weight move on PCIe 5 is seconds, not milliseconds. That is why PCIe sits next to VRAM on the default card.

---

## 4. Capability matrix

| Metric | Classic NVML | GPM | DCGM | psutil | Derived |
|--------|:------------:|:---:|:----:|:------:|:-------:|
| GPU busy % | ✓ | (id 1 graphics ≠ this) | ✓ | | |
| SM activity / occupancy | | ✓ | PROF | | |
| Tensor / FP pipes | | ✓ | PROF | | |
| Mem-ctrl % | ✓ | | copy util | | |
| DRAM activity | | ✓ | PROF | | |
| VRAM used/free/reserved | ✓ v2 | | ✓ | | % |
| BAR1 | ✓ | | ✓ | | |
| Processes + VRAM | ✓ | | | name | |
| Per-PID SM | ✓ util info | | | | |
| Power / temp / clocks / throttle | ✓ | | ✓ | | |
| PCIe gen/width | ✓ | | ✓ | | theoretical GB/s |
| PCIe TX/RX | ✓ 20 ms | ✓ MiB/s | PROF | | % of max |
| NVLink TX/RX | limited counters | ✓ totals | PROF + per-link | | |
| P2P / topology | ✓ | | ✓ | | label |
| CPU / RAM / disk | | | | ✓ | rates |
| Insights | | | | | ✓ |

---

## 5. Competitive decisions (keep / steal / refuse)

| Decision | Verdict | Why |
|----------|---------|-----|
| PCIe next to VRAM on the default card | **Keep / own** | Offload signature; nobody makes this the headline |
| Plain-language insights | **Own** | nvitop will not say “you are paying an offload tax” |
| GPM without DCGM | **Steal from dmon, Phase 2** | SM/tensor/DRAM on Hopper+ with no daemon |
| Per-PID SM % | **Steal from nvitop** | Attribution |
| Process kill | **Refuse v1–v3** | Safety, scope |
| Multi-vendor (AMD/Intel) | **Refuse v1–v3** | Dilutes correctness |
| Always-on DCGM PROF | **Refuse** | Tax + field groups |
| Fake MFU / tokens/s | **Refuse** | Trust |
| Enc/JPG/OFA on overview | **Refuse** | Desktop noise |
| `perf` IMC bandwidth | **Refuse v1–v3** | Privileges |
| Theoretical PCIe from **max** link | **Keep (Phase 0)** | ASPM-safe; confirmed on GeForce Blackwell |

---

## 6. Implications for the phase split

The original SPEC parked SM/tensor/DRAM in Phase 3 “because DCGM”. That is outdated.

| Need | Phase |
|------|-------|
| Honest labels, density, no false offload on idle desktop | **1** |
| GPM probe + insight v2 (windows, hysteresis, new rules) + comparison | **2** |
| DCGM, MIG, config, export, optional app hooks | **3** |

---

## 7. Related

[02-metrics-catalog.md](02-metrics-catalog.md) · [03-insights-engine.md](03-insights-engine.md) · [glossary.md](glossary.md)
