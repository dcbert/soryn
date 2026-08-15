# AI Workload Monitor TUI — Research, Metrics & Design Specification

> **Historical.** This is the August 2026 research note that started the repo.
> Do **not** implement from this file. The implementation contracts live in
> [docs/README.md](README.md) (`00-product` through `phase-3-advanced`).

**Project name**: Soryn
**Project goal**: A professional, multi-GPU Text User Interface (TUI) that gives practitioners clear, actionable visibility into AI training and inference workloads — including GPU compute, VRAM, PCIe traffic, system RAM, and offloading behaviour — so they can quickly diagnose bottlenecks and decide whether to tune software or upgrade hardware.

**Status**: Research complete · Architecture defined · Phase 0 implemented
**Primary target**: NVIDIA GPUs (NVML) on Linux (Windows secondary)
**Stack**: Python + Textual + pynvml + psutil

---

## 1. Why This Exists

Existing tools (nvidia-smi, nvtop, nvitop, htop, etc.) are excellent but incomplete for AI practitioners:

- They rarely surface **PCIe throughput** next to VRAM pressure (the classic offloading signature).
- They do not explain *what the numbers mean* for training vs inference.
- Multi-GPU balance, interconnect saturation, and “room for larger batch / longer context” are left as mental arithmetic.
- Deeper signals (SM activity, memory-controller util, Tensor-pipe activity) are either missing or buried in heavy profilers.

This TUI aims to make the invisible visible in plain language while remaining lightweight and always-on.

---

## 2. Metrics That Actually Matter

### 2.1 GPU Compute & Efficiency (Must-have)

| Metric | Source | Why it matters |
|--------|--------|----------------|
| GPU Utilization % | `nvmlDeviceGetUtilizationRates` | Quick “is anything running?” signal. Incomplete alone. |
| Memory Controller / DRAM Activity % | NVML / DCGM | Distinguishes compute-bound vs memory-bandwidth-bound (very common in LLM decode). |
| SM Activity / Occupancy | DCGM (advanced) | Closer to real useful work than simple util %. |
| Tensor / Pipe Activity (FP16/32/64, Tensor Core) | DCGM | Directly related to MFU-style efficiency. |
| Current SM / Memory clocks vs max | NVML | Reveals throttling. |
| Clock throttle reasons | NVML | Power, thermal, hardware limits. |
| Power draw vs limit / TDP | NVML | Efficiency + headroom. |
| Temperature + thresholds | NVML | Thermal throttling is a silent killer. |

### 2.2 VRAM (Framebuffer)

- Used / Total / Free / Reserved (bytes)
- Per-process VRAM attribution
- BAR1 memory (host-mapped)
- **Interpretation rule**: VRAM > ~85–90 % + rising PCIe traffic → offloading is active or imminent.

### 2.3 Interconnects (High value for multi-GPU & offload)

| Metric | Source | Notes |
|--------|--------|-------|
| PCIe current & max generation / width | NVML | e.g. Gen4 x16, Gen5 x8 |
| PCIe TX / RX throughput (KB/s → GB/s) | `nvmlDeviceGetPcieThroughput` | Averaged over ~20 ms window. Critical for H2D/D2H and CPU offload. |
| PCIe replay counter | NVML | Link health. |
| Theoretical max bandwidth | Derived from gen × width | Show utilisation % of the pipe. |
| NVLink TX / RX (when present) | DCGM / advanced NVML | Multi-GPU communication bottleneck detector. |
| P2P status / topology | NVML | Which GPUs can talk directly. |

### 2.4 System Side

- **System RAM**: Used / Total / Available / Swap (psutil)
- **CPU**: Overall + per-core util, load averages
- **Disk I/O**: Read/Write bandwidth (dataset loading & checkpoints are frequent hidden killers)
- **System memory bandwidth** (advanced / optional): `perf` uncore IMC, STREAM, Intel MLC. In v1 use high RAM pressure + high PCIe as the practical proxy.

### 2.5 Processes & Context

- Running GPU processes: PID, name, VRAM used, (where available) SM util
- Simple attribution so the user knows *which* job is consuming the resources.

### 2.6 Derived Insights (the real product differentiator)

Lightweight rule engine that turns numbers into sentences:

- High GPU util + high memory-controller util → memory-bandwidth bound
- Low GPU util + high PCIe → transfer / data-loader bound
- High VRAM + sustained PCIe TX/RX + rising system RAM → significant offloading tax
- Multi-GPU util imbalance > 15–20 % → load or communication imbalance
- Power or thermal throttle active → cooling / power-limit issue
- VRAM headroom estimates (“you could likely increase batch size”)

---

## 3. Training vs Inference Nuances

**Training**
- Target sustained high GPU + SM util
- Watch multi-GPU balance and NVLink/PCIe communication overhead
- Data-loader wait time is a classic silent killer

**Inference (especially autoregressive LLM)**
- Often memory-bandwidth bound at low batch sizes
- KV-cache pressure is critical
- Offloading layers or KV to system RAM shows up as PCIe + system-RAM pressure

**Offloading signature** (most important diagnostic):
VRAM near full **and** sustained elevated PCIe TX/RX **and** rising system RAM usage.

---

## 4. Data Sources & Trade-offs

| Backend | Strengths | Limitations | Role in this project |
|---------|-----------|-------------|----------------------|
| **NVML / pynvml** | Lightweight, no daemon, excellent coverage of util, mem, power, temp, clocks, processes, **PCIe throughput**, link gen/width | No deep SM occupancy / Tensor activity by default | **Primary** collector |
| **DCGM** | SM active, DRAM active, Tensor pipe, detailed NVLink | Installation required, some overhead | Optional advanced mode |
| **psutil** | CPU, RAM, disk, network, processes | No GPU | System collector |
| `perf` / IMC / STREAM | Real system DRAM bandwidth | Privileges, platform-specific | Future / advanced |

**Decision**: Start pure NVML + psutil. Add DCGM as an optional backend later.

---

## 5. Existing Tools — Lessons

- **nvtop / nvitop**: Best-in-class multi-GPU TUIs with process lists. Prove the interaction model.
- **dgxtop, Ground Control, picomon**: Modern Textual / Rust examples of polished system + GPU dashboards.
- **nvidia-smi dmon**: Compact continuous output; useful as fallback or inspiration for dense layouts.

We combine the density of nvtop with explicit PCIe + offload awareness and plain-language insights.

---

## 6. Recommended Architecture

### Tech Stack
- **Language**: Python 3.10+
- **TUI framework**: Textual (reactive, CSS-like styling, excellent widgets, professional look)
- **GPU metrics**: `nvidia-ml-py` / `pynvml`
- **System metrics**: `psutil`
- **Data modelling**: dataclasses

### Package layout

The implementation lives under `src/soryn/` (project name **Soryn**).

```
soryn/
├── pyproject.toml
├── README.md
├── src/
│   └── soryn/
│       ├── __init__.py
│       ├── main.py
│       ├── app.py
│       ├── collectors/
│       ├── models/
│       ├── widgets/
│       └── screens/
└── tests/
```

### Data Flow
1. Background workers collect metrics at configurable interval (default 1 s).
2. Immutable `Snapshot` objects are produced.
3. Short ring-buffer history is kept for sparklines.
4. Reactive Textual widgets update from the latest snapshot.
5. Insights engine runs lightweight heuristics on every snapshot.

---

## 7. Implementation Roadmap

### Phase 0 — Foundation (this tree)
- Project skeleton + packaging
- Robust NVML collector (enumerate, util, memory, power, temp, clocks, PCIe gen/width + throughput, processes)
- System collector (psutil)
- Clean dataclasses + error handling (no GPU, permissions, etc.)
- Insight rule engine
- Minimal runnable TUI so collectors can be seen live

### Phase 1 — Minimal Viable TUI
- Textual App with Overview layout
- GPU cards with progress bars and key numbers
- Live PCIe throughput
- Basic process table
- Non-blocking 1 s refresh

### Phase 2 — Professional Polish
- Colour thresholds (green / yellow / red)
- Sparklines / short history
- Multi-GPU comparison view
- Insights panel with rules (offload detection, imbalance, thermal/power, bandwidth-bound)
- Keyboard navigation + help screen
- Theoretical PCIe bandwidth calculation

### Phase 3 — Advanced
- Optional DCGM backend (SM / Tensor / DRAM activity)
- Better system-memory-bandwidth approximation
- Configuration file, themes, export/logging
- Packaging and documentation

---

## 8. Design Principles

1. **Actionable over exhaustive** — every number should help the user decide “tune or upgrade”.
2. **Lightweight** — collection must not disturb the workload being observed.
3. **Graceful degradation** — missing metrics or missing DCGM must not crash the UI.
4. **Explainability** — tooltips / help panel that speak the language of training & inference.
5. **Multi-GPU first-class** — never treat the second GPU as an afterthought.
6. **Professional aesthetics** — dark theme, clear hierarchy, consistent spacing, readable at a glance.

---

## 9. Key Technical Notes

- Call `nvmlInit()` once at start; always pair with clean shutdown.
- PCIe throughput from NVML is already in KB/s (20 ms average). Convert and show both absolute GB/s and % of theoretical max.
- Theoretical PCIe bandwidth is calculated from generation + width (standard encoding tables).
- Keep the UI thread free; all I/O and NVML calls live in workers.
- Design collectors so the same code can later feed Prometheus / a web dashboard if desired.

---

## 10. Open Questions / Future Extensions

- AMD (ROCm) and Intel GPU backends
- Apple Silicon (Metal) support
- Application-level hooks (PyTorch / vLLM metrics) for true tokens/s and MFU
- Multi-node / InfiniBand visibility
- Persistent historical logging and simple trend analysis

---

*Document generated from research on NVML, DCGM, AI workload bottlenecks, PCIe offloading behaviour, and existing professional GPU TUIs (August 2026).*
