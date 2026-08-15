# Soryn

[![CI](https://github.com/dcbert/soryn/actions/workflows/ci.yml/badge.svg)](https://github.com/dcbert/soryn/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A single-node TUI that answers one question for AI training and inference:

> **What is the GPU waiting on — tune software, or upgrade hardware?**

Soryn puts **GPU busy**, **VRAM**, and **PCIe throughput** on the same card, then turns sustained signals into plain-language insights (offload tax, data-loader wait, memory-bandwidth bound, thermal/power cap). It is always-on and designed not to disturb the workload it watches.

`nvidia-smi`, nvtop, and nvitop remain excellent *device* monitors. Soryn is a *workload doctor* on the same NVML sensors.

![Soryn overview — GPU busy, VRAM, PCIe, and a latched insight](docs/images/overview.svg)

| | |
|---|---|
| **Primary** | NVIDIA GPUs on Linux (NVML) |
| **Secondary** | Windows (same stack, best-effort; CI is Linux) |
| **Requires** | Python 3.10+, NVIDIA driver |
| **Status** | 0.1.0 alpha — useful, still sharpening |

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

No GPU? Soryn still starts and says NVML is missing. It does not parse `nvidia-smi` text.

## Run

```bash
soryn                     # live TUI
soryn --once              # snapshot on stdout (two ticks so GPM can fill)
soryn --once --json
soryn --interval 0.5
soryn --log soryn.jsonl
soryn --report                 # reprint the latest insight journal
soryn --insight-log ./run      # write this session under ./run
soryn --no-insight-log
soryn --prom-file /tmp/soryn.prom
soryn --vllm-url http://127.0.0.1:8000
```

| Key | Action |
|-----|--------|
| `q` | Quit |
| `1` | Overview |
| `2` | Processes |
| `a` | All PIDs (process view; default is CUDA compute) |
| `d` | Per-GPU detail |
| `[` `]` | Previous / next GPU |
| `?` | What the numbers mean |

![Process view — CUDA jobs first; desktop PIDs stay visible but dimmed](docs/images/processes.svg)

Optional config: `$SORYN_CONFIG` or `~/.config/soryn/config.toml` (see [config.example.toml](config.example.toml)). Unknown keys are ignored. CLI overrides the file.

## What a snapshot looks like

```
Soryn snapshot  …  host=lab  driver=610.57  CUDA=13.3  GPUs=1  gpm=yes

SYSTEM  CPU 8%  RAM 6.5 GiB/31.2 GiB (21%)  disk R … /s  W …

GPU 0  NVIDIA GeForce RTX 5080
  GPU busy  20%  Mem-ctrl  28%  VRAM  702 MiB / 15.9 GiB (4%)  reserved 431 MiB
  power 39 / 360 W  temp 51°C
  PCIe  Gen2 x16  (max Gen5 x16)  pipe 63.02 GB/s  TX …  RX …
  GPM  SM act …  DRAM …  Tensor …  PCIe … MiB/s

INSIGHTS
  - No active CUDA workload detected.
```

**GPU busy** is “any kernel this sample window”, not SM activity, occupancy, or MFU. **PCIe %** is of the *max negotiated* link — current gen often downshifts to Gen1/2 when idle (ASPM). **Reserved VRAM** is not CPU offload. Offload needs VRAM pressure **and** sustained PCIe **and** rising or tight host RAM, for several samples.

## What is collected

- **NVML** — GPU busy, memory-controller activity, VRAM (used / free / reserved), BAR1, power, temp, clocks, throttle reasons, PCIe gen/width + TX/RX, processes (VRAM + SM% when available)
- **GPM** (Hopper+ *if the device supports it*; probed at runtime) — SM activity, occupancy, Tensor, DRAM, interval PCIe / NVLink
- **psutil** — CPU, load, RAM, swap, disk rates
- **Insights** — offload, transfer/data-loader, CPU-starved serve, compute vs bandwidth, multi-GPU imbalance, link downshift while busy, thermal/power
- **Optional** — JSONL / Prometheus textfile; vLLM `/metrics` (tokens/s only from that scrape, never from GPU busy)
- **Insight journal** (TUI, on by default) — one episode per latched diagnosis under `~/.local/share/soryn/insights/`. `soryn --report` reprints the latest, ranked by time so you can decide what to tune.

DCGM (`--dcgm`) is an **injected adapter** in 0.1, not a wrap of official `dcgm_agent`. Omit it unless you are extending the collector.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check src tests scripts
soryn --once
```

See [CONTRIBUTING.md](CONTRIBUTING.md). Security reports: [SECURITY.md](SECURITY.md).

Design contracts (metrics, insights, phases) live in [docs/README.md](docs/README.md). [docs/SPEC.md](docs/SPEC.md) is the original research note and is historical.

## Design principles

1. Actionable over exhaustive — every default number should help “tune or upgrade”.
2. Lightweight — collection must not disturb the workload.
3. Graceful degradation — missing GPU, GPM, or permission must not crash the UI.
4. Honest labels — GPU busy ≠ SM activity ≠ MFU.
5. Multi-GPU is first-class.
6. Throttle insights outrank software advice.

## License

MIT. See [LICENSE](LICENSE).
