# 00 — Product

Soryn is an always-on terminal UI for **one machine** with one or more NVIDIA GPUs. It exists so an AI practitioner can diagnose a live training or inference workload without opening Nsight, without installing DCGM, and without doing mental arithmetic across `nvidia-smi`, `htop`, and a feel for PCIe.

The only question the default screen must answer:

> **What is the GPU waiting on — and should I tune software or upgrade hardware?**

If a number does not help that decision, it is secondary or rejected. See [02-metrics-catalog.md](02-metrics-catalog.md).

---

## 1. Who this is for

### Primary — workstation / small-lab practitioner

- 1–2 consumer or pro GPUs (for example a 16 GB GeForce on PCIe Gen5, with a desktop compositor and browser sharing the card).
- Runs local LLMs (llama.cpp, vLLM, Ollama, exllama), LoRA / small full-finetunes, and compile/inference experiments.
- Pain: existing TUIs show “GPU 40%” and leave them to guess *waiting on what*. Desktop PIDs (chrome, Hyprland, kitty) pollute process lists.

### Secondary — multi-GPU training box

- 2–8 datacenter or pro GPUs, possibly NVLink.
- Pain: one rank lagging, collectives saturating the wrong link, data-loader hiding behind “the GPUs are only at 60%”.

### Not a user (v1–v3)

- Cluster operators who want Prometheus + Grafana + DCGM Exporter. Point them at DCGM; Soryn may later *emit* a textfile, it will not replace the fleet stack.
- Kernel authors who need Nsight Systems / Compute.
- People whose question is “kill that PID”. nvitop already does this well; we do not take on process-control risk.

---

## 2. Jobs to be done

| # | Job | Time budget | Success |
|---|-----|-------------|---------|
| 1 | Is anything using the GPU? | < 1 s glance | Busy % + process names, no decoder soup |
| 2 | Why is this run slow? | < 2 s | One of: compute / DRAM / transfer / offload / CPU / thermal |
| 3 | Am I offloading? | < 3 s of live samples | Conjunction of VRAM + sustained PCIe + host RAM, not a single spike |
| 4 | Tune or buy? | same glance | Insight copy names a software knob *or* a hardware ceiling, never both when throttle is active |
| 5 | Which PID? | < 2 s | VRAM (+ SM% when available), desktop PIDs dimmed |

---

## 3. In scope / out of scope

### In scope

- Linux first. Windows uses the same stack (best-effort; CI is Linux).
- NVIDIA via NVML. Optional NVML GPM (Hopper+ **if the device supports it**). Optional DCGM later.
- Host CPU, RAM, disk via psutil (the GPU’s waiting room).
- Multi-GPU as a first-class grid, not “GPU 0 plus an afterthought”.
- Plain-language insights with **confidence** and **sample windows**.
- Always-on. Observer tax ≪ 1% of one SM on the default path.

### Out of scope (explicit)

| Item | Why it is out |
|------|----------------|
| AMD, Intel, Apple Silicon | Different APIs, different lies. Do not dilute v1–v3. |
| Multi-node, InfiniBand, K8s dashboards | Different product. |
| Nsight-class kernel traces | Not always-on; different tax. |
| Tokens/s, TTFT, MFU without app hooks | **Cannot** be computed from NVML. Inventing them would destroy trust. |
| Process kill / nice / env-tree | nvitop’s job; safety and scope. |
| Always-on DCGM profiling | 1–5% tax, daemon, mutual-exclusion field groups. |
| “You need a bigger GPU” as the default insight | Usually wrong. The GPU is often waiting. |
| Encoder / JPEG / OFA as first-class AI metrics | Desktop video noise on GeForce. |

---

## 4. North-star walkthroughs

These are acceptance tests for the *product*, not just the collectors. Every phase that claims “done” must still pass the ones in its scope.

### W1 — Idle desktop

**Setup**: compositor + chrome + kitty, no CUDA training/inference.

**Must**: GPU busy low; PCIe may show Gen1/Gen2 (ASPM). Process table lists chrome/Hyprland but they are dimmed. Insights: idle or nothing. **Must not**: offload, transfer-bound, or “increase batch”.

### W2 — LLM decode, model fits

**Setup**: small-batch autoregressive generate, weights + KV in VRAM.

**Must**: high mem-ctrl / DRAM (if GPM), moderate-to-high GPU busy, PCIe quiet after load. Insight language: *looks memory-bandwidth bound (typical of decode at small batch)* — **not** “GPU is 90% so you are fine”, **not** “this is decode” as a fact.

### W3 — CPU / disk offload

**Setup**: llama.cpp or vLLM with layers or KV on host.

**Must**: VRAM high **and** PCIe elevated for ≥ 3 samples **and** host RAM rising or already tight. Insight: offload tax. Advice: shrink context/batch or add VRAM. **Must not**: fire on the first 20 ms sample after launch.

### W4 — DataLoader-bound training

**Setup**: training with too few workers / slow storage.

**Must**: GPU busy low, PCIe and/or disk high, CPU maybe high. Insight: transfer / data-loader. Advice: workers, `pin_memory`, local SSD. **Must not**: “buy a faster GPU”.

### W5 — Thermal or power cap

**Setup**: throttle bits set, or clocks well below max at high power.

**Must**: thermal/power insight is **first**. No batch-size or “buy FLOPS” advice on the same screen.

### W6 — Multi-GPU imbalance (Phase 2+)

**Setup**: two ranks, one starved.

**Must**: show both cards; imbalance only if process sets overlap **or** VRAM/power also diverge. Advice names split / collectives / topology, not “GPU 1 is broken”.

---

## 5. What “best in this scope” means

nvitop and nvtop are excellent **device** monitors. Soryn wins only if it is a better **workload doctor**:

1. **Composition** — GPU + VRAM + PCIe + host RAM + disk on one surface.
2. **Honesty** — labels match physics (see [glossary.md](glossary.md)).
3. **Patience** — sustained signals, not 20 ms spikes.
4. **Action** — every default number maps to tune-or-buy.
5. **Degradation** — no GPM, no DCGM, no GPU: the UI stays up and says so.

Density should feel like nvtop. Sentences should feel like a staff engineer on Slack. Colours are secondary to labels.

---

## 6. Success criteria (product-level)

- A new user on an 80×24 SSH session can complete jobs 1–4 without reading help.
- W1 never false-positives offload on an idle desktop.
- `--once` and the TUI use the same words for the same quantities.
- Adding a metric requires a catalog row with Effectiveness / Utility / Correctness. Low+Low and not required by a walkthrough → do not ship.

---

## 7. Related docs

- Vocabulary: [glossary.md](glossary.md)
- Why these calls: [01-research.md](01-research.md)
- What to draw: [02-metrics-catalog.md](02-metrics-catalog.md)
- What to say: [03-insights-engine.md](03-insights-engine.md)
