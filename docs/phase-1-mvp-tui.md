# Phase 1 — MVP TUI (presentation honesty)

**Depends on**: Phase 0 (done).  
**Does not include**: GPM, DCGM, insight v2 state machine, themes, export, process kill.

Phase 0 already has a runnable Textual app. This phase is **not a rewrite**. It makes the default screen tell the truth at a glance and pass walkthrough **W1**.

---

## 1. Goal

An 80×24 SSH user can complete jobs 1–4 in [00-product.md](00-product.md) without reading help, and an idle desktop with chrome **never** says “offloading”.

---

## 2. Non-goals

| Reject | Why |
|--------|-----|
| GPM / DCGM | Phase 2 / 3 |
| Full insight v2 (N-sample engine) | Phase 2; only two hotfixes here |
| Sparkline productization | Widget exists; don’t spend design time |
| Multi-GPU comparison strip | Phase 2 |
| Config file / themes | Phase 3 |
| Process SM% if it takes more than one isolated NVML call + column | Can slip to Phase 2 |
| Killing PIDs | Never in v1–v3 |

---

## 3. Feature table

### Keep

| Feature | E | U | Correctness | Work |
|---------|---|---|-------------|------|
| Overview / detail / processes / help | High | High | High | Keep bindings `1 2 d [ ] ? q` |
| GPU card composition (busy, VRAM, pwr/temp, PCIe, clk) | High | High | Med until labels | Relabel only |
| Worker collect @ 1 s | High | High | High | Untouched |
| `--once` printer | High | High | High | Match TUI words |

### Add

| Feature | E | U | Correctness | Detail |
|---------|---|---|-------------|--------|
| Locked labels | High | High | High | “GPU busy”, “Mem-ctrl”, “PCIe GenA xW (max GenB xW)” |
| Desktop PID dimming | High | High | High | CSS/style dim; still listed |
| Responsive GPU grid | High | High | High | 1 col default; 2 if width≥120 and ≥2 GPUs; 3 if width≥180 and ≥6 |
| Empty / error states | High | Med | High | No GPU message already exists; make it use insight copy |
| Optional per-PID SM% | Med | High | Med | One NVML util-info call; column `—` if missing |

### Fix

| Feature | E | U | Correctness | Change |
|---------|---|---|-------------|--------|
| `offload_tax` first-sample | High | High | **Broken in v1** | Remove `or previous is None`. Require a real previous RAM sample **or** `ram_tight`. Still not 3-sample v2. |
| `idle` vs chrome | High | High | Broken | `compute_pids` only ([03](03-insights-engine.md) §3.3) |
| `mem_bandwidth_bound` / `vram_headroom` copy | High | High | Misleading | Use v2 sentences even if predicates stay v1 |
| Help markdown | High | High | Med | Glossary terms; 20 ms PCIe; ASPM; reserved ≠ offload |
| Footer / header wording | Med | Med | Med | “GPU busy” not “Util” |

### Reject this phase

GPM, insight hold counters, NVLink, P2P map, JSONL, themes, encoders, fake MFU.

---

## 4. UI contract

### Overview (top → bottom)

1. **HeaderBar** — `SORYN · host · N GPU(s) · driver · CUDA · interval` · yellow if NVML down  
2. **SystemStrip** — CPU (busy % + load), System RAM (bar + used/total), Disk R/W  
3. **GPU cards** — per GPU:

```
GPU 0  NVIDIA GeForce RTX 5080
GPU busy  ████░░░░░░░░░░░░   8%
VRAM      ██░░░░░░░░░░░░░░   761 MiB / 15.9 GiB (5%)
Pwr  31 / 360 W     Temp 54°C
PCIe  Gen1 x16 (max Gen5 x16)
  TX ░░░░░░░░░░  1 MB/s   0.0%
  RX ░░░░░░░░░░  0.03 GB/s 0.1%
Clk  SM 742/3090  MEM 405    idle
```

4. **Bottom** — process table (3fr) + insights (2fr)  
5. **Footer** — keys

Process columns: `GPU | PID | Name | VRAM | Type` (+ `SM%` if implemented). Desktop names dimmed.

Insights: v1 engine + hotfixes. Max 3 lines. Severity mark `!` `*` `·`.

### Detail

Already shows full fields + spark placeholders. Relabel to match. Show reserved + BAR1 + replay. Do not add GPM rows yet (they would be zeros).

### Help

Replace “Util %” with GPU busy. Add: PCIe % is of **max** link; current gen downshifts when idle; reserved is not offload; we do not compute MFU.

---

## 5. Collector / model deltas

**Minimal.**

- `insights.py`: delete `or previous is None` in `offload_tax`. Treat missing previous as **not** offload.
- `insights.py`: `idle` and any “active workload” check use `compute_pids` (basename not in a `DESKTOP_NOISE` frozenset; kind == compute **or** name not noise if kind is graphics-only — prefer kind==compute).
- `insights.py`: copy strings for `mem_bandwidth_bound` and `vram_headroom` from [03](03-insights-engine.md).
- Optional: `nvml_gpu.py` fetch process utilization into `GPUProcess.sm_util: float | None`.

No GPM fields. No `Insight.confidence`.

---

## 6. Acceptance tests

Automated:

- Existing 41 stay green except tests that required offload on first sample — update those to expect **no** offload when `previous is None`.
- New: snapshot with chrome+Hyprland only, busy 8%, VRAM 10%, PCIe 0.05 GB/s, no previous → **no** `offload_tax`, **no** `transfer_bound`, `idle` **yes**.
- New: offload still fires when previous RAM +1 GiB **and** VRAM 90% **and** PCIe busy (Phase 1 still 2-sample; document that Phase 2 will require 3).
- Headless: labels “GPU busy” and “max Gen” appear in the overview renderable (query Static markup / rich text).
- `--once` contains `(max Gen` when current ≠ max.

Manual (GeForce Blackwell workstation):

- [ ] W1 idle desktop: no offload sentence.  
- [ ] 80×24: one card, table, at least one insight slot, no exception.  
- [ ] 120×40 with `SORYN_FAKE` not required — just resize.  
- [ ] `--once` words match the card.

---

## 7. Performance

Unchanged vs Phase 0. No extra NVML calls except optional one process-util query per GPU.

---

## 8. Degradation

Same as [04](04-architecture.md) §6. Dim style must not crash if the terminal has no dim.

---

## 9. Open questions — do not decide in code

- Exact desktop-noise list: use the frozenset in [03](03-insights-engine.md); do not expand to every Electron app without a spec change.
- Whether SM% column is Phase 1 or 2: **ship if the NVML call is isolated and tested; otherwise Phase 2**.

---

## 10. Done when

W1 cannot false-positive offload. Labels match the glossary. 80×24 usable. No GPM/DCGM/theme scope creep.
