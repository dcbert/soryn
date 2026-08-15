# 03 — Insights engine

Insights are the product. They are a **state machine over a ring of snapshots**, not a one-shot `if` on the latest sample.

Phase 0 implements v1 (eager, several false-positive paths). **v1 is deprecated.** Phase 1 may apply the two cheap hotfixes marked below. Phase 2 replaces the engine with **v2** as specified here.

Related: [01-research.md](01-research.md) §3, [00-product.md](00-product.md) walkthroughs W1–W6.

---

## 1. Global laws

1. **At most 3 insights on the overview.** Overflow goes to the detail / insights pane, severity-sorted.
2. **Throttle outranks software.** If `thermal_throttle` or `power_throttle` is active for a GPU, drop `vram_headroom` and any “buy FLOPS” wording for that GPU.
3. **`high` confidence only if two independent signals agree.** Independent means different subsystems (e.g. VRAM **and** PCIe, or GPU busy **and** GPM DRAM). Two PCIe readings of the same bus do not count as two.
4. **Sustained means N consecutive matching samples.** Default `N = 3` at `interval = 1 s`. One 20 ms `GetPcieThroughput` window is never “sustained”.
5. **Hysteresis.** A rule that needed N samples to fire needs `M = 2` clean samples to clear (avoid flicker).
6. **First snapshot is incomplete.** Disk rates, GPM, and PCIe “sustained” are unknown. **Do not treat `previous is None` as corroboration.**
7. **Desktop PID filter** (insights only, not the table): names matching (case-insensitive) `chrome`, `chromium`, `firefox`, `Hyprland`, `Xorg`, `gnome-shell`, `kwin`, `kitty`, `alacritty`, `code`, `Code`, `slack`, `Discord` are **display noise** unless the user is on the process screen filter “all” *and* no compute PID exists.
8. **Never claim prefill, decode, or MFU as facts.** Allowed: “looks like decode (memory-bandwidth bound)”.
9. **Copy names a knob or a ceiling**, not both, while a throttle bit is set.
10. Unit tests must cover **false positives** (W1 idle desktop) with the same weight as true positives.

---

## 2. Shared predicates

```
gpu_busy          = utilization_gpu                    # Phase 0 field
mem_ctrl          = utilization_memory
vram_pct          = used / total * 100
gpm_dram          = gpm.dram_activity                  # Phase 2, may be None
gpm_sm            = gpm.sm_activity
gpm_tensor        = gpm.tensor_activity

pcie_pct          = max(tx_util_pct, rx_util_pct)      # vs max link
pcie_gbps         = max(tx_gbps, rx_gbps)
# Prefer GPM MiB/s converted to GB/s for "sustained" once available

pcie_busy_now     = (pcie_pct >= 15) or (pcie_pct is None and pcie_gbps >= 0.5)
pcie_sustained    = pcie_busy_now for N consecutive samples

ram_rising        = (ram_used - prev.ram_used) >= 256 MiB
ram_tight         = ram_pct >= 90

compute_pids      = processes whose kind==compute and name not in DESKTOP_NOISE
display_only      = processes nonempty and compute_pids empty

sm_or_busy        = gpm_sm if gpm_sm is not None else gpu_busy
dram_or_ctrl      = gpm_dram if gpm_dram is not None else mem_ctrl
```

Defaults live in `Config`. Changing a threshold requires a catalog/insight note, not a silent tweak.

---

## 3. Rule catalog (v2)

Each rule: code, severity, when to fire, N, corroboration, copy, do-not-say, tests, Phase-0 fate.

### 3.1 `nvml_unavailable` — warning

| | |
|--|--|
| **Fire** | `host.nvml_available is False` |
| **N** | 1 |
| **Copy** | “NVML is not available — GPU metrics are missing. Check the NVIDIA driver.” |
| **Do not say** | Anything about workloads |
| **v1** | **Keep** |

### 3.2 `no_gpus` — info

| | |
|--|--|
| **Fire** | NVML up, `gpu_count == 0` |
| **v1** | **Keep** |

### 3.3 `idle` — info

| | |
|--|--|
| **Fire** | All GPUs `sm_or_busy < 5` **and** `compute_pids` empty on every GPU |
| **N** | 2 (don’t flash idle between kernels) |
| **Copy** | “No active CUDA workload detected.” |
| **Do not say** | “No GPU processes” if chrome is present — we filtered them |
| **v1** | **Fix** — v1 uses any process, so chrome blocks idle and also isn’t “a workload”. Use `compute_pids`. |

### 3.4 `thermal_throttle` — critical — **priority 0**

| | |
|--|--|
| **Fire** | throttle reasons contain `sw_thermal` or `hw_thermal` |
| **N** | 1 (hardware bit is already latched) |
| **Copy** | “GPU {i} is thermally throttling ({t}°C, slowdown {s}°C). Fix cooling before changing batch or model settings.” |
| **Do not say** | Increase batch; buy a faster GPU |
| **Suppresses** | `vram_headroom`, compute/DRAM advice on that GPU |
| **v1** | **Keep** (tighten copy) |

### 3.5 `power_throttle` — warning — **priority 0**

| | |
|--|--|
| **Fire** | `sw_power_cap` or `hw_power_brake` (and not thermal) |
| **N** | 1 |
| **Copy** | “GPU {i} is power-capped ({draw} W / {limit} W). Raise the power limit or check PSU/headroom before tuning software.” |
| **v1** | **Keep** |

`hw_slowdown` without a thermal/power bit: show as warning `hw_slowdown` (external / unspecified). Do not guess.

### 3.6 `vram_critical` — critical

| | |
|--|--|
| **Fire** | `vram_pct >= 95` |
| **N** | 2 (allocator spikes) |
| **Copy** | “GPU {i} VRAM is {p}% full ({free} free). OOM or forced offload is imminent.” |
| **Do not say** | Increase batch or context |
| **v1** | **Keep** + N=2 |

### 3.7 `offload_tax` — critical

The signature the rest of the industry leaves as homework.

| | |
|--|--|
| **Fire** | `vram_pct >= 85` **and** `pcie_sustained` **and** (`ram_rising` **or** `ram_tight`) |
| **N** | **3** for PCIe; RAM delta needs a real previous sample |
| **Forbidden** | `previous is None` as a pass (v1 bug) |
| **Also forbidden** | `display_only` (chrome + compositor + high VRAM from a game/browser is not LLM offload) |
| **Copy** | “Offloading signature on GPU {i}: VRAM {p}% with PCIe TX {tx} / RX {rx} for {N}s and {host_bit}. Expect a latency/throughput tax — reduce context, batch, or offloaded layers, or add VRAM.” |
| **Do not say** | “Sustained” unless N is met; “buy FLOPS”; “this is KV-cache” as a fact |
| **Confidence** | high if all three; do not fire on two |
| **Effectiveness** | High · **Utility** High for local LLM / ZeRO · **Correctness** Conjunction + hold + PID filter |
| **v1** | **Replace** — v1 fires when `previous is None` |

**Phase 1 hotfix (required if Phase 2 slips):** stop using `previous is None` as true. Still not full v2.

### 3.8 `mem_bandwidth_bound` — warning

| | |
|--|--|
| **Fire** | `sm_or_busy >= 80` **and** `dram_or_ctrl >= 70` |
| **N** | 2 |
| **Copy (default)** | “GPU {i} looks memory-bandwidth bound (busy {b}% · DRAM/mem-ctrl {d}%). Typical of LLM **decode** at small batch — raise batch, use paged/quantized KV, or more memory-efficient attention if you need throughput. This is not MFU.” |
| **Copy if GPM tensor ≥ 40** | Same header; add “Tensor pipe is also active — could be bandwidth-limited training/prefill rather than decode.” |
| **Do not say** | “This is decode.” “Increase sequence length.” (that raises KV) |
| **v1** | **Fix copy**; add N; prefer GPM DRAM in Phase 2 |

### 3.9 `compute_bound` — info — **new in v2**

| | |
|--|--|
| **Fire** | `sm_or_busy >= 80` **and** `dram_or_ctrl` is not None **and** `dram_or_ctrl < 40` **and** not throttling |
| **N** | 2 |
| **Copy** | “GPU {i} looks compute-bound (busy {b}% · DRAM/mem-ctrl {d}%). Kernel/FLOPS limited — occupancy, precision, or a bigger/faster GPU can help. Check Tensor pipe on the detail view.” |
| **Effectiveness** | High · **Utility** Med (train/prefill) · **Correctness** Needs a DRAM signal; skip if mem-ctrl missing |

### 3.10 `transfer_bound` — warning

| | |
|--|--|
| **Fire** | `sm_or_busy <= 25` **and** `pcie_sustained` **and** (`disk_read_bps >= 50 MiB/s` **or** `cpu_percent >= 50` **or** compute_pids nonempty) |
| **N** | 3 |
| **Copy** | “GPU {i} looks transfer / data-loader bound: compute idle ({b}%) while PCIe stays busy. Check DataLoader workers, `pin_memory`, and storage I/O — not GPU FLOPS.” |
| **Do not say** | Fire on compositor PCIe blips (W1). Corroboration is mandatory. |
| **v1** | **Replace** — v1 is single-sample PCIe + low util |

### 3.11 `cpu_starved` — warning — **new in v2**

| | |
|--|--|
| **Fire** | `sm_or_busy <= 25` **and not** `pcie_sustained` **and** `cpu_percent >= 70` **and** `compute_pids` nonempty |
| **N** | 3 |
| **Copy** | “GPU {i} looks starved by the host: CUDA process is present, GPU idle, PCIe quiet, CPU {c}%. Tokenization, the batcher, or Python callbacks are likely the wait — more GPU will not help.” |
| **Effectiveness** | High · **Utility** High for naive Python serve · **Correctness** Needs a compute PID so idle desktops don’t fire |

### 3.12 `gpu_imbalance` — warning

| | |
|--|--|
| **Fire** | ≥ 2 GPUs with busy; `max-min >= 15` pp **and** (`shared_compute_names` **or** VRAM% delta ≥ 20 **or** power% delta ≥ 25) |
| **N** | 3 |
| **Copy** | “Multi-GPU imbalance of {d} pp (GPU {h} {bh}% vs GPU {c} {bc}%). Check the data-parallel split, pipeline bubbles, or NVLink/PCIe P2P. One quiet card with no shared job is not imbalance.” |
| **v1** | **Replace** — v1 is util-only and fires on “one training GPU + idle GPU” |

`shared_compute_names`: intersection of compute process **basenames** across the hot and cold GPU is nonempty.

### 3.13 `link_downshift` — warning — **new in v2**

| | |
|--|--|
| **Fire** | `sm_or_busy >= 40` **and** current gen ≤ max gen − 2 (or width ≤ max_width / 2) |
| **N** | 3 |
| **Copy** | “GPU {i} is busy but the PCIe link is {cur} (max {max}). This is not idle ASPM — check the slot, bifurcation, and riser. Throughput is capped at ~{theo_current} instead of {theo_max} GB/s.” |
| **Do not say** | Fire when idle (W1 Gen1 is normal) |

### 3.14 `vram_headroom` — info

| | |
|--|--|
| **Fire** | `vram_pct < 70` **and** `sm_or_busy >= 80` **and** not throttling **and** not `vram_critical`/`offload_tax` |
| **N** | 2 |
| **Copy A (default / unknown workload)** | “GPU {i} has {free} VRAM free at high busy. **Training:** you can likely raise batch. **Inference:** you can likely raise concurrency; do **not** blindly raise context (KV grows linearly).” |
| **Do not say** | v1’s “increase batch size or sequence length” as one breath |
| **v1** | **Fix copy** |

---

## 4. Priority / suppression matrix

Apply in order. Later rules that conflict are dropped for that GPU.

0. `nvml_unavailable` / `no_gpus` (host-level; skip GPU rules)  
1. `thermal_throttle` / `power_throttle` / `hw_slowdown`  
2. `vram_critical`  
3. `offload_tax`  
4. `link_downshift`  
5. `mem_bandwidth_bound` **xor** `compute_bound` (mutually exclusive by predicate)  
6. `transfer_bound` **xor** `cpu_starved`  
7. `gpu_imbalance` (host-level)  
8. `vram_headroom`  
9. `idle`

Overview shows the top 3 after sort `(priority, severity, gpu_index)`.

---

## 5. Required tests (v2)

Synthetic snapshots, no GPU needed.

| Test | Expect |
|------|--------|
| W1: chrome + Hyprland + Gen1 + VRAM 10% + PCIe 0.05 GB/s | `idle` or none; **not** offload/transfer |
| v1 regression: VRAM 90% + PCIe busy + `previous is None` | **no** `offload_tax` |
| Offload true: 3 samples VRAM 90% + PCIe 20% + RAM +1 GiB | `offload_tax` on sample 3 only |
| Transfer: 3 samples busy 10% + PCIe 20% + disk 200 MiB/s | `transfer_bound` |
| Transfer false: 1 sample busy 10% + PCIe 20% + disk 0 | none |
| CPU starve: python compute PID, busy 5%, PCIe quiet, CPU 80% × 3 | `cpu_starved` |
| Bandwidth: busy 90, mem-ctrl 85 × 2 | `mem_bandwidth_bound`; copy must contain “looks like” and must not contain “sequence length” |
| Compute-bound: busy 90, mem-ctrl 20 × 2 | `compute_bound` |
| Imbalance: GPU0 95% python, GPU1 10% **no** process | **no** `gpu_imbalance` |
| Imbalance: both run `torchrun` ranks, 95 vs 40 × 3 | `gpu_imbalance` |
| Thermal + vram_headroom predicates both true | only thermal |
| Link: busy 80%, Gen1, max Gen5 × 3 | `link_downshift` |
| Link false: busy 5%, Gen1, max Gen5 | no `link_downshift` |

Phase 0 tests that assert v1 offload-on-first-sample must be **rewritten** when v2 lands.

---

## 6. Config knobs (v2 additions)

Keep Phase 0 thresholds. Add:

| Knob | Default | Role |
|------|---------|------|
| `insight_hold_samples` | 3 | N for sustained rules |
| `insight_clear_samples` | 2 | hysteresis |
| `insight_max_overview` | 3 | |
| `desktop_noise_names` | tuple above | overridable |
| `disk_busy_bps` | 50 MiB/s | transfer corroboration |
| `cpu_starved_pct` | 70 | |
| `link_downshift_min_busy` | 40 | |

---

## 7. Related

[phase-2-diagnosis.md](phase-2-diagnosis.md) implements this. [phase-1-mvp-tui.md](phase-1-mvp-tui.md) only applies the `previous is None` hotfix and the idle/`compute_pids` fix if cheap.
