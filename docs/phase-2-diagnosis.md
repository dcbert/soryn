# Phase 2 — Diagnosis (the product leap)

**Depends on**: Phase 1 labels + offload first-sample hotfix.  
**Implements**: [03-insights-engine.md](03-insights-engine.md) v2 and GPM per [04-architecture.md](04-architecture.md) §3.3.

This is the phase that makes Soryn a workload doctor instead of a prettier `nvidia-smi`.

---

## 1. Goal

Walkthroughs **W1–W6** pass. Insights use **N-sample holds**. Hopper+ cards that support GPM show SM / DRAM / Tensor **without DCGM**. Multi-GPU boxes get a comparison strip and a P2P one-liner.

---

## 2. Non-goals

| Reject | Why |
|--------|-----|
| DCGM daemon | Phase 3 |
| MIG instance rows | Phase 3 |
| Config file / themes / JSONL | Phase 3 |
| App-level tokens/s or MFU | Phase 3 hook; never inferred |
| Process kill / env tree | Out of scope |
| Assuming GPM on RTX 5080 | **Probe**. Absence is success if we degrade. |
| Sleeping 100 ms in `collect()` | Architecture violation |

---

## 3. Feature table

### Add

| Feature | E | U | Correctness | Notes |
|---------|---|---|-------------|-------|
| GPM capability probe | High | High on Hopper+; 0 if unsupported | High if `None` not `0` | Once; backoff on NOT_SUPPORTED |
| GPM rolling pair | High | High | High | Previous tick = sample1 |
| GPM fields on `GPUState` | High | High | High | See model in [04](04-architecture.md) |
| Insight engine v2 | High | High | High | Full [03](03-insights-engine.md) |
| History used for holds | High | High | High | Same deque as sparklines |
| `compute_bound` | High | Med | High | Needs DRAM/mem-ctrl |
| `cpu_starved` | High | High | High | Needs compute PID |
| `link_downshift` | High | Med | High | Busy + gen≪max; not W1 |
| Comparison strip | High | High multi-GPU | High | Hidden if `gpu_count < 2` |
| NVLink totals row | High | High if present | High | Hide if unsupported |
| P2P / topology line | High | High multi-GPU | High | NVLink / PCIe P2P / host-only |
| Process filter compute-default | High | High | High | `a` shows all; dim already in P1 |
| Sparklines from history | Med | Med | High | util, vram, pcie, dram/gpm if any |
| Colour thresholds | Med | Med | Med | Only after labels are locked (they are, P1) |

### Fix / replace

| Feature | Work |
|---------|------|
| `offload_tax` | 3-sample PCIe + RAM corroboration; no `previous is None` |
| `transfer_bound` | 3-sample + disk/CPU/compute-PID corroboration |
| `gpu_imbalance` | Shared process names or VRAM/power delta |
| `idle` | Already `compute_pids` from P1; add N=2 |
| Copy | All v2 sentences + do-not-say |

### Keep

Phase 1 UI hierarchy, worker model, theoretical PCIe from max, desktop dimming.

### Reject this phase

DCGM, MIG, ECC, export, themes, encoders, fake MFU, `perf` IMC.

---

## 4. Data model deltas

```python
@dataclass(frozen=True)
class GPMState:
    available: bool  # probe succeeded (even if metrics still None on tick 1)
    sm_activity: float | None = None
    occupancy: float | None = None
    tensor: float | None = None
    dram: float | None = None
    fp16: float | None = None
    fp32: float | None = None
    fp64: float | None = None
    pcie_tx_mibps: float | None = None
    pcie_rx_mibps: float | None = None
    nvlink_tx_mibps: float | None = None
    nvlink_rx_mibps: float | None = None

@dataclass(frozen=True)
class P2PEdge:
    peer_index: int
    kind: Literal["nvlink", "pcie_p2p", "host", "unknown"]

# GPUState.gpm: GPMState | None = None
# GPUState.p2p: tuple[P2PEdge, ...] = ()
# Insight.confidence: Literal["high", "medium"] = "medium"
# Insight.hold_samples: int = 1
```

`to_dict()` includes GPM only if not None. Missing metrics omitted or JSON `null`, never `0.0`.

---

## 5. Collector work

### 5.1 GPM

Implement exactly [04](04-architecture.md) §3.3.

Metric id set: 2, 3, 5, 10, 11, 12, 13, 20, 21, 60, 61. Optional 6, 7, 9 on detail later — not required.

Tests with a fake `pynvml`:

- No GPM symbols → `gpm is None`, rest of card intact.  
- `SampleAlloc` / `SampleGet` NOT_SUPPORTED → `supported=False`, no retry storm.  
- Two ticks → first all-None available=True; second filled.  
- **No** `time.sleep` in collector (grep test / review).

Live QA on 5080: log `gpm.available`. Either True with numbers or False with no errors in the banner. Both are pass.

### 5.2 P2P

Best-effort `nvmlDeviceGetP2PStatus` (or equivalent) between all pairs. Failures → `unknown` or empty tuple. Single GPU: skip.

### 5.3 NVML NVLink counters

If GPM 60/61 missing, try classic per-link counters. If both missing, hide.

### 5.4 InsightEngine.evaluate(snapshot, history)

Replace `(snapshot, previous)`. Implement every rule in [03](03-insights-engine.md) including suppression matrix and `insight_max_overview=3` (engine may return more; UI slices).

`Monitor.collect`: build draft → `evaluate(draft, tuple(history))` → freeze → append.

---

## 6. UI work

### Overview

- If `gpm.available` and `sm_activity` is not None: show `SM act` next to GPU busy on the card (one extra line). If not available, **no line** (not `SM act —`).
- Comparison strip (2+ GPUs): table `GPU | busy | VRAM% | power | PCIe% | NVLink`.
- Insights: v2 messages; show at most 3; confidence not required on overview (detail may show it).

### Detail

- GPM block if `available`: SM, occupancy, tensor, DRAM, FP pipes, GPM PCIe MiB/s (labeled **MiB/s**, not mixed with NVML GB/s without conversion).
- SparklineHistory wired to `monitor.history` for busy, VRAM%, PCIe GB/s, DRAM if present.
- P2P line: `Peers: GPU1 NVLink · GPU2 host-only`.

### Processes

- Default filter: compute + non-noise. Binding `a` toggles all.
- SM% column required in this phase if it slipped Phase 1.

### Help

- Document GPM (“Hopper+ if the device supports it; this device: yes/no from probe”).
- Document hold windows (“offload needs ~3 s at default refresh”).

---

## 7. Colour thresholds (only now)

| Quantity | ok | warn | critical |
|----------|----|------|----------|
| GPU busy | <75 | 75–90 | ≥90 (not “good”; just hot) |
| VRAM % | <75 | 75–90 | ≥90 |
| Mem-ctrl / DRAM | <70 | 70–90 | ≥90 |
| PCIe % of max | <15 | 15–40 | ≥40 |
| Temp vs slowdown | <85% of thresh | 85–95 | ≥95 or thermal bit |

Busy at 90% is **not green**. Green means “no problem”, not “high number”. High busy + low DRAM can be fine (compute-bound). Prefer insight colour over bar colour when they disagree.

---

## 8. Acceptance

Automated — the full table in [03](03-insights-engine.md) §5. Plus:

- GPM fake two-tick test.  
- No `sleep(` in `collectors/`.  
- Imbalance false when GPU1 has no shared job.  
- Overview does not contain the substring `SM act` when `gpm is None`.

Manual (GeForce Blackwell workstation):

- [ ] W1 idle: no offload, no transfer, no link_downshift.  
- [ ] W2 decode (if a small model is handy): mem-bandwidth language, “looks like”.  
- [ ] W3 offload: appears on sample 3+, not sample 1.  
- [ ] W5: if you can force a power cap, software advice disappears.  
- [ ] GPM: screenshot or `--once --json` shows either a `gpm` object or absent — never zeros from a failed probe.

---

## 9. Performance

GPM adds two NVML calls per GPU per tick after probe. Stay at 1 Hz. If interval < 0.1 s, clamp (document in `--help`).

8-GPU: still exclusive worker; if collect > interval, skip ticks (already exclusive).

---

## 10. Degradation

| Probe result | UI |
|--------------|-----|
| GPM ok | Extra SM/DRAM lines; insights prefer GPM DRAM/SM |
| GPM no | Identical to Phase 1 surface + v2 insights on classic signals |
| P2P no | No topology line |
| 1 GPU | No comparison strip |

---

## 11. Open questions — do not silently decide

- Exact pynvml GPM binding names (may be `nvmlGpmSampleAlloc` vs wrappers). **Read the installed `pynvml.py`** and wrap; do not guess.
- Whether RTX 5080 supports GPM. **Runtime probe is the answer.** Record the result in `--once` host block: `gpm=yes|no`.
- Tensor subtype ids (DFMA/HMMA/IMMA) on overview: **detail only** unless a walkthrough needs them.

---

## 12. Done when

v2 tests exist and pass. W1 cannot false-positive. GPM either works or is invisible. Multi-GPU comparison exists and imbalance is not “one busy GPU + one empty card”.
