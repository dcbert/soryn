# Phase 3 — Advanced (optional depth)

**Depends on**: Phase 2 (insight v2 + GPM probe).  
**Still a single-node TUI.** This phase adds opt-in depth and productization, not a second product.

---

## 1. Goal

Operators who already run DCGM, MIG, or a vLLM server can plug those signals in. Everyone else keeps the Phase 2 default path: NVML ± GPM, no daemon, no fake MFU.

---

## 2. Non-goals (still)

| Reject | Why |
|--------|-----|
| AMD / Intel / Metal | Different correctness surface |
| Multi-node / InfiniBand / K8s dashboard | Different product |
| Always-on DCGM PROF | 1–5% class tax, field-group limits |
| Invented MFU or tokens/s from busy % | Trust |
| Process kill as a default binding | Safety |
| Theme marketplace | Tokens in a file are enough |
| `perf` uncore DRAM BW | Privileges, fragile |

---

## 3. Feature table

### Add

| Feature | E | U | Correctness | Gate |
|---------|---|---|-------------|------|
| `--dcgm` attach collector | High on DC boxes | High if daemon exists | High if optional import | Fail soft if bindings/daemon missing |
| `--dcgm-prof` | High (SM/tensor/DRAM when GPM absent) | Med | Med — document overhead | Off unless flagged |
| MIG rows | High on MIG hosts | High there; 0 else | High if we use MIG handles | Hide if MIG off |
| ECC / retired-page delta | High if incrementing | Datacenter | High | Detail only |
| Config file | Med | High power users | High | XDG path, documented keys only |
| Theme tokens | Low–Med | Med | High if just colours | No extra palettes required |
| JSONL snapshot log | High for bug reports | Med | High — reuse `to_dict` | `--log path` |
| Prometheus textfile | Med | Med | High | Same schema subset |
| App hooks (vLLM `/metrics`, optional PyTorch) | High **if** the server is there | Med | **Only when scrape succeeds** | Never synthesize |

### Keep

Default path from Phase 2. DCGM must not become implicit.

### Reject this phase too

Fake MFU, kill, IB, AMD, always-on PROF, C2C-as-PCIe unless we detect Grace and label C2C correctly.

---

## 4. DCGM

### Behavior

- Import `dcgm_structs` / bindings inside the collector, not at app import.
- If `--dcgm` and attach fails: banner + `CollectionError(source="dcgm")`, continue on NVML.
- Default field set (no PROF): power, temp, SM clock, FB used, PCIe replay, NVLink error counters if cheap.
- PROF (`--dcgm-prof`): `SM_ACTIVE`, `SM_OCCUPANCY`, `PIPE_TENSOR_ACTIVE`, `DRAM_ACTIVE`, NVLink TX/RX bytes. Respect field-group limits — if watch fails, drop PROF and say so.
- If GPM already filled a field, **do not overwrite** with DCGM unless the user sets `--prefer dcgm`. Two sources disagreeing is a research problem, not a silent clobber.

### Effectiveness / utility / correctness

- Effectiveness High when GPM is missing on a Tesla/Hopper box that has `nv-hostengine`.
- Utility Zero on this GeForce workstation unless the user installed DCGM anyway.
- Correctness: PROF is not free; never start the daemon ourselves.

---

## 5. MIG

If MIG is enabled, Phase 0–2 show the parent GPU (often useless util). Phase 3:

- Enumerate instances; one card/row per instance with memory and (if available) util.
- Parent row labeled `GPU i (MIG on)` so we don’t pretend the parent busy % is a workload.

If MIG APIs fail: keep parent + warning.

---

## 6. Config file

Path: `$SORYN_CONFIG` else `~/.config/soryn/config.toml` (Windows: `%APPDATA%/soryn/config.toml`).

Allowed keys = `Config` dataclass fields from Phase 0 + v2 knobs in [03](03-insights-engine.md) §6 + `interval`, `history_size`, `theme`. **Unknown keys: warn and ignore** (do not crash). CLI overrides file.

No YAML. No remote config.

---

## 7. Theme tokens

Map CSS colour literals in `SorynApp.CSS` to a small dict (`bg`, `fg`, `ok`, `warn`, `critical`, `muted`, `accent`). One built-in dark theme (current). A second theme is optional, not a success criterion.

---

## 8. Export

| Mode | Shape |
|------|--------|
| `--once --json` | Already exists |
| `--log FILE` | Append one JSON object per sample (JSONL) |
| `--prom-file FILE` | Write/overwrite Prometheus textfile each sample |

Metric names: `soryn_gpu_busy_ratio`, `soryn_vram_used_bytes`, `soryn_pcie_tx_bytes_per_second`, … Labels: `gpu`, `uuid`, `name`. Do not export invented MFU.

---

## 9. Application hooks (optional, honest)

### vLLM

If `--vllm-url http://127.0.0.1:8000` (or config): GET `/metrics` each tick on the **worker thread**. Parse only documented gauges (`vllm:prompt_tokens_total` / generation rates if present). Show a **separate** “Application” strip: tokens/s, running/waiting reqs.

If scrape fails: hide the strip, one `CollectionError`. **Do not** estimate tokens/s from GPU busy.

### PyTorch

No stable always-on NVML-side MFU. A hook is acceptable only if the user points at an explicit metrics endpoint or file they control. Otherwise skip.

**Copy law**: any hooked number is labeled `vLLM` / `app`, never as if NVML measured it.

---

## 10. Grace / C2C (only if detected)

If GPM C2C metrics (ids 100+) or a Grace CPU+GPU identity appears: show **C2C GB/s**, never call it PCIe offload. If we cannot detect the platform, do nothing. Do not add a “C2C” row of zeros on GeForce.

---

## 11. Packaging / docs

- Optional extra: `pip install soryn[dcgm]` if a wheel exists; otherwise document system packages.
- README: point at `docs/README.md` as the spec index; keep the short user README.
- `--help` lists `--dcgm`, `--dcgm-prof`, `--log`, `--vllm-url`.

---

## 12. Acceptance

- App starts **without** DCGM installed.  
- `--dcgm` on a box without daemon: banner, no crash, NVML still live.  
- `--dcgm-prof` documented as overhead; default off.  
- JSONL lines equal `Snapshot.to_dict()` keys.  
- vLLM hook down → no fake tokens/s.  
- Phase 2 insight tests still pass (hooks must not change predicates).  
- MIG-off boxes: zero MIG UI chrome.

Manual: only on hardware that has the optional piece (DCGM box, MIG box, running vLLM). A GeForce workstation is **not** a DCGM fail if `--dcgm` degrades.

---

## 13. Open questions — escalate, don’t guess

- Which exact vLLM metric names are stable in 2026: **read the running server’s `/metrics`** before hard-coding.
- DCGM Python binding package name varies (`dcgm_bindings`, vendor wheels). Probe multiple; don’t pin a dead extra.
- Whether to expose a tiny HTTP `/snapshot` from Soryn itself: **out of scope unless a user asks**. JSONL is enough.

---

## 14. Done when

Default `soryn` is still Phase 2. Every Phase 3 flag degrades. No new lie (especially MFU/tokens) has entered the default screen.

After this, further work is a new product (fleet, AMD, Nsight) — not Phase 4 of this scope.

---

## Related

[00-product.md](00-product.md) non-goals · [04-architecture.md](04-architecture.md) · [02-metrics-catalog.md](02-metrics-catalog.md) advanced rows
