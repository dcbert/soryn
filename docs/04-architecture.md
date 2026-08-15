# 04 — Architecture

How collectors, snapshots, and the Textual UI fit together so later phases do not invent a second data path.

Phase 0 already matches the skeleton. This file **locks invariants**. New code that violates them is a bug even if the feature is in a phase spec.

---

## 1. Process and threads

```
main()
  ├─ --once [--json]  → Monitor.collect() once → print → exit
  └─ SorynApp
        on_mount: Monitor.start(); set_interval(interval, kick)
        kick → run_worker(_poll, thread=True, exclusive=True, group="collect")
        _poll → snapshot = Monitor.collect()
              → call_from_thread(_apply, snapshot)
        on_unmount: Monitor.stop()
```

Invariants:

- **One collector worker.** `exclusive=True` so a slow NVML tick cannot overlap the next.
- **No NVML, no psutil disk math, no GPM on the UI thread.**
- **No `sleep()` inside `collect()`.** GPM waits by using the *previous* sample from the last tick (see §3).
- Widgets consume an immutable `Snapshot`. They do not call collectors.

Default `interval = 1.0 s`. Floor `0.1 s` (GPM needs ≥ 100 ms between samples). `Config` already rejects `interval <= 0`.

---

## 2. Snapshot

`soryn.models.metrics.Snapshot` stays a **frozen dataclass**. Nested `GPUState`, `PCIeLink`, `SystemState`, `Insight`, `CollectionError` stay frozen.

Phase 2 additions (all optional / `None` if missing):

```
GPUState
  gpm: GPMState | None
  p2p: tuple[P2PEdge, ...]   # or a host-level Topology on Snapshot

GPMState
  sm_activity: float | None
  occupancy: float | None
  tensor: float | None
  dram: float | None
  fp16 / fp32 / fp64: float | None
  pcie_tx_mibps: float | None    # GPM units, not NVML KB/s
  pcie_rx_mibps: float | None
  nvlink_tx_mibps: float | None
  nvlink_rx_mibps: float | None
  available: bool

Insight  (v2)
  confidence: Literal["high", "medium"]
  hold_samples: int               # how long the predicate has been true
```

`Snapshot.to_dict()` must keep expanding derived PCIe fields and must not invent `0` for missing GPM.

History: `Monitor._history: deque[maxlen=history_size]` (default 60). Insights v2 and sparklines both read this ring. Do not keep a second buffer.

---

## 3. Collectors

### 3.1 Contract (`Collector`)

`start` / `stop` idempotent. `collect` never raises for a single missing metric; it records `CollectionError` or leaves `None`.

### 3.2 NVML (`NvmlGpuCollector`)

- `nvmlInit` once in `start`; `nvmlShutdown` in `stop`.
- Per-call isolation already exists (`_call`, skip `NotSupported`).
- Inject `nvml` module in tests (already).
- Phase 2: after classic fields, call GPM helper (below). Failure must not drop the rest of the card.

### 3.3 GPM rolling pair (Phase 2)

Per GPU index, keep:

```
_gpm_prev[i] : sample handle | None
_gpm_supported : bool | None     # None = not probed yet
```

On `start`, do not allocate yet (handles need a device).

On each `collect` for device `i`:

1. If `_gpm_supported is False`: skip forever (or until `start` again).
2. If no sample handles: `nvmlGpmSampleAlloc` × 2. On fail → `supported=False`.
3. `nvmlGpmSampleGet(device, current)`. On `NOT_SUPPORTED` → `supported=False`, free handles.
4. If `_gpm_prev[i]` exists: `nvmlGpmMetricsGet` with the metric id list in [01-research.md](01-research.md) §2.5. Store values; swap current into prev (or ping-pong two slots).
5. If no prev: emit `GPMState(available=True)` with all metrics `None` (probe succeeded, no delta yet).

**Do not** sleep 100 ms between two `SampleGet`s in the same `collect()`. The previous tick **is** the first sample. At `interval=1 s` the delta is ~1 s.

If pynvml lacks GPM symbols: `supported=False` at import/probe. No hard dependency bump required beyond current `nvidia-ml-py`.

### 3.4 System (`SystemCollector`)

Already primes CPU and disk counters in `start`. First disk rate may be 0/None — insights treat that as **unknown**, not idle (v2).

### 3.5 Insights (`InsightEngine`)

v1: `evaluate(snapshot, previous)`.  
v2: `evaluate(snapshot, history: Sequence[Snapshot])` so N-sample holds are real. `Monitor.collect` passes `self._history` **before** appending the new draft, then writes insights onto the frozen snapshot (same two-step construct as today).

### 3.6 DCGM (Phase 3)

Separate collector, constructed only with `--dcgm`. Must not import-fail the app if `dcgm` bindings are missing. PROF fields opt-in (`--dcgm-prof`) because of overhead and field-group limits.

### 3.7 Future Prometheus / JSONL

Same `Snapshot.to_dict()`. No second schema. Phase 3 writer is a sink, not a new model.

---

## 4. UI

### 4.1 Screens

| Screen | Role |
|--------|------|
| `OverviewScreen` | Default. Core metrics only ([02](02-metrics-catalog.md) §8). |
| `GPUDetailScreen` | One GPU, full fields, sparklines, processes for that index. |
| `ProcessesScreen` | All PIDs. Phase 2: compute-only default, `a` = all. |
| `HelpScreen` | Modal. Must match glossary labels. |

App bindings stay: `q` `?` `1` `2` `d` `[` `]`.

### 4.2 Apply path

Screens implement `apply_snapshot(...)`. App `_apply` dispatches. Screens also apply on `on_mount` from `app.snapshot` so a just-pushed screen is not empty. **Never** apply a snapshot onto a `ProcessTable` before `on_mount` has added columns (Phase 0 already waits for mount).

### 4.3 Terminal budgets

| Size | Must show |
|------|-----------|
| 80×24 | Header 1 line, 1 GPU card, 3 processes, 1 insight, footer |
| 120×40 | System strip, 2-column GPU grid if ≥2 GPUs, processes + insights |
| 200×60 | 3-column grid if ≥6 GPUs |

If the terminal is smaller than 80×24, scroll; do not crash.

### 4.4 Textual rules

- CSS stays on `SorynApp.CSS` (packaging-safe).
- Thread workers use `call_from_thread` only.
- Do not put NVML in reactive watchers.

---

## 5. Performance budget (observer tax)

| Path | Budget |
|------|--------|
| Default NVML + psutil @ 1 Hz, 1–8 GPUs | Not measurable vs the workload; no extra kernels |
| + GPM @ 1 Hz | Two sample ops + metrics get per GPU; still always-on safe |
| DCGM default (no PROF) | Attach only |
| DCGM PROF | **Off** unless `--dcgm-prof`; document 1–5% class risk |

`GetPcieThroughput` itself is a ~20 ms hardware window **per direction per GPU**. At 8 GPUs × TX+RX that is a real fraction of a 1 s tick. Do not add extra dummy calls. Do not drop below 0.5 s interval on ≥8 GPUs without measuring.

---

## 6. Degradation matrix

| Condition | Behavior |
|-----------|----------|
| No pynvml / `nvmlInit` fails | Host strip live; banner; `nvml_unavailable` |
| 0 GPUs | Same, `no_gpus` |
| GPM NOT_SUPPORTED | Classic NVML only; GPM columns absent (not zero) |
| DCGM missing | Phase 3 flags print why; app runs |
| Permission on a metric | That field `—`; others stay |
| Windows | No load average; rest via NVML+psutil |
| MIG on | Phase 3: instance rows. Until then: parent GPU only + note |
| Desktop PIDs | Table shows, dimmed; insights ignore |

---

## 7. Packaging

- `src/soryn/` layout, `soryn` console script.
- Deps: `textual`, `nvidia-ml-py`, `psutil`. No DCGM wheel required.
- Tests: `pythonpath = ["src", "."]`. Factories in `tests/conftest.py`.

---

## 8. Related

[phase-0-foundation.md](phase-0-foundation.md) maps this onto files that exist. [phase-2-diagnosis.md](phase-2-diagnosis.md) adds GPM without breaking the worker model.
