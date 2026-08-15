"""Insight engine v2: a state machine over a ring of snapshots."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from soryn.config import Config
from soryn.desktop import compute_pids
from soryn.formatters import format_bytes, format_gbps, format_pct
from soryn.models.metrics import GPUState, Insight, Snapshot
from soryn.pcie import pcie_theoretical_gbps

Predicate = Callable[[Snapshot], bool]

_THROTTLE_CODES = frozenset({"thermal_throttle", "power_throttle", "hw_slowdown"})
_PRIORITY = (
    "nvml_unavailable",
    "no_gpus",
    "thermal_throttle",
    "power_throttle",
    "hw_slowdown",
    "vram_critical",
    "offload_tax",
    "link_downshift",
    "mem_bandwidth_bound",
    "compute_bound",
    "transfer_bound",
    "cpu_starved",
    "gpu_imbalance",
    "vram_headroom",
    "idle",
)
_PRIORITY_INDEX = {code: i for i, code in enumerate(_PRIORITY)}


class InsightEngine:
    def __init__(self, config: Config | None = None) -> None:
        self.config = config or Config()

    def evaluate(
        self, snapshot: Snapshot, history: Sequence[Snapshot] | None = None
    ) -> tuple[Insight, ...]:
        cfg = self.config
        hist = tuple(history or ())
        out: list[Insight] = []

        if not snapshot.host.nvml_available:
            return (
                Insight(
                    "warning",
                    "nvml_unavailable",
                    "NVML is not available — GPU metrics are missing. Check the NVIDIA driver.",
                    confidence="high",
                ),
            )
        if snapshot.host.gpu_count == 0:
            return (
                Insight("info", "no_gpus", "No NVIDIA GPUs were enumerated by NVML.", confidence="high"),
            )

        for gpu in snapshot.gpus:
            out.extend(self._gpu_rules(gpu, snapshot, hist, cfg))
        out.extend(self._cluster_rules(snapshot, hist, cfg))
        idle = self._idle(snapshot, hist, cfg)
        if idle is not None:
            out.append(idle)

        out = _suppress(out)
        out.sort(
            key=lambda i: (
                _PRIORITY_INDEX.get(i.code, 99),
                {"critical": 0, "warning": 1, "info": 2}.get(i.severity, 9),
                i.gpu_index if i.gpu_index is not None else -1,
            )
        )
        return tuple(out)

    def _gpu_rules(
        self, gpu: GPUState, snapshot: Snapshot, hist: tuple[Snapshot, ...], cfg: Config
    ) -> list[Insight]:
        out: list[Insight] = []
        idx = gpu.index

        if gpu.is_thermal_throttle:
            out.append(
                Insight(
                    "critical",
                    "thermal_throttle",
                    (
                        f"GPU {idx} is thermally throttling "
                        f"({gpu.temperature_c if gpu.temperature_c is not None else '?'}°C"
                        f"{', slowdown ' + str(gpu.temp_slowdown_c) + '°C' if gpu.temp_slowdown_c else ''}). "
                        "Fix cooling before changing batch or model settings."
                    ),
                    idx,
                    "high",
                    1,
                )
            )
        elif gpu.is_power_throttle:
            draw = f"{gpu.power_draw_w:.0f}" if gpu.power_draw_w is not None else "?"
            limit = f"{gpu.power_limit_w:.0f}" if gpu.power_limit_w is not None else "?"
            out.append(
                Insight(
                    "warning",
                    "power_throttle",
                    (
                        f"GPU {idx} is power-capped ({draw} W / {limit} W). "
                        "Raise the power limit or check PSU/headroom before tuning software."
                    ),
                    idx,
                    "high",
                    1,
                )
            )
        elif gpu.is_hw_slowdown:
            out.append(
                Insight(
                    "warning",
                    "hw_slowdown",
                    f"GPU {idx} reports a hardware slowdown (unspecified). Check power and cooling.",
                    idx,
                    "medium",
                    1,
                )
            )

        def vram_crit_pred(s: Snapshot) -> bool:
            return _above(
                _vram_pct(s, idx),
                cfg.vram_critical_pct,
                _is_showing(hist, "vram_critical", idx),
                cfg,
            )

        _emit(
            out,
            hist,
            snapshot,
            vram_crit_pred,
            max(2, min(cfg.insight_hold_samples, 2)),
            cfg,
            "vram_critical",
            idx,
            lambda: Insight(
                "critical",
                "vram_critical",
                (
                    f"GPU {idx} VRAM is {format_pct(_vram_pct(snapshot, idx))} full "
                    f"({format_bytes(gpu.memory_free)} free). "
                    "OOM or forced offload is imminent."
                ),
                idx,
                "high",
                _hold(hist, snapshot, vram_crit_pred),
            ),
        )

        def offload_pred(s: Snapshot) -> bool:
            g = _gpu(s, idx)
            if g is None or _display_only(g):
                return False
            vram = g.vram_pct
            if vram is None or vram < cfg.vram_pressure_pct:
                return False
            if not _pcie_busy_now(g, cfg):
                return False
            return True

        def offload_ready(s: Snapshot) -> bool:
            if not offload_pred(s):
                return False
            if (s.system.ram_pct or 0) >= cfg.ram_pressure_pct:
                return True
            # Rising RAM is only knowable at the current edge.
            return s is snapshot and _ram_rising(snapshot, hist, cfg)

        def offload_factory() -> Insight:
            hold = _hold(hist, snapshot, offload_pred)
            host_bit = (
                "and rising host RAM" if _ram_rising(snapshot, hist, cfg) else "and high host RAM"
            )
            tx = gpu.pcie.tx_gbps if gpu.pcie else None
            rx = gpu.pcie.rx_gbps if gpu.pcie else None
            return Insight(
                "critical",
                "offload_tax",
                (
                    f"Offloading signature on GPU {idx}: VRAM {format_pct(gpu.vram_pct)} "
                    f"with PCIe TX {format_gbps(tx)} / RX {format_gbps(rx)} for {hold}s "
                    f"{host_bit}. Expect a latency/throughput tax — reduce context, "
                    "batch, or offloaded layers, or add VRAM."
                ),
                idx,
                "high",
                hold,
            )

        if offload_ready(snapshot) or _last_insight(hist, "offload_tax", idx):
            _emit(
                out,
                hist,
                snapshot,
                offload_pred,
                cfg.insight_hold_samples,
                cfg,
                "offload_tax",
                idx,
                offload_factory,
            )

        def bw_pred(s: Snapshot) -> bool:
            g = _gpu(s, idx)
            if g is None:
                return False
            latched = _is_showing(hist, "mem_bandwidth_bound", idx)
            return _above(_busy(g), cfg.gpu_util_high_pct, latched, cfg) and _above(
                _dram(g), cfg.mem_ctrl_high_pct, latched, cfg
            )

        def compute_pred(s: Snapshot) -> bool:
            g = _gpu(s, idx)
            if g is None or g.is_thermal_throttle or g.is_power_throttle:
                return False
            latched = _is_showing(hist, "compute_bound", idx)
            return _above(_busy(g), cfg.gpu_util_high_pct, latched, cfg) and _below(
                _dram(g), 40.0, latched, cfg
            )

        def bw_factory() -> Insight:
            tensor = gpu.gpm.tensor if gpu.gpm else None
            extra = ""
            if tensor is not None and tensor >= 40:
                extra = (
                    " Tensor pipe is also active — could be bandwidth-limited "
                    "training/prefill rather than decode."
                )
            return Insight(
                "warning",
                "mem_bandwidth_bound",
                (
                    f"GPU {idx} looks memory-bandwidth bound "
                    f"(busy {format_pct(_busy(gpu))} · DRAM/mem-ctrl {format_pct(_dram(gpu))}). "
                    "Typical of LLM decode at small batch — raise batch, use paged/"
                    "quantized KV, or more memory-efficient attention if you need "
                    f"throughput. This is not MFU.{extra}"
                ),
                idx,
                "high",
                _hold(hist, snapshot, bw_pred),
            )

        def compute_factory() -> Insight:
            return Insight(
                "info",
                "compute_bound",
                (
                    f"GPU {idx} looks compute-bound "
                    f"(busy {format_pct(_busy(gpu))} · DRAM/mem-ctrl {format_pct(_dram(gpu))}). "
                    "Kernel/FLOPS limited — occupancy, precision, or a bigger/faster GPU can help. "
                    "Check Tensor pipe on the detail view."
                ),
                idx,
                "medium",
                _hold(hist, snapshot, compute_pred),
            )

        _emit_exclusive(
            out,
            hist,
            snapshot,
            cfg,
            idx,
            (
                (bw_pred, 2, "mem_bandwidth_bound", bw_factory),
                (compute_pred, 2, "compute_bound", compute_factory),
            ),
        )

        def transfer_pred(s: Snapshot) -> bool:
            g = _gpu(s, idx)
            if g is None:
                return False
            latched = _is_showing(hist, "transfer_bound", idx)
            if not _at_most(_busy(g), cfg.gpu_util_low_pct, latched, cfg):
                return False
            if not _pcie_busy_now(g, cfg):
                return False
            disk = s.system.disk_read_bps
            cpu = s.system.cpu_percent
            return (
                (disk is not None and disk >= cfg.disk_busy_bps)
                or (cpu is not None and cpu >= cfg.cpu_transfer_pct)
                or bool(compute_pids(g))
            )

        def starved_pred(s: Snapshot) -> bool:
            g = _gpu(s, idx)
            if g is None or not compute_pids(g):
                return False
            latched = _is_showing(hist, "cpu_starved", idx)
            if not _at_most(_busy(g), cfg.gpu_util_low_pct, latched, cfg):
                return False
            if _pcie_busy_now(g, cfg):
                return False
            cpu = s.system.cpu_percent
            return cpu is not None and cpu >= cfg.cpu_starved_pct

        def transfer_factory() -> Insight:
            return Insight(
                "warning",
                "transfer_bound",
                (
                    f"GPU {idx} looks transfer / data-loader bound: compute idle "
                    f"({format_pct(_busy(gpu))}) while PCIe stays busy. Check DataLoader "
                    "workers, pin_memory, and storage I/O — not GPU FLOPS."
                ),
                idx,
                "high",
                _hold(hist, snapshot, transfer_pred),
            )

        def starved_factory() -> Insight:
            return Insight(
                "warning",
                "cpu_starved",
                (
                    f"GPU {idx} looks starved by the host: CUDA process is present, GPU idle, "
                    f"PCIe quiet, CPU {format_pct(snapshot.system.cpu_percent)}. Tokenization, "
                    "the batcher, or Python callbacks are likely the wait — more GPU will not help."
                ),
                idx,
                "high",
                _hold(hist, snapshot, starved_pred),
            )

        _emit_exclusive(
            out,
            hist,
            snapshot,
            cfg,
            idx,
            (
                (
                    transfer_pred,
                    cfg.insight_hold_samples,
                    "transfer_bound",
                    transfer_factory,
                ),
                (
                    starved_pred,
                    cfg.insight_hold_samples,
                    "cpu_starved",
                    starved_factory,
                ),
            ),
        )

        def link_pred(s: Snapshot) -> bool:
            g = _gpu(s, idx)
            if g is None or g.pcie is None:
                return False
            if not _above(_busy(g), cfg.link_downshift_min_busy, _is_showing(hist, "link_downshift", idx), cfg):
                return False
            cur, mx = g.pcie.gen_current, g.pcie.gen_max
            wcur, wmax = g.pcie.width_current, g.pcie.width_max
            gen_bad = cur is not None and mx is not None and cur <= mx - 2
            width_bad = wcur is not None and wmax is not None and wmax > 0 and wcur <= wmax / 2
            return bool(gen_bad or width_bad)

        def link_factory() -> Insight:
            pcie = gpu.pcie
            label = pcie.label if pcie else "—"
            max_label = pcie.max_label if pcie else "—"
            theo_cur = 0.0
            theo_max = 0.0
            if pcie and pcie.gen_current and pcie.width_current:
                theo_cur = pcie_theoretical_gbps(pcie.gen_current, pcie.width_current)
                theo_max = pcie.theoretical_gbps or 0.0
            return Insight(
                "warning",
                "link_downshift",
                (
                    f"GPU {idx} is busy but the PCIe link is {label} (max {max_label}). "
                    "This is not idle ASPM — check the slot, bifurcation, and riser. "
                    f"Throughput is capped at ~{theo_cur:.1f} instead of {theo_max:.1f} GB/s."
                ),
                idx,
                "high",
                _hold(hist, snapshot, link_pred),
            )

        _emit(
            out,
            hist,
            snapshot,
            link_pred,
            cfg.insight_hold_samples,
            cfg,
            "link_downshift",
            idx,
            link_factory,
        )

        def headroom_pred(s: Snapshot) -> bool:
            g = _gpu(s, idx)
            if g is None or g.is_thermal_throttle or g.is_power_throttle:
                return False
            latched = _is_showing(hist, "vram_headroom", idx)
            return _below(g.vram_pct, cfg.vram_headroom_pct, latched, cfg) and _above(
                _busy(g), cfg.gpu_util_high_pct, latched, cfg
            )

        _emit(
            out,
            hist,
            snapshot,
            headroom_pred,
            2,
            cfg,
            "vram_headroom",
            idx,
            lambda: Insight(
                "info",
                "vram_headroom",
                (
                    f"GPU {idx} has {format_bytes(gpu.memory_free)} VRAM free at high "
                    "busy. Training: you can likely raise batch. Inference: you can "
                    "likely raise concurrency; do not blindly raise context (KV grows "
                    "linearly)."
                ),
                idx,
                "medium",
                _hold(hist, snapshot, headroom_pred),
            ),
        )
        return out

    def _cluster_rules(
        self, snapshot: Snapshot, hist: tuple[Snapshot, ...], cfg: Config
    ) -> list[Insight]:
        def pred(s: Snapshot) -> bool:
            return _imbalance(s, cfg) is not None

        out: list[Insight] = []

        def factory() -> Insight:
            found = _imbalance(snapshot, cfg)
            if found is None:
                previous = _last_insight(hist, "gpu_imbalance", None)
                if previous is not None:
                    return previous
                return Insight("warning", "gpu_imbalance", "Multi-GPU imbalance.", None, "high", 1)
            delta, hot, cold, bh, bc = found
            return Insight(
                "warning",
                "gpu_imbalance",
                (
                    f"Multi-GPU imbalance of {delta:.0f} pp "
                    f"(GPU {hot} {format_pct(bh)} vs GPU {cold} {format_pct(bc)}). "
                    "Check the data-parallel split, pipeline bubbles, or NVLink/PCIe P2P. "
                    "One quiet card with no shared job is not imbalance."
                ),
                None,
                "high",
                _hold(hist, snapshot, pred),
            )

        _emit(out, hist, snapshot, pred, cfg.insight_hold_samples, cfg, "gpu_imbalance", None, factory)
        return out

    def _idle(self, snapshot: Snapshot, hist: tuple[Snapshot, ...], cfg: Config) -> Insight | None:
        def pred(s: Snapshot) -> bool:
            if not s.gpus:
                return False
            if any(compute_pids(g) for g in s.gpus):
                return False
            latched = _is_showing(hist, "idle", None)
            return all(_below(_busy(g) or 0.0, 20.0, latched, cfg) for g in s.gpus)

        # A real workload should retire the idle banner immediately.
        if not pred(snapshot) and any(
            compute_pids(g) or (_busy(g) or 0) >= 20 for g in snapshot.gpus
        ):
            return None

        out: list[Insight] = []
        _emit(
            out,
            hist,
            snapshot,
            pred,
            2,
            cfg,
            "idle",
            None,
            lambda: Insight(
                "info",
                "idle",
                "No active CUDA workload detected.",
                None,
                "medium",
                _hold(hist, snapshot, pred),
            ),
        )
        return out[0] if out else None


def _fire(
    hist: tuple[Snapshot, ...],
    current: Snapshot,
    pred: Predicate,
    n: int,
    cfg: Config,
    code: str,
    gpu_index: int | None,
) -> bool:
    hold = _hold(hist, current, pred)
    if hold >= n:
        return True
    age_n, started = _display_streak(hist, code, gpu_index)
    if age_n == 0:
        return False
    age_s = 0.0 if started is None else max(0.0, current.timestamp - started)
    miss_n, miss_s = _miss_streak(hist, current, pred)
    # Unit tests reuse one timestamp; live ticks advance. Prefer wall clock
    # when it moves so a 0.1 s interval does not make an 8-sample dwell 0.8 s.
    if age_s <= 1e-6:
        if age_n < cfg.insight_min_display_samples:
            return True
        return miss_n < cfg.insight_clear_samples
    if age_s < cfg.insight_min_display_s:
        return True
    return miss_s < cfg.insight_clear_s


def _display_streak(
    hist: tuple[Snapshot, ...], code: str, gpu_index: int | None
) -> tuple[int, float | None]:
    age = 0
    started: float | None = None
    for snap in reversed(hist):
        if any(i.code == code and i.gpu_index == gpu_index for i in snap.insights):
            age += 1
            started = snap.timestamp
        else:
            break
    return age, started


def _display_age(hist: tuple[Snapshot, ...], code: str, gpu_index: int | None) -> int:
    return _display_streak(hist, code, gpu_index)[0]


def _is_showing(hist: tuple[Snapshot, ...], code: str, gpu_index: int | None) -> bool:
    if not hist:
        return False
    return any(i.code == code and i.gpu_index == gpu_index for i in hist[-1].insights)


def _last_insight(hist: tuple[Snapshot, ...], code: str, gpu_index: int | None) -> Insight | None:
    for snap in reversed(hist):
        for item in snap.insights:
            if item.code == code and item.gpu_index == gpu_index:
                return item
    return None


def _emit(
    out: list[Insight],
    hist: tuple[Snapshot, ...],
    current: Snapshot,
    pred: Predicate,
    n: int,
    cfg: Config,
    code: str,
    gpu_index: int | None,
    factory: Callable[[], Insight],
) -> None:
    if not _fire(hist, current, pred, n, cfg, code, gpu_index):
        return
    previous = _last_insight(hist, code, gpu_index)
    # Freeze the sentence while it is on screen so percentages do not rewrite
    # mid-read. Live numbers live on the GPU cards.
    if previous is not None and _display_age(hist, code, gpu_index) > 0:
        out.append(previous)
        return
    if pred(current):
        out.append(factory())
        return
    out.append(previous if previous is not None else factory())


def _emit_exclusive(
    out: list[Insight],
    hist: tuple[Snapshot, ...],
    current: Snapshot,
    cfg: Config,
    gpu_index: int | None,
    choices: Sequence[tuple[Predicate, int, str, Callable[[], Insight]]],
) -> None:
    """Keep a latched diagnosis until it clears; do not let a sibling steal the slot."""
    for pred, n, code, factory in choices:
        if _is_showing(hist, code, gpu_index) and _fire(
            hist, current, pred, n, cfg, code, gpu_index
        ):
            _emit(out, hist, current, pred, n, cfg, code, gpu_index, factory)
            return
    for pred, n, code, factory in choices:
        if _fire(hist, current, pred, n, cfg, code, gpu_index):
            _emit(out, hist, current, pred, n, cfg, code, gpu_index, factory)
            return


def _hold(hist: tuple[Snapshot, ...], current: Snapshot, pred: Predicate) -> int:
    count = 0
    for snap in reversed((*hist, current)):
        if pred(snap):
            count += 1
        else:
            break
    return count


def _miss_streak(hist: tuple[Snapshot, ...], current: Snapshot, pred: Predicate) -> tuple[int, float]:
    count = 0
    oldest = current.timestamp
    for snap in reversed((*hist, current)):
        if not pred(snap):
            count += 1
            oldest = snap.timestamp
        else:
            break
    return count, max(0.0, current.timestamp - oldest)


def _above(value: float | None, enter: float, latched: bool, cfg: Config) -> bool:
    if value is None:
        return False
    band = cfg.insight_hysteresis_pct if latched else 0.0
    return value >= enter - band


def _below(value: float | None, enter: float, latched: bool, cfg: Config) -> bool:
    if value is None:
        return False
    band = cfg.insight_hysteresis_pct if latched else 0.0
    return value < enter + band


def _at_most(value: float | None, enter: float, latched: bool, cfg: Config) -> bool:
    if value is None:
        return False
    band = cfg.insight_hysteresis_pct if latched else 0.0
    return value <= enter + band


def _suppress(insights: list[Insight]) -> list[Insight]:
    throttled = {i.gpu_index for i in insights if i.code in _THROTTLE_CODES}
    blocked_headroom = {i.gpu_index for i in insights if i.code in {"vram_critical", "offload_tax", *_THROTTLE_CODES}}
    kept: list[Insight] = []
    for item in insights:
        if item.gpu_index in throttled and item.code in {"vram_headroom", "mem_bandwidth_bound", "compute_bound"}:
            continue
        if item.code == "vram_headroom" and item.gpu_index in blocked_headroom:
            continue
        kept.append(item)
    return kept


def _gpu(snapshot: Snapshot, index: int) -> GPUState | None:
    for gpu in snapshot.gpus:
        if gpu.index == index:
            return gpu
    return None


def _vram_pct(snapshot: Snapshot, index: int) -> float | None:
    gpu = _gpu(snapshot, index)
    return None if gpu is None else gpu.vram_pct


def _display_only(gpu: GPUState) -> bool:
    return bool(gpu.processes) and not compute_pids(gpu)


def _busy(gpu: GPUState) -> float | None:
    """NVML GPU busy — stabler than a GPM 100 ms SM sample for latching copy."""
    return gpu.utilization_gpu


def _dram(gpu: GPUState) -> float | None:
    return gpu.utilization_memory


def _pcie_busy_now(gpu: GPUState, cfg: Config) -> bool:
    link = gpu.pcie
    if link is not None:
        if link.tx_util_pct is not None or link.rx_util_pct is not None:
            return max(link.tx_util_pct or 0.0, link.rx_util_pct or 0.0) >= cfg.pcie_util_high_pct
        return max(link.tx_gbps or 0.0, link.rx_gbps or 0.0) >= cfg.pcie_busy_gbps
    if gpu.gpm is not None and (gpu.gpm.pcie_tx_mibps is not None or gpu.gpm.pcie_rx_mibps is not None):
        mib = max(gpu.gpm.pcie_tx_mibps or 0.0, gpu.gpm.pcie_rx_mibps or 0.0)
        gbps = (mib * 1024 * 1024) / 1_000_000_000
        return gbps >= cfg.pcie_busy_gbps
    return False


def _ram_rising(snapshot: Snapshot, hist: tuple[Snapshot, ...], cfg: Config) -> bool:
    if not hist or snapshot.system.ram_used is None or hist[-1].system.ram_used is None:
        return False
    return (snapshot.system.ram_used - hist[-1].system.ram_used) >= cfg.ram_rising_bytes


def _imbalance(snapshot: Snapshot, cfg: Config) -> tuple[float, int, int, float, float] | None:
    utils = [(g.index, _busy(g)) for g in snapshot.gpus if _busy(g) is not None]
    if len(utils) < 2:
        return None
    hot = max(utils, key=lambda item: item[1])
    cold = min(utils, key=lambda item: item[1])
    delta = float(hot[1]) - float(cold[1])
    if delta < cfg.imbalance_pct:
        return None
    hot_gpu = _gpu(snapshot, hot[0])
    cold_gpu = _gpu(snapshot, cold[0])
    if hot_gpu is None or cold_gpu is None:
        return None
    shared = {p.name.rsplit("/", 1)[-1] for p in compute_pids(hot_gpu)} & {
        p.name.rsplit("/", 1)[-1] for p in compute_pids(cold_gpu)
    }
    vram_delta = abs((hot_gpu.vram_pct or 0) - (cold_gpu.vram_pct or 0))
    power_delta = abs((hot_gpu.power_pct or 0) - (cold_gpu.power_pct or 0))
    if not (shared or vram_delta >= cfg.vram_imbalance_pct or power_delta >= cfg.power_imbalance_pct):
        return None
    return delta, hot[0], cold[0], float(hot[1]), float(cold[1])


