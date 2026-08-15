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

        n_crit = max(2, min(cfg.insight_hold_samples, 2))
        if _fire(hist, snapshot, lambda s: _vram_pct(s, idx) is not None and _vram_pct(s, idx) >= cfg.vram_critical_pct, n_crit, cfg, "vram_critical", idx):
            hold = _hold(hist, snapshot, lambda s: _vram_pct(s, idx) is not None and _vram_pct(s, idx) >= cfg.vram_critical_pct)
            gpu_now = _gpu(snapshot, idx)
            out.append(
                Insight(
                    "critical",
                    "vram_critical",
                    (
                        f"GPU {idx} VRAM is {format_pct(_vram_pct(snapshot, idx))} full "
                        f"({format_bytes(gpu_now.memory_free if gpu_now else None)} free). "
                        "OOM or forced offload is imminent."
                    ),
                    idx,
                    "high",
                    hold,
                )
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

        if _fire(hist, snapshot, offload_pred, cfg.insight_hold_samples, cfg, "offload_tax", idx):
            if _ram_rising(snapshot, hist, cfg) or (snapshot.system.ram_pct or 0) >= cfg.ram_pressure_pct:
                hold = _hold(hist, snapshot, offload_pred)
                host_bit = "and rising host RAM" if _ram_rising(snapshot, hist, cfg) else "and high host RAM"
                g = gpu
                tx = g.pcie.tx_gbps if g.pcie else None
                rx = g.pcie.rx_gbps if g.pcie else None
                out.append(
                    Insight(
                        "critical",
                        "offload_tax",
                        (
                            f"Offloading signature on GPU {idx}: VRAM {format_pct(g.vram_pct)} "
                            f"with PCIe TX {format_gbps(tx)} / RX {format_gbps(rx)} for {hold}s "
                            f"{host_bit}. Expect a latency/throughput tax — reduce context, "
                            "batch, or offloaded layers, or add VRAM."
                        ),
                        idx,
                        "high",
                        hold,
                    )
                )

        def bw_pred(s: Snapshot) -> bool:
            g = _gpu(s, idx)
            if g is None:
                return False
            busy, dram = g.sm_or_busy, g.dram_or_ctrl
            return busy is not None and dram is not None and busy >= cfg.gpu_util_high_pct and dram >= cfg.mem_ctrl_high_pct

        def compute_pred(s: Snapshot) -> bool:
            g = _gpu(s, idx)
            if g is None or g.is_thermal_throttle or g.is_power_throttle:
                return False
            busy, dram = g.sm_or_busy, g.dram_or_ctrl
            return busy is not None and dram is not None and busy >= cfg.gpu_util_high_pct and dram < 40

        if _fire(hist, snapshot, bw_pred, 2, cfg, "mem_bandwidth_bound", idx):
            hold = _hold(hist, snapshot, bw_pred)
            tensor = gpu.gpm.tensor if gpu.gpm else None
            extra = ""
            if tensor is not None and tensor >= 40:
                extra = " Tensor pipe is also active — could be bandwidth-limited training/prefill rather than decode."
            out.append(
                Insight(
                    "warning",
                    "mem_bandwidth_bound",
                    (
                        f"GPU {idx} looks memory-bandwidth bound "
                        f"(busy {format_pct(gpu.sm_or_busy)} · DRAM/mem-ctrl {format_pct(gpu.dram_or_ctrl)}). "
                        "Typical of LLM decode at small batch — raise batch, use paged/"
                        "quantized KV, or more memory-efficient attention if you need "
                        f"throughput. This is not MFU.{extra}"
                    ),
                    idx,
                    "high",
                    hold,
                )
            )
        elif _fire(hist, snapshot, compute_pred, 2, cfg, "compute_bound", idx):
            hold = _hold(hist, snapshot, compute_pred)
            out.append(
                Insight(
                    "info",
                    "compute_bound",
                    (
                        f"GPU {idx} looks compute-bound "
                        f"(busy {format_pct(gpu.sm_or_busy)} · DRAM/mem-ctrl {format_pct(gpu.dram_or_ctrl)}). "
                        "Kernel/FLOPS limited — occupancy, precision, or a bigger/faster GPU can help. "
                        "Check Tensor pipe on the detail view."
                    ),
                    idx,
                    "medium" if gpu.gpm is None or gpu.gpm.dram is None else "high",
                    hold,
                )
            )

        def transfer_pred(s: Snapshot) -> bool:
            g = _gpu(s, idx)
            if g is None:
                return False
            busy = g.sm_or_busy
            if busy is None or busy > cfg.gpu_util_low_pct:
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
            busy = g.sm_or_busy
            if busy is None or busy > cfg.gpu_util_low_pct:
                return False
            if _pcie_busy_now(g, cfg):
                return False
            cpu = s.system.cpu_percent
            return cpu is not None and cpu >= cfg.cpu_starved_pct

        if _fire(hist, snapshot, transfer_pred, cfg.insight_hold_samples, cfg, "transfer_bound", idx):
            hold = _hold(hist, snapshot, transfer_pred)
            out.append(
                Insight(
                    "warning",
                    "transfer_bound",
                    (
                        f"GPU {idx} looks transfer / data-loader bound: compute idle "
                        f"({format_pct(gpu.sm_or_busy)}) while PCIe stays busy. Check DataLoader "
                        "workers, pin_memory, and storage I/O — not GPU FLOPS."
                    ),
                    idx,
                    "high",
                    hold,
                )
            )
        elif _fire(hist, snapshot, starved_pred, cfg.insight_hold_samples, cfg, "cpu_starved", idx):
            hold = _hold(hist, snapshot, starved_pred)
            out.append(
                Insight(
                    "warning",
                    "cpu_starved",
                    (
                        f"GPU {idx} looks starved by the host: CUDA process is present, GPU idle, "
                        f"PCIe quiet, CPU {format_pct(snapshot.system.cpu_percent)}. Tokenization, "
                        "the batcher, or Python callbacks are likely the wait — more GPU will not help."
                    ),
                    idx,
                    "high",
                    hold,
                )
            )

        def link_pred(s: Snapshot) -> bool:
            g = _gpu(s, idx)
            if g is None or g.pcie is None:
                return False
            busy = g.sm_or_busy
            if busy is None or busy < cfg.link_downshift_min_busy:
                return False
            cur, mx = g.pcie.gen_current, g.pcie.gen_max
            wcur, wmax = g.pcie.width_current, g.pcie.width_max
            gen_bad = cur is not None and mx is not None and cur <= mx - 2
            width_bad = wcur is not None and wmax is not None and wmax > 0 and wcur <= wmax / 2
            return bool(gen_bad or width_bad)

        if _fire(hist, snapshot, link_pred, cfg.insight_hold_samples, cfg, "link_downshift", idx):
            hold = _hold(hist, snapshot, link_pred)
            pcie = gpu.pcie
            assert pcie is not None
            theo_cur = (
                pcie_theoretical_gbps(pcie.gen_current, pcie.width_current or 0)
                if pcie.gen_current and pcie.width_current
                else 0.0
            )
            theo_max = pcie.theoretical_gbps or 0.0
            out.append(
                Insight(
                    "warning",
                    "link_downshift",
                    (
                        f"GPU {idx} is busy but the PCIe link is {pcie.label} (max {pcie.max_label}). "
                        "This is not idle ASPM — check the slot, bifurcation, and riser. "
                        f"Throughput is capped at ~{theo_cur:.1f} instead of {theo_max:.1f} GB/s."
                    ),
                    idx,
                    "high",
                    hold,
                )
            )

        def headroom_pred(s: Snapshot) -> bool:
            g = _gpu(s, idx)
            if g is None or g.is_thermal_throttle or g.is_power_throttle:
                return False
            vram, busy = g.vram_pct, g.sm_or_busy
            return (
                vram is not None
                and vram < cfg.vram_headroom_pct
                and busy is not None
                and busy >= cfg.gpu_util_high_pct
            )

        if _fire(hist, snapshot, headroom_pred, 2, cfg, "vram_headroom", idx):
            hold = _hold(hist, snapshot, headroom_pred)
            out.append(
                Insight(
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
                    hold,
                )
            )
        return out

    def _cluster_rules(
        self, snapshot: Snapshot, hist: tuple[Snapshot, ...], cfg: Config
    ) -> list[Insight]:
        def pred(s: Snapshot) -> bool:
            return _imbalance(s, cfg) is not None

        if not _fire(hist, snapshot, pred, cfg.insight_hold_samples, cfg, "gpu_imbalance", None):
            return []
        found = _imbalance(snapshot, cfg)
        if found is None:
            return []
        delta, hot, cold, bh, bc = found
        hold = _hold(hist, snapshot, pred)
        return [
            Insight(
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
                hold,
            )
        ]

    def _idle(self, snapshot: Snapshot, hist: tuple[Snapshot, ...], cfg: Config) -> Insight | None:
        def pred(s: Snapshot) -> bool:
            if not s.gpus:
                return False
            if any(compute_pids(g) for g in s.gpus):
                return False
            return all((g.sm_or_busy or 0) < 20 for g in s.gpus)

        if not _fire(hist, snapshot, pred, 2, cfg, "idle", None):
            return None
        return Insight("info", "idle", "No active CUDA workload detected.", None, "medium", _hold(hist, snapshot, pred))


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
    miss = _miss(hist, current, pred)
    if _was_firing(hist, code, gpu_index) and miss < cfg.insight_clear_samples:
        return True
    return False


def _hold(hist: tuple[Snapshot, ...], current: Snapshot, pred: Predicate) -> int:
    count = 0
    for snap in reversed((*hist, current)):
        if pred(snap):
            count += 1
        else:
            break
    return count


def _miss(hist: tuple[Snapshot, ...], current: Snapshot, pred: Predicate) -> int:
    count = 0
    for snap in reversed((*hist, current)):
        if not pred(snap):
            count += 1
        else:
            break
    return count


def _was_firing(hist: tuple[Snapshot, ...], code: str, gpu_index: int | None) -> bool:
    if not hist:
        return False
    return any(i.code == code and i.gpu_index == gpu_index for i in hist[-1].insights)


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


def _pcie_busy_now(gpu: GPUState, cfg: Config) -> bool:
    if gpu.gpm is not None and (gpu.gpm.pcie_tx_mibps is not None or gpu.gpm.pcie_rx_mibps is not None):
        mib = max(gpu.gpm.pcie_tx_mibps or 0.0, gpu.gpm.pcie_rx_mibps or 0.0)
        gbps = (mib * 1024 * 1024) / 1_000_000_000
        if gpu.pcie and gpu.pcie.theoretical_gbps:
            return (gbps / gpu.pcie.theoretical_gbps) * 100 >= cfg.pcie_util_high_pct
        return gbps >= cfg.pcie_busy_gbps
    link = gpu.pcie
    if link is None:
        return False
    if link.tx_util_pct is not None or link.rx_util_pct is not None:
        return max(link.tx_util_pct or 0.0, link.rx_util_pct or 0.0) >= cfg.pcie_util_high_pct
    return max(link.tx_gbps or 0.0, link.rx_gbps or 0.0) >= cfg.pcie_busy_gbps


def _ram_rising(snapshot: Snapshot, hist: tuple[Snapshot, ...], cfg: Config) -> bool:
    if not hist or snapshot.system.ram_used is None or hist[-1].system.ram_used is None:
        return False
    return (snapshot.system.ram_used - hist[-1].system.ram_used) >= cfg.ram_rising_bytes


def _imbalance(snapshot: Snapshot, cfg: Config) -> tuple[float, int, int, float, float] | None:
    utils = [(g.index, g.sm_or_busy) for g in snapshot.gpus if g.sm_or_busy is not None]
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


