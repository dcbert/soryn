"""Immutable metric types produced by collectors and consumed by the UI."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from soryn.formatters import format_ratio
from soryn.pcie import kbps_to_gbps, link_label, pcie_theoretical_gbps, pcie_util_pct

InsightSeverity = Literal["info", "warning", "critical"]
InsightConfidence = Literal["high", "medium"]
P2PKind = Literal["nvlink", "pcie_p2p", "host", "unknown"]


@dataclass(frozen=True)
class CollectionError:
    """A per-source failure that did not abort the rest of the sample."""

    source: str
    message: str


@dataclass(frozen=True)
class GPUProcess:
    pid: int
    name: str
    vram_used_bytes: int | None
    kind: str = "compute"  # compute | graphics | mps
    sm_util: float | None = None  # windowed; None if NVML did not report it


@dataclass(frozen=True)
class PCIeLink:
    gen_current: int | None = None
    gen_max: int | None = None
    width_current: int | None = None
    width_max: int | None = None
    tx_kbps: int | None = None
    rx_kbps: int | None = None
    replay_counter: int | None = None

    @property
    def theoretical_gbps(self) -> float | None:
        # Prefer the device+slot maximum. Current gen/width often downshifts
        # to Gen1/2 while idle (ASPM), which would inflate utilisation %.
        gen = self.gen_max or self.gen_current
        width = self.width_max or self.width_current
        if gen and width:
            value = pcie_theoretical_gbps(gen, width)
            return value if value > 0 else None
        return None

    @property
    def tx_gbps(self) -> float | None:
        return None if self.tx_kbps is None else kbps_to_gbps(self.tx_kbps)

    @property
    def rx_gbps(self) -> float | None:
        return None if self.rx_kbps is None else kbps_to_gbps(self.rx_kbps)

    @property
    def tx_util_pct(self) -> float | None:
        return pcie_util_pct(self.tx_gbps, self.theoretical_gbps)

    @property
    def rx_util_pct(self) -> float | None:
        return pcie_util_pct(self.rx_gbps, self.theoretical_gbps)

    @property
    def label(self) -> str:
        return link_label(self.gen_current, self.width_current)

    @property
    def max_label(self) -> str:
        return link_label(self.gen_max, self.width_max)


@dataclass(frozen=True)
class GPMState:
    """NVML GPM delta. ``available`` means the probe succeeded, not that values exist."""

    available: bool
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
    kind: P2PKind = "unknown"


@dataclass(frozen=True)
class GPUState:
    index: int
    name: str
    uuid: str = ""
    utilization_gpu: float | None = None
    utilization_memory: float | None = None  # memory-controller / DRAM activity
    memory_used: int | None = None
    memory_total: int | None = None
    memory_free: int | None = None
    memory_reserved: int | None = None
    bar1_used: int | None = None
    bar1_total: int | None = None
    power_draw_w: float | None = None
    power_limit_w: float | None = None
    temperature_c: int | None = None
    temp_slowdown_c: int | None = None
    temp_shutdown_c: int | None = None
    clock_sm_mhz: int | None = None
    clock_mem_mhz: int | None = None
    clock_sm_max_mhz: int | None = None
    clock_mem_max_mhz: int | None = None
    throttle_reasons: tuple[str, ...] = ()
    pcie: PCIeLink | None = None
    processes: tuple[GPUProcess, ...] = ()
    fan_speed_pct: int | None = None
    gpm: GPMState | None = None
    p2p: tuple[P2PEdge, ...] = ()
    mig_enabled: bool = False
    parent_index: int | None = None
    mig_id: int | None = None
    ecc_enabled: bool | None = None
    ecc_sbe: int | None = None
    ecc_dbe: int | None = None
    retired_pages: int | None = None
    errors: tuple[CollectionError, ...] = ()

    @property
    def vram_pct(self) -> float | None:
        return format_ratio(self.memory_used, self.memory_total)

    @property
    def power_pct(self) -> float | None:
        return format_ratio(self.power_draw_w, self.power_limit_w)

    @property
    def is_throttling(self) -> bool:
        return any(reason != "gpu_idle" for reason in self.throttle_reasons)

    @property
    def is_thermal_throttle(self) -> bool:
        return any("thermal" in reason for reason in self.throttle_reasons)

    @property
    def is_power_throttle(self) -> bool:
        return any(reason in {"sw_power_cap", "hw_power_brake"} for reason in self.throttle_reasons)

    @property
    def is_hw_slowdown(self) -> bool:
        return "hw_slowdown" in self.throttle_reasons and not self.is_thermal_throttle

    @property
    def sm_or_busy(self) -> float | None:
        if self.gpm is not None and self.gpm.sm_activity is not None:
            return self.gpm.sm_activity
        return self.utilization_gpu

    @property
    def dram_or_ctrl(self) -> float | None:
        if self.gpm is not None and self.gpm.dram is not None:
            return self.gpm.dram
        return self.utilization_memory


@dataclass(frozen=True)
class SystemState:
    hostname: str
    cpu_percent: float | None = None
    cpu_per_core: tuple[float, ...] = ()
    load_avg: tuple[float, float, float] | None = None
    ram_total: int | None = None
    ram_used: int | None = None
    ram_available: int | None = None
    swap_total: int | None = None
    swap_used: int | None = None
    disk_read_bps: float | None = None
    disk_write_bps: float | None = None
    errors: tuple[CollectionError, ...] = ()

    @property
    def ram_pct(self) -> float | None:
        return format_ratio(self.ram_used, self.ram_total)

    @property
    def swap_pct(self) -> float | None:
        return format_ratio(self.swap_used, self.swap_total)


@dataclass(frozen=True)
class HostInfo:
    hostname: str
    driver_version: str | None = None
    cuda_version: str | None = None
    gpu_count: int = 0
    nvml_available: bool = False
    gpm_available: bool = False


@dataclass(frozen=True)
class Insight:
    severity: InsightSeverity
    code: str
    message: str
    gpu_index: int | None = None
    confidence: InsightConfidence = "medium"
    hold_samples: int = 1


@dataclass(frozen=True)
class AppMetrics:
    """Numbers from an application hook (vLLM, etc.). Never inferred from NVML."""

    source: str
    tokens_per_s: float | None = None
    running: int | None = None
    waiting: int | None = None
    prompt_tokens_total: float | None = None
    generation_tokens_total: float | None = None


@dataclass(frozen=True)
class Snapshot:
    """One complete sample of host + GPU + derived insights."""

    timestamp: float
    host: HostInfo
    gpus: tuple[GPUState, ...] = ()
    system: SystemState = field(default_factory=lambda: SystemState(hostname=""))
    insights: tuple[Insight, ...] = ()
    errors: tuple[CollectionError, ...] = ()
    app: AppMetrics | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly dict. Computed PCIe fields are expanded."""
        payload = asdict(self)
        gpus: list[dict[str, Any]] = []
        for gpu, raw in zip(self.gpus, payload["gpus"], strict=True):
            if gpu.pcie is not None:
                raw["pcie"]["theoretical_gbps"] = gpu.pcie.theoretical_gbps
                raw["pcie"]["tx_gbps"] = gpu.pcie.tx_gbps
                raw["pcie"]["rx_gbps"] = gpu.pcie.rx_gbps
                raw["pcie"]["tx_util_pct"] = gpu.pcie.tx_util_pct
                raw["pcie"]["rx_util_pct"] = gpu.pcie.rx_util_pct
                raw["pcie"]["label"] = gpu.pcie.label
            raw["vram_pct"] = gpu.vram_pct
            raw["power_pct"] = gpu.power_pct
            gpus.append(raw)
        payload["gpus"] = gpus
        payload["system"]["ram_pct"] = self.system.ram_pct
        payload["system"]["swap_pct"] = self.system.swap_pct
        return payload
