"""Factories for immutable metric objects."""

from __future__ import annotations

from soryn.models.metrics import (
    GPUState,
    HostInfo,
    PCIeLink,
    Snapshot,
    SystemState,
)


def make_pcie(**overrides: object) -> PCIeLink:
    base = dict(
        gen_current=4,
        gen_max=4,
        width_current=16,
        width_max=16,
        tx_kbps=0,
        rx_kbps=0,
        replay_counter=0,
    )
    base.update(overrides)
    return PCIeLink(**base)  # type: ignore[arg-type]


def make_gpu(index: int = 0, **overrides: object) -> GPUState:
    base: dict[str, object] = dict(
        index=index,
        name="NVIDIA GeForce RTX 4090",
        uuid=f"GPU-{index}",
        utilization_gpu=10.0,
        utilization_memory=5.0,
        memory_used=4 * 1024**3,
        memory_total=24 * 1024**3,
        memory_free=20 * 1024**3,
        memory_reserved=0,
        power_draw_w=80.0,
        power_limit_w=450.0,
        temperature_c=45,
        temp_slowdown_c=83,
        temp_shutdown_c=90,
        clock_sm_mhz=2100,
        clock_mem_mhz=10501,
        clock_sm_max_mhz=2520,
        clock_mem_max_mhz=10501,
        pcie=make_pcie(),
        processes=(),
    )
    base.update(overrides)
    return GPUState(**base)  # type: ignore[arg-type]


def make_system(**overrides: object) -> SystemState:
    base: dict[str, object] = dict(
        hostname="lab",
        cpu_percent=12.0,
        cpu_per_core=(10.0, 14.0),
        load_avg=(0.4, 0.5, 0.6),
        ram_total=64 * 1024**3,
        ram_used=20 * 1024**3,
        ram_available=44 * 1024**3,
        swap_total=8 * 1024**3,
        swap_used=0,
        disk_read_bps=1_000_000.0,
        disk_write_bps=100_000.0,
    )
    base.update(overrides)
    return SystemState(**base)  # type: ignore[arg-type]


def make_snapshot(*, gpus: tuple[GPUState, ...] | None = None, **overrides: object) -> Snapshot:
    gpu_tuple = gpus if gpus is not None else (make_gpu(),)
    base: dict[str, object] = dict(
        timestamp=1_700_000_000.0,
        host=HostInfo(
            hostname="lab",
            driver_version="560.35",
            cuda_version="12.6",
            gpu_count=len(gpu_tuple),
            nvml_available=True,
        ),
        gpus=gpu_tuple,
        system=make_system(),
        insights=(),
        errors=(),
    )
    base.update(overrides)
    return Snapshot(**base)  # type: ignore[arg-type]


def busy_pcie_kbps(gbps: float) -> int:
    """Inverse of ``kbps_to_gbps``."""
    return int(gbps * 1_000_000_000 / 1024)
