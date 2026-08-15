from soryn.collectors.insights import InsightEngine
from soryn.config import Config
from soryn.models.metrics import GPUProcess
from tests.conftest import busy_pcie_kbps, make_gpu, make_pcie, make_snapshot, make_system


def codes(snapshot_or_insights: object) -> set[str]:
    if hasattr(snapshot_or_insights, "insights"):
        return {i.code for i in snapshot_or_insights.insights}  # type: ignore[attr-defined]
    return {i.code for i in snapshot_or_insights}  # type: ignore[union-attr]


def held(snap, n: int = 2):
    hist = tuple(snap for _ in range(n - 1))
    return InsightEngine().evaluate(snap, hist)


def test_memory_bandwidth_bound() -> None:
    snap = make_snapshot(gpus=(make_gpu(utilization_gpu=90, utilization_memory=85),))
    assert "mem_bandwidth_bound" not in codes(InsightEngine().evaluate(snap))
    insights = held(snap, 2)
    assert "mem_bandwidth_bound" in codes(insights)
    msg = next(i.message for i in insights if i.code == "mem_bandwidth_bound")
    assert "looks" in msg
    assert "MFU" in msg
    assert "sequence length" not in msg.lower()


def test_transfer_one_sample_is_not_enough() -> None:
    pcie = make_pcie(tx_kbps=busy_pcie_kbps(8.0))
    snap = make_snapshot(
        gpus=(make_gpu(utilization_gpu=10, pcie=pcie),),
        system=make_system(disk_read_bps=200 * 1024 * 1024),
    )
    assert "transfer_bound" not in codes(InsightEngine().evaluate(snap))


def test_transfer_bound_after_three_samples() -> None:
    pcie = make_pcie(tx_kbps=busy_pcie_kbps(8.0))
    snap = make_snapshot(
        gpus=(make_gpu(utilization_gpu=10, pcie=pcie),),
        system=make_system(disk_read_bps=200 * 1024 * 1024),
    )
    assert "transfer_bound" in codes(held(snap, 3))


def test_offload_does_not_fire_on_first_sample() -> None:
    pcie = make_pcie(tx_kbps=busy_pcie_kbps(6.0))
    snap = make_snapshot(
        gpus=(make_gpu(memory_used=22 * 1024**3, memory_free=2 * 1024**3, pcie=pcie),),
        system=make_system(ram_used=20 * 1024**3),
    )
    assert "offload_tax" not in codes(InsightEngine().evaluate(snap))


def test_offload_tax_on_third_sample_with_rising_ram() -> None:
    pcie = make_pcie(tx_kbps=busy_pcie_kbps(6.0))

    def snap(ram: int):
        return make_snapshot(
            gpus=(make_gpu(memory_used=22 * 1024**3, memory_free=2 * 1024**3, pcie=pcie),),
            system=make_system(ram_used=ram),
        )

    s0 = snap(20 * 1024**3)
    s1 = snap(20 * 1024**3 + 100 * 1024**2)
    s2 = snap(21 * 1024**3)
    assert "offload_tax" not in codes(InsightEngine().evaluate(s1, (s0,)))
    assert "offload_tax" in codes(InsightEngine().evaluate(s2, (s0, s1)))


def test_vram_critical_needs_two_samples() -> None:
    snap = make_snapshot(
        gpus=(make_gpu(memory_used=23 * 1024**3, memory_free=1 * 1024**3, memory_total=24 * 1024**3),)
    )
    assert "vram_critical" not in codes(InsightEngine().evaluate(snap))
    assert "vram_critical" in codes(held(snap, 2))


def test_imbalance_requires_shared_job() -> None:
    snap = make_snapshot(
        gpus=(
            make_gpu(0, utilization_gpu=95, processes=(GPUProcess(1, "python", 8 * 1024**3),)),
            make_gpu(1, utilization_gpu=10, processes=()),
        )
    )
    assert "gpu_imbalance" not in codes(held(snap, 3))


def test_imbalance_with_shared_ranks() -> None:
    snap = make_snapshot(
        gpus=(
            make_gpu(0, utilization_gpu=95, processes=(GPUProcess(1, "torchrun", 8 * 1024**3),)),
            make_gpu(1, utilization_gpu=40, processes=(GPUProcess(2, "torchrun", 8 * 1024**3),)),
        )
    )
    assert "gpu_imbalance" in codes(held(snap, 3))


def test_no_imbalance_when_close() -> None:
    snap = make_snapshot(
        gpus=(
            make_gpu(0, utilization_gpu=80),
            make_gpu(1, utilization_gpu=78),
        )
    )
    assert "gpu_imbalance" not in codes(held(snap, 3))


def test_thermal_and_power_throttle() -> None:
    thermal = InsightEngine().evaluate(
        make_snapshot(gpus=(make_gpu(throttle_reasons=("hw_thermal",), temperature_c=84),))
    )
    assert "thermal_throttle" in codes(thermal)
    power = InsightEngine().evaluate(
        make_snapshot(gpus=(make_gpu(throttle_reasons=("sw_power_cap",), power_draw_w=450),))
    )
    assert "power_throttle" in codes(power)


def test_thermal_suppresses_headroom() -> None:
    snap = make_snapshot(
        gpus=(
            make_gpu(
                utilization_gpu=90,
                utilization_memory=20,
                memory_used=8 * 1024**3,
                memory_free=16 * 1024**3,
                throttle_reasons=("hw_thermal",),
            ),
        )
    )
    insights = held(snap, 2)
    assert "thermal_throttle" in codes(insights)
    assert "vram_headroom" not in codes(insights)
    assert "compute_bound" not in codes(insights)


def test_vram_headroom_copy_splits_train_and_infer() -> None:
    snap = make_snapshot(
        gpus=(
            make_gpu(
                utilization_gpu=90,
                utilization_memory=50,
                memory_used=8 * 1024**3,
                memory_free=16 * 1024**3,
            ),
        )
    )
    msg = next(i.message for i in held(snap, 2) if i.code == "vram_headroom")
    assert "Training" in msg
    assert "Inference" in msg
    assert "sequence length" not in msg.lower()


def test_compute_bound() -> None:
    snap = make_snapshot(gpus=(make_gpu(utilization_gpu=90, utilization_memory=20),))
    assert "compute_bound" not in codes(InsightEngine().evaluate(snap))
    assert "compute_bound" in codes(held(snap, 2))


def test_cpu_starved() -> None:
    snap = make_snapshot(
        gpus=(
            make_gpu(
                utilization_gpu=5,
                pcie=make_pcie(tx_kbps=0, rx_kbps=0),
                processes=(GPUProcess(9, "python", 4 * 1024**3),),
            ),
        ),
        system=make_system(cpu_percent=80),
    )
    assert "cpu_starved" not in codes(InsightEngine().evaluate(snap))
    assert "cpu_starved" in codes(held(snap, 3))


def test_link_downshift() -> None:
    pcie = make_pcie(gen_current=1, gen_max=5, width_current=16, width_max=16, tx_kbps=0)
    snap = make_snapshot(gpus=(make_gpu(utilization_gpu=80, pcie=pcie),))
    assert "link_downshift" not in codes(InsightEngine().evaluate(snap))
    assert "link_downshift" in codes(held(snap, 3))


def test_link_downshift_false_when_idle() -> None:
    pcie = make_pcie(gen_current=1, gen_max=5, width_current=16, width_max=16)
    snap = make_snapshot(gpus=(make_gpu(utilization_gpu=5, pcie=pcie),))
    assert "link_downshift" not in codes(held(snap, 3))


def test_idle_when_empty() -> None:
    snap = make_snapshot(gpus=(make_gpu(utilization_gpu=1, processes=()),))
    assert "idle" not in codes(InsightEngine().evaluate(snap))
    assert "idle" in codes(held(snap, 2))


def test_nvml_unavailable() -> None:
    from soryn.models.metrics import HostInfo

    snap = make_snapshot(gpus=(), host=HostInfo(hostname="lab", gpu_count=0, nvml_available=False))
    insights = InsightEngine().evaluate(snap)
    assert "nvml_unavailable" in codes(insights)


def test_w1_idle_desktop_is_not_a_workload() -> None:
    pcie = make_pcie(gen_current=1, gen_max=5, tx_kbps=busy_pcie_kbps(0.05), rx_kbps=0)
    snap = make_snapshot(
        gpus=(
            make_gpu(
                utilization_gpu=8,
                utilization_memory=5,
                memory_used=int(0.1 * 24 * 1024**3),
                memory_free=int(0.9 * 24 * 1024**3),
                pcie=pcie,
                processes=(
                    GPUProcess(2155, "chrome", 300 * 1024**2, "compute"),
                    GPUProcess(1564, "Hyprland", 120 * 1024**2, "graphics"),
                    GPUProcess(4371, "kitty", 28 * 1024**2, "graphics"),
                ),
            ),
        )
    )
    first = InsightEngine().evaluate(snap)
    assert "offload_tax" not in codes(first)
    assert "transfer_bound" not in codes(first)
    assert "link_downshift" not in codes(first)
    second = InsightEngine().evaluate(snap, (snap,))
    assert "idle" in codes(second)


def test_thresholds_come_from_config() -> None:
    cfg = Config(gpu_util_high_pct=99, mem_ctrl_high_pct=99)
    snap = make_snapshot(gpus=(make_gpu(utilization_gpu=90, utilization_memory=85),))
    insights = InsightEngine(cfg).evaluate(snap, (snap,))
    assert "mem_bandwidth_bound" not in codes(insights)
