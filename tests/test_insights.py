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


def test_insight_stays_visible_long_enough_to_read() -> None:
    from dataclasses import replace

    cfg = Config(insight_min_display_samples=8, insight_clear_samples=5)
    engine = InsightEngine(cfg)
    hot = make_snapshot(gpus=(make_gpu(utilization_gpu=90, utilization_memory=85),))
    cold = make_snapshot(gpus=(make_gpu(utilization_gpu=10, utilization_memory=5),))
    fired = engine.evaluate(hot, (hot,))
    assert "mem_bandwidth_bound" in codes(fired)
    msg = next(i.message for i in fired if i.code == "mem_bandwidth_bound")
    sticky = replace(hot, insights=fired)
    still = engine.evaluate(cold, (hot, sticky))
    assert "mem_bandwidth_bound" in codes(still)
    kept = next(i.message for i in still if i.code == "mem_bandwidth_bound")
    assert kept == msg


def test_insight_sentence_freezes_while_latched() -> None:
    from dataclasses import replace

    engine = InsightEngine()
    hot = make_snapshot(gpus=(make_gpu(utilization_gpu=90, utilization_memory=85),))
    hotter = make_snapshot(gpus=(make_gpu(utilization_gpu=99, utilization_memory=99),))
    fired = engine.evaluate(hot, (hot,))
    msg = next(i.message for i in fired if i.code == "mem_bandwidth_bound")
    sticky = replace(hot, insights=fired)
    again = engine.evaluate(hotter, (hot, sticky))
    kept = next(i.message for i in again if i.code == "mem_bandwidth_bound")
    assert kept == msg
    assert "99" not in kept


def test_insight_clears_after_dwell_and_hysteresis() -> None:
    from dataclasses import replace

    cfg = Config(insight_min_display_samples=3, insight_clear_samples=2)
    engine = InsightEngine(cfg)
    hot = make_snapshot(gpus=(make_gpu(utilization_gpu=90, utilization_memory=85),))
    cold = make_snapshot(gpus=(make_gpu(utilization_gpu=10, utilization_memory=5),))
    shown = replace(hot, insights=engine.evaluate(hot, (hot,)))
    s1 = replace(cold, insights=engine.evaluate(cold, (hot, shown)))
    s2 = replace(cold, insights=engine.evaluate(cold, (shown, s1)))
    gone = engine.evaluate(cold, (shown, s1, s2))
    assert "mem_bandwidth_bound" not in codes(gone)


def test_insight_dwell_uses_wall_clock_when_timestamps_advance() -> None:
    from dataclasses import replace

    cfg = Config(
        insight_min_display_s=8.0,
        insight_clear_s=4.0,
        insight_min_display_samples=2,
        insight_clear_samples=1,
    )
    engine = InsightEngine(cfg)
    t0 = 1_700_000_000.0
    hot = make_snapshot(timestamp=t0, gpus=(make_gpu(utilization_gpu=90, utilization_memory=85),))
    shown = replace(hot, insights=engine.evaluate(hot, (hot,)))
    hist = [shown]
    # Three cold seconds is enough to clear on sample counts (clear_samples=1)
    # but not on wall-clock dwell.
    for i in range(1, 4):
        cold = make_snapshot(
            timestamp=t0 + i,
            gpus=(make_gpu(utilization_gpu=10, utilization_memory=5),),
        )
        insights = engine.evaluate(cold, tuple(hist))
        assert "mem_bandwidth_bound" in codes(insights)
        hist.append(replace(cold, insights=insights))

    # After 8 s on screen + 4 s missed, the diagnosis may retire.
    late_hist = list(hist)
    for i in range(4, 13):
        cold = make_snapshot(
            timestamp=t0 + i,
            gpus=(make_gpu(utilization_gpu=10, utilization_memory=5),),
        )
        insights = engine.evaluate(cold, tuple(late_hist[-8:]))
        late_hist.append(replace(cold, insights=insights))
    gone = engine.evaluate(
        make_snapshot(timestamp=t0 + 13, gpus=(make_gpu(utilization_gpu=10, utilization_memory=5),)),
        tuple(late_hist[-8:]),
    )
    assert "mem_bandwidth_bound" not in codes(gone)


def test_schmitt_band_holds_near_threshold() -> None:
    from dataclasses import replace

    cfg = Config(insight_min_display_s=2.0, insight_clear_s=1.0, insight_hysteresis_pct=10.0)
    engine = InsightEngine(cfg)
    t0 = 1_700_000_000.0
    hot = make_snapshot(timestamp=t0, gpus=(make_gpu(utilization_gpu=90, utilization_memory=85),))
    shown = replace(hot, insights=engine.evaluate(hot, (hot,)))
    # 75/65 is below the enter line (80/70) but inside the 10 pp exit band.
    hist = [shown]
    for i in range(1, 6):
        warm = make_snapshot(
            timestamp=t0 + i,
            gpus=(make_gpu(utilization_gpu=75, utilization_memory=65),),
        )
        insights = engine.evaluate(warm, tuple(hist))
        assert "mem_bandwidth_bound" in codes(insights)
        hist.append(replace(warm, insights=insights))


def test_latched_insight_is_not_stolen_by_sibling() -> None:
    from dataclasses import replace

    engine = InsightEngine()
    compute = make_snapshot(gpus=(make_gpu(utilization_gpu=90, utilization_memory=20),))
    shown = replace(compute, insights=engine.evaluate(compute, (compute,)))
    assert "compute_bound" in codes(shown.insights)
    jumped = make_snapshot(gpus=(make_gpu(utilization_gpu=90, utilization_memory=85),))
    mid = replace(jumped, insights=engine.evaluate(jumped, (compute, shown)))
    still = engine.evaluate(jumped, (shown, mid))
    assert "compute_bound" in codes(still)
    assert "mem_bandwidth_bound" not in codes(still)
