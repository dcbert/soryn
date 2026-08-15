from dataclasses import FrozenInstanceError

import pytest

from soryn.models.metrics import GPUState
from tests.conftest import busy_pcie_kbps, make_gpu, make_pcie, make_snapshot


def test_snapshot_is_frozen() -> None:
    snap = make_snapshot()
    with pytest.raises(FrozenInstanceError):
        snap.host = snap.host  # type: ignore[misc]


def test_vram_and_power_pct() -> None:
    gpu = make_gpu(memory_used=12 * 1024**3, memory_total=24 * 1024**3, power_draw_w=225, power_limit_w=450)
    assert gpu.vram_pct == 50.0
    assert gpu.power_pct == 50.0


def test_theoretical_uses_max_not_idle_downshift() -> None:
    idle = make_pcie(gen_current=1, width_current=16, gen_max=4, width_max=16)
    active = make_pcie(gen_current=4, width_current=16, gen_max=4, width_max=16)
    assert idle.theoretical_gbps == active.theoretical_gbps
    assert idle.label == "Gen1 x16"
    assert idle.max_label == "Gen4 x16"


def test_pcie_derived_fields() -> None:
    link = make_pcie(tx_kbps=busy_pcie_kbps(3.9384615384), rx_kbps=0)
    assert link.label == "Gen4 x16"
    assert link.theoretical_gbps is not None
    assert 31.4 < link.theoretical_gbps < 31.6
    assert link.tx_gbps is not None
    assert abs(link.tx_gbps - 3.9384615384) < 1e-6
    assert link.tx_util_pct is not None
    assert 12.0 < link.tx_util_pct < 13.0


def test_throttle_helpers() -> None:
    assert make_gpu(throttle_reasons=("gpu_idle",)).is_throttling is False
    assert make_gpu(throttle_reasons=("hw_thermal",)).is_thermal_throttle is True
    assert make_gpu(throttle_reasons=("sw_power_cap",)).is_power_throttle is True


def test_to_dict_expands_derived_pcie() -> None:
    payload = make_snapshot().to_dict()
    pcie = payload["gpus"][0]["pcie"]
    assert "theoretical_gbps" in pcie
    assert "tx_gbps" in pcie
    assert payload["gpus"][0]["vram_pct"] == pytest.approx(4 / 24 * 100)
    assert "ram_pct" in payload["system"]


def test_gpu_defaults_are_optional() -> None:
    gpu = GPUState(index=0, name="x")
    assert gpu.vram_pct is None
    assert gpu.processes == ()
