"""GPM sampler tests against an in-process fake. No sleep allowed."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from soryn.collectors.gpm import GpmSampler
from soryn.collectors.nvml_gpu import NvmlGpuCollector
from soryn.widgets.gpu_card import render_gpu_card
from tests.conftest import make_gpu
from tests.test_nvml_collector import FakeNvml


class GpmFake(FakeNvml):
    def __init__(self) -> None:
        super().__init__()
        self.allocs = 0
        self.gets = 0
        self.metrics_calls = 0
        self.values = {
            2: 40.0,
            3: 20.0,
            5: 10.0,
            10: 70.0,
            11: 0.0,
            12: 5.0,
            13: 8.0,
            20: 100.0,
            21: 50.0,
            60: None,
            61: None,
        }

    def nvmlGpmQueryDeviceSupport(self, handle: int) -> SimpleNamespace:
        return SimpleNamespace(isSupportedDevice=1)

    def nvmlGpmSampleAlloc(self) -> object:
        self.allocs += 1
        return object()

    def nvmlGpmSampleGet(self, handle: int, sample: object) -> object:
        self.gets += 1
        return sample

    def nvmlGpmSampleFree(self, sample: object) -> None:
        return None

    def soryn_gpm_metrics(self) -> dict[int, float | None]:
        self.metrics_calls += 1
        return dict(self.values)


class UnsupportedGpm(FakeNvml):
    def nvmlGpmSampleAlloc(self) -> object:
        raise type("NVMLError_NotSupported", (Exception,), {})("not supported")

    def nvmlGpmSampleGet(self, handle: int, sample: object) -> object:
        raise AssertionError("must not retry SampleGet after alloc failure")


def test_two_ticks_fill_gpm() -> None:
    fake = GpmFake()
    sampler = GpmSampler(fake)
    first = sampler.sample(0, 0)
    assert first is not None
    assert first.available is True
    assert first.sm_activity is None
    second = sampler.sample(0, 0)
    assert second is not None
    assert second.sm_activity == 40.0
    assert second.dram == 70.0
    assert second.pcie_tx_mibps == 100.0
    assert fake.metrics_calls == 1
    sampler.stop()


def test_missing_gpm_symbols_leave_card_intact() -> None:
    sample = NvmlGpuCollector(FakeNvml(), process_namer=lambda pid: "python").collect()
    assert sample.gpus[0].gpm is None
    assert sample.host.gpm_available is False
    assert sample.gpus[0].utilization_gpu == 70


def test_not_supported_does_not_retry() -> None:
    fake = UnsupportedGpm()
    collector = NvmlGpuCollector(fake, process_namer=str)
    collector.collect()
    collector.collect()
    assert collector._gpm is not None
    assert collector._gpm._supported is False


def test_gpu_card_omits_sm_act_without_gpm() -> None:
    from io import StringIO

    from rich.console import Console

    buf = StringIO()
    Console(file=buf, width=80, color_system=None, force_terminal=False).print(
        render_gpu_card(make_gpu())
    )
    assert "SM act" not in buf.getvalue()


def test_collectors_do_not_sleep() -> None:
    root = Path(__file__).resolve().parents[1] / "src" / "soryn" / "collectors"
    offenders: list[str] = []
    for path in root.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        if "sleep(" in text:
            offenders.append(path.name)
    assert offenders == []
