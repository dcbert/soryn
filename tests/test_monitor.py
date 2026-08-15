from soryn.collectors.insights import InsightEngine
from soryn.collectors.nvml_gpu import GpuCollection, NvmlGpuCollector
from soryn.collectors.system import SystemCollector
from soryn.config import Config
from soryn.models.metrics import HostInfo
from soryn.monitor import Monitor
from tests.conftest import make_system
from tests.test_nvml_collector import FakeNvml


class FakeGpu(NvmlGpuCollector):
    def __init__(self) -> None:
        super().__init__(FakeNvml(), process_namer=lambda pid: "python")


class FakeSystem(SystemCollector):
    def collect(self):  # type: ignore[override]
        return make_system()


def test_monitor_builds_snapshot_and_history() -> None:
    mon = Monitor(Config(history_size=3), gpu=FakeGpu(), system=FakeSystem(), insights=InsightEngine())
    with mon:
        a = mon.collect()
        b = mon.collect()
    assert a.host.gpu_count == 2
    assert len(a.gpus) == 2
    assert a.system.hostname == "lab"
    assert isinstance(a.insights, tuple)
    assert mon.history[-1] is b
    assert len(mon.history) == 2


def test_monitor_survives_nvml_down() -> None:
    class DeadGpu(NvmlGpuCollector):
        def collect(self) -> GpuCollection:  # type: ignore[override]
            return GpuCollection(
                host=HostInfo(hostname="x", nvml_available=False),
                gpus=(),
                errors=(),
            )

    mon = Monitor(gpu=DeadGpu(), system=FakeSystem())
    snap = mon.collect()
    assert snap.gpus == ()
    assert any(i.code == "nvml_unavailable" for i in snap.insights)
    mon.stop()


def test_config_rejects_bad_interval() -> None:
    import pytest

    with pytest.raises(ValueError):
        Config(interval=0)
