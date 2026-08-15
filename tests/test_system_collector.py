from types import SimpleNamespace

from soryn.collectors.system import SystemCollector


class FakePsutil:
    def __init__(self) -> None:
        self._cpu = 0.0
        self._disk_read = 0
        self._calls = 0

    def cpu_percent(self, interval=None, percpu=False):  # noqa: ANN001
        self._calls += 1
        if percpu:
            return [10.0, 20.0, 30.0]
        return 15.5

    def getloadavg(self) -> tuple[float, float, float]:
        return (0.2, 0.3, 0.4)

    def virtual_memory(self) -> SimpleNamespace:
        return SimpleNamespace(total=64 * 1024**3, used=20 * 1024**3, available=44 * 1024**3)

    def swap_memory(self) -> SimpleNamespace:
        return SimpleNamespace(total=8 * 1024**3, used=1 * 1024**3)

    def disk_io_counters(self) -> SimpleNamespace:
        self._disk_read += 5_000_000
        return SimpleNamespace(read_bytes=self._disk_read, write_bytes=1000)


def test_system_collector_rates_and_ram() -> None:
    fake = FakePsutil()
    collector = SystemCollector(fake)
    collector.start()
    first = collector.collect()
    assert first.cpu_percent == 15.5
    assert first.cpu_per_core == (10.0, 20.0, 30.0)
    assert first.load_avg == (0.2, 0.3, 0.4)
    assert first.ram_total == 64 * 1024**3
    assert first.swap_used == 1 * 1024**3
    # First disk sample after start may already have a delta (start primed counters).
    second = collector.collect()
    assert second.disk_read_bps is not None
    assert second.disk_read_bps >= 0
    collector.stop()


def test_live_psutil_collects_without_crash() -> None:
    sample = SystemCollector().collect()
    assert sample.hostname
    assert sample.ram_total is None or sample.ram_total > 0
