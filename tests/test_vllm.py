from soryn.collectors.vllm import VllmCollector
from soryn.config import Config
from soryn.monitor import Monitor
from tests.test_monitor import FakeGpu, FakeSystem

PROM = """
# HELP vllm:num_requests_running Running
vllm:num_requests_running 3.0
vllm:num_requests_waiting 1.0
vllm:generation_tokens_total 1000
"""


def test_vllm_parse_success() -> None:
    col = VllmCollector("http://127.0.0.1:8000", opener=lambda url: PROM)
    metrics, errors = col.collect()
    assert errors == ()
    assert metrics is not None
    assert metrics.source == "vllm"
    assert metrics.running == 3
    assert metrics.waiting == 1
    assert metrics.generation_tokens_total == 1000


def test_vllm_rejects_non_http_url() -> None:
    import pytest

    with pytest.raises(ValueError, match="http"):
        VllmCollector("file:///etc/passwd")


def test_vllm_scrape_failure_does_not_invent_tokens() -> None:
    def boom(_url: str) -> str:
        raise ConnectionError("down")

    col = VllmCollector("http://127.0.0.1:8000", opener=boom)
    metrics, errors = col.collect()
    assert metrics is None
    assert errors
    assert errors[0].source == "vllm"


def test_monitor_vllm_down_keeps_nvml() -> None:
    def boom(_url: str) -> str:
        raise ConnectionError("down")

    mon = Monitor(
        Config(),
        gpu=FakeGpu(),
        system=FakeSystem(),
        vllm=VllmCollector("http://127.0.0.1:9", opener=boom),
    )
    snap = mon.collect()
    assert snap.gpus
    assert snap.app is None
    assert any(err.source == "vllm" for err in snap.errors)
    mon.stop()


def test_monitor_dcgm_flag_without_bindings() -> None:
    mon = Monitor(Config(dcgm=True), gpu=FakeGpu(), system=FakeSystem())
    snap = mon.collect()
    assert snap.gpus
    assert any(err.source == "dcgm" for err in snap.errors)
    mon.stop()
