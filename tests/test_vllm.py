from unittest.mock import patch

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


def test_nonfinite_samples_do_not_hide_prompt_tokens() -> None:
    scrape = """
vllm:num_requests_running NaN
vllm:num_requests_waiting{model_name="test"} +Inf
vllm:avg_generation_throughput_toks_per_s -Inf
vllm:generation_tokens_total NaN
vllm:prompt_tokens_total 0
"""
    metrics, errors = VllmCollector("http://h", opener=lambda url: scrape).collect()
    assert not errors
    assert metrics is not None
    assert metrics.prompt_tokens_total == 0
    assert metrics.running is metrics.waiting is None
    assert metrics.tokens_per_s is metrics.generation_tokens_total is None


def test_timestamp_is_not_a_fallback_for_a_nonfinite_sample() -> None:
    scrape = """
vllm:num_requests_running NaN 1700000000000
vllm:num_requests_waiting{model_name="test"} 2 1700000000000
"""
    metrics, errors = VllmCollector("http://h", opener=lambda url: scrape).collect()
    assert not errors
    assert metrics is not None
    assert metrics.running is None
    assert metrics.waiting == 2


def test_no_finite_samples_returns_the_existing_error() -> None:
    scrape = "vllm:prompt_tokens_total -Inf\nvllm:generation_tokens_total +Inf\n"
    metrics, errors = VllmCollector("http://h", opener=lambda url: scrape).collect()
    assert metrics is None
    assert errors[0].message == "no recognised vLLM metrics in /metrics"


def test_nonfinite_counter_does_not_replace_rate_baseline() -> None:
    values = iter(["10", "NaN", "16"])
    col = VllmCollector("http://h", opener=lambda url: f"vllm:generation_tokens_total {next(values)}")
    with patch("soryn.collectors.vllm.time") as clock:
        clock.monotonic.side_effect = [1.0, 2.0, 3.0]
        col.collect()
        col.collect()
        metrics, errors = col.collect()
    assert not errors
    assert metrics is not None
    assert metrics.tokens_per_s == 3.0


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
