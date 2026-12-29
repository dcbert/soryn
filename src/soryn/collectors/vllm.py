"""Optional vLLM /metrics scrape. Never invents tokens/s from GPU busy."""

from __future__ import annotations

import math
import time
import urllib.request
from typing import Any
from urllib.parse import urlparse

from soryn.collectors.base import Collector
from soryn.models.metrics import AppMetrics, CollectionError

# Names seen on vLLM /metrics. We only use what the scrape actually returns.
_RUNNING = ("vllm:num_requests_running", "vllm_num_requests_running")
_WAITING = ("vllm:num_requests_waiting", "vllm_num_requests_waiting")
_PROMPT = ("vllm:prompt_tokens_total", "vllm_prompt_tokens_total")
_GEN = (
    "vllm:generation_tokens_total",
    "vllm_generation_tokens_total",
    "vllm:generation_tokens_created",
)
_THROUGHPUT = (
    "vllm:avg_generation_throughput_toks_per_s",
    "vllm_avg_generation_throughput_toks_per_s",
)


class VllmCollector(Collector):
    def __init__(self, url: str, *, opener: Any | None = None) -> None:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("vllm-url must be an http(s) URL with a host")
        self._url = url.rstrip("/") + "/metrics"
        self._opener = opener
        self._prev_gen: float | None = None
        self._prev_ts: float | None = None
        self._started = False

    def start(self) -> None:
        self._started = True

    def stop(self) -> None:
        self._started = False
        self._prev_gen = None
        self._prev_ts = None

    def collect(self) -> tuple[AppMetrics | None, tuple[CollectionError, ...]]:
        if not self._started:
            self.start()
        try:
            text = self._fetch()
        except Exception as exc:
            return None, (CollectionError("vllm", f"scrape failed: {exc}"),)
        gauges = _parse_prom(text)
        now = time.monotonic()
        gen_total = _first(gauges, _GEN)
        tokens_per_s = _first(gauges, _THROUGHPUT)
        if tokens_per_s is None and gen_total is not None and self._prev_gen is not None and self._prev_ts:
            dt = now - self._prev_ts
            if dt > 0:
                tokens_per_s = max(0.0, (gen_total - self._prev_gen) / dt)
        if gen_total is not None:
            self._prev_gen = gen_total
            self._prev_ts = now
        metrics = AppMetrics(
            source="vllm",
            tokens_per_s=tokens_per_s,
            running=_as_int(_first(gauges, _RUNNING)),
            waiting=_as_int(_first(gauges, _WAITING)),
            prompt_tokens_total=_first(gauges, _PROMPT),
            generation_tokens_total=gen_total,
        )
        if (
            metrics.tokens_per_s is None
            and metrics.running is None
            and metrics.waiting is None
            and metrics.prompt_tokens_total is None
            and metrics.generation_tokens_total is None
        ):
            return None, (CollectionError("vllm", "no recognised vLLM metrics in /metrics"),)
        return metrics, ()

    def _fetch(self) -> str:
        if self._opener is not None:
            return str(self._opener(self._url))
        req = urllib.request.Request(self._url, headers={"User-Agent": "soryn"})
        with urllib.request.urlopen(req, timeout=1.5) as resp:  # noqa: S310 — user-supplied URL
            return resp.read().decode("utf-8", errors="replace")


def _parse_prom(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "{" in line:
            name = line.split("{", 1)[0].strip()
            fields = line.rsplit("}", 1)[-1].split()
        else:
            name, *fields = line.split()
        if not fields:
            continue
        try:
            # A sample can have a timestamp after its value.
            value = float(fields[0])
        except ValueError:
            continue
        if math.isfinite(value):
            out[name] = value
    return out


def _first(gauges: dict[str, float], names: tuple[str, ...]) -> float | None:
    for name in names:
        if name in gauges:
            return gauges[name]
    return None


def _as_int(value: float | None) -> int | None:
    if value is None:
        return None
    return int(value)
