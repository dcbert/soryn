"""Host CPU, RAM, and disk I/O via psutil."""

from __future__ import annotations

import socket
import time
from typing import Any

from soryn.collectors.base import Collector
from soryn.models.metrics import CollectionError, SystemState


class SystemCollector(Collector):
    """Non-blocking after ``start()`` primes ``cpu_percent`` and disk counters."""

    def __init__(self, psutil_mod: Any | None = None) -> None:
        self._psutil = psutil_mod
        self._started = False
        self._prev_disk: Any = None
        self._prev_disk_ts: float | None = None

    def start(self) -> None:
        if self._started:
            return
        psutil = self._module()
        if psutil is not None:
            try:
                psutil.cpu_percent(interval=None)
                psutil.cpu_percent(interval=None, percpu=True)
            except Exception:
                pass
            try:
                self._prev_disk = psutil.disk_io_counters()
                self._prev_disk_ts = time.monotonic()
            except Exception:
                self._prev_disk = None
                self._prev_disk_ts = None
        self._started = True

    def stop(self) -> None:
        self._started = False
        self._prev_disk = None
        self._prev_disk_ts = None

    def collect(self) -> SystemState:
        if not self._started:
            self.start()
        hostname = socket.gethostname()
        psutil = self._module()
        if psutil is None:
            return SystemState(
                hostname=hostname,
                errors=(CollectionError("system", "psutil is not available"),),
            )

        errors: list[CollectionError] = []
        cpu = _try(lambda: float(psutil.cpu_percent(interval=None)), errors, "system.cpu")
        per_core_raw = _try(
            lambda: psutil.cpu_percent(interval=None, percpu=True), errors, "system.cpu_per_core"
        )
        per_core = tuple(float(x) for x in per_core_raw) if per_core_raw else ()

        load = _load_avg(psutil, errors)

        ram = _try(psutil.virtual_memory, errors, "system.ram")
        swap = _try(psutil.swap_memory, errors, "system.swap")
        read_bps, write_bps = self._disk_rates(psutil, errors)

        return SystemState(
            hostname=hostname,
            cpu_percent=cpu,
            cpu_per_core=per_core,
            load_avg=load,
            ram_total=getattr(ram, "total", None) if ram is not None else None,
            ram_used=getattr(ram, "used", None) if ram is not None else None,
            ram_available=getattr(ram, "available", None) if ram is not None else None,
            swap_total=getattr(swap, "total", None) if swap is not None else None,
            swap_used=getattr(swap, "used", None) if swap is not None else None,
            disk_read_bps=read_bps,
            disk_write_bps=write_bps,
            errors=tuple(errors),
        )

    def _disk_rates(self, psutil: Any, errors: list[CollectionError]) -> tuple[float | None, float | None]:
        now = time.monotonic()
        counters = _try(psutil.disk_io_counters, errors, "system.disk")
        if counters is None or self._prev_disk is None or self._prev_disk_ts is None:
            self._prev_disk = counters
            self._prev_disk_ts = now
            return None, None
        dt = now - self._prev_disk_ts
        prev = self._prev_disk
        self._prev_disk = counters
        self._prev_disk_ts = now
        if dt <= 0:
            return 0.0, 0.0
        read = (counters.read_bytes - prev.read_bytes) / dt
        write = (counters.write_bytes - prev.write_bytes) / dt
        return max(0.0, read), max(0.0, write)

    def _module(self) -> Any | None:
        if self._psutil is not None:
            return self._psutil
        try:
            import psutil
        except Exception:
            return None
        return psutil


def _load_avg(psutil: Any, errors: list[CollectionError]) -> tuple[float, float, float] | None:
    getter = getattr(psutil, "getloadavg", None)
    if getter is None:
        return None
    raw = _try(getter, errors, "system.load")
    if raw is None:
        return None
    try:
        a, b, c = raw
        return (float(a), float(b), float(c))
    except (TypeError, ValueError):
        return None


def _try(fn: Any, errors: list[CollectionError], source: str) -> Any:
    try:
        return fn()
    except Exception as exc:
        errors.append(CollectionError(source, str(exc)))
        return None
