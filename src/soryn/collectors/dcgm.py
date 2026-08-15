"""Optional DCGM attach. Never starts nv-hostengine. Import is lazy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from soryn.collectors.base import Collector
from soryn.models.metrics import CollectionError


@dataclass(frozen=True)
class DcgmSample:
    index: int
    sm_active: float | None = None
    occupancy: float | None = None
    tensor: float | None = None
    dram: float | None = None
    nvlink_tx_bps: float | None = None
    nvlink_rx_bps: float | None = None


@dataclass
class DcgmCollection:
    samples: tuple[DcgmSample, ...] = ()
    errors: tuple[CollectionError, ...] = ()
    prof_enabled: bool = False


class DcgmCollector(Collector):
    """Connect to an already-running DCGM daemon. Missing bindings are a soft error."""

    def __init__(self, *, prof: bool = False, impl: Any | None = None) -> None:
        self._prof_requested = prof
        self._impl = impl
        self._started = False
        self._error: CollectionError | None = None
        self._prof_enabled = False

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        impl = self._impl
        if impl is None:
            impl = _try_import()
        if impl is None:
            self._error = CollectionError(
                "dcgm",
                "DCGM is not wired to official bindings in 0.1 (adapter only). Omit --dcgm.",
            )
            return
        connect = getattr(impl, "connect", None)
        if connect is None:
            self._error = CollectionError("dcgm", "DCGM module has no connect()")
            return
        try:
            connect()
        except Exception as exc:
            self._error = CollectionError("dcgm", f"nv-hostengine not reachable: {exc}")
            self._impl = None
            return
        self._impl = impl
        if self._prof_requested:
            watch = getattr(impl, "watch_prof", None)
            if watch is None:
                self._error = CollectionError("dcgm", "PROF watch is not available; dropped.")
                return
            try:
                watch()
                self._prof_enabled = True
            except Exception as exc:
                self._error = CollectionError("dcgm", f"PROF watch failed and was dropped: {exc}")

    def stop(self) -> None:
        if not self._started:
            return
        impl = self._impl
        self._started = False
        self._impl = None
        if impl is not None:
            disconnect = getattr(impl, "disconnect", None)
            if disconnect is not None:
                try:
                    disconnect()
                except Exception:
                    pass

    def collect(self) -> DcgmCollection:
        if not self._started:
            self.start()
        if self._error and self._impl is None:
            return DcgmCollection(errors=(self._error,))
        impl = self._impl
        errors: list[CollectionError] = []
        if self._error:
            errors.append(self._error)
        if impl is None:
            return DcgmCollection(errors=tuple(errors))
        fetch = getattr(impl, "fetch", None)
        if fetch is None:
            errors.append(CollectionError("dcgm", "DCGM module has no fetch()"))
            return DcgmCollection(errors=tuple(errors))
        try:
            raw = fetch(prof=self._prof_enabled) or ()
        except Exception as exc:
            errors.append(CollectionError("dcgm", str(exc)))
            return DcgmCollection(errors=tuple(errors), prof_enabled=self._prof_enabled)
        samples = tuple(
            item if isinstance(item, DcgmSample) else DcgmSample(**item)  # type: ignore[arg-type]
            for item in raw
        )
        return DcgmCollection(samples=samples, errors=tuple(errors), prof_enabled=self._prof_enabled)


def _try_import() -> Any | None:
    for name in ("dcgm_agent", "pydcgm", "dcgm"):
        try:
            __import__(name)
        except Exception:
            continue
        else:
            # Real bindings need a project-specific adapter; without one we
            # treat the import as "present but not wired" rather than crashing.
            return None
    return None
