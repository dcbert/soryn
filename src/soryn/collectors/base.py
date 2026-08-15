"""Collector contract.

Collectors own scarce resources (NVML session, previous I/O counters).
``start`` / ``stop`` are idempotent. ``collect`` must not raise for a single
missing metric — record it and keep going.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class Collector(ABC):
    def start(self) -> None:
        """Acquire resources. Safe to call more than once."""

    def stop(self) -> None:
        """Release resources. Safe to call more than once."""

    @abstractmethod
    def collect(self) -> Any:
        """Take one sample."""

    def __enter__(self) -> Collector:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()
