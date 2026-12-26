"""Human-readable formatting for bytes, rates, percents, and bars."""

from __future__ import annotations

from collections.abc import Sequence

_BINARY_UNITS = ("B", "KiB", "MiB", "GiB", "TiB", "PiB")
_SPARK = "▁▂▃▄▅▆▇█"


def format_bytes(n: int | float | None, *, binary: bool = True, precision: int = 1) -> str:
    if n is None:
        return "—"
    value = float(n)
    if value < 0:
        return "—"
    if not binary:
        units = ("B", "KB", "MB", "GB", "TB", "PB")
        step = 1000.0
    else:
        units = _BINARY_UNITS
        step = 1024.0
    idx = 0
    while value >= step and idx < len(units) - 1:
        value /= step
        idx += 1
    if idx > 0 and idx < len(units) - 1 and round(value, precision) >= step:
        value /= step
        idx += 1
    if idx == 0:
        return f"{int(n)} {units[0]}"
    return f"{value:.{precision}f} {units[idx]}"


def format_pct(n: float | None, digits: int = 0) -> str:
    if n is None:
        return "—"
    return f"{n:.{digits}f}%"


def format_watts(n: float | None, digits: int = 0) -> str:
    if n is None:
        return "—"
    return f"{n:.{digits}f} W"


def format_temp(n: int | float | None) -> str:
    if n is None:
        return "—"
    return f"{int(n)}°C"


def format_mhz(n: int | float | None) -> str:
    if n is None:
        return "—"
    return f"{int(n)} MHz"


def format_gbps(n: float | None) -> str:
    if n is None:
        return "—"
    if n < 0.01:
        return f"{n * 1000:.0f} MB/s"
    return f"{n:.2f} GB/s"


def format_ratio(used: int | float | None, total: int | float | None) -> float | None:
    if used is None or total is None or total <= 0:
        return None
    return (float(used) / float(total)) * 100.0


def bar(ratio: float | None, width: int = 16) -> str:
    """Unicode block bar. ``ratio`` is 0–1 (values outside are clamped)."""
    if ratio is None:
        return "░" * width
    clamped = max(0.0, min(1.0, float(ratio)))
    filled = int(round(clamped * width))
    if filled >= width and clamped < 1.0:
        filled = width - 1
    return "█" * filled + "░" * (width - filled)


def sparkline(values: Sequence[float], width: int = 24) -> str:
    """Render a compact sparkline. Empty input yields a blank of ``width``."""
    if width <= 0:
        return ""
    if not values:
        return " " * width
    if len(values) >= width:
        step = len(values) / width
        sampled = [values[int(i * step)] for i in range(width)]
    else:
        sampled = list(values) + [values[-1]] * (width - len(values))
    lo = min(sampled)
    hi = max(sampled)
    span = hi - lo
    if span <= 0:
        return _SPARK[0] * width
    last = len(_SPARK) - 1
    chars: list[str] = []
    for value in sampled:
        idx = int(round((value - lo) / span * last))
        chars.append(_SPARK[max(0, min(last, idx))])
    return "".join(chars)


def threshold_level(pct: float | None, *, warn: float = 75.0, critical: float = 90.0) -> str:
    """Return ``ok``, ``warn``, ``critical``, or ``unknown``."""
    if pct is None:
        return "unknown"
    if pct >= critical:
        return "critical"
    if pct >= warn:
        return "warn"
    return "ok"
