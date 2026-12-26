"""Runtime configuration for collection and insight thresholds."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, fields, replace
from pathlib import Path


@dataclass(frozen=True)
class Config:
    """Tunable knobs. CLI flags override the optional TOML file."""

    interval: float = 1.0
    history_size: int = 60

    # Insight thresholds
    vram_pressure_pct: float = 85.0
    vram_critical_pct: float = 95.0
    vram_headroom_pct: float = 70.0
    gpu_util_high_pct: float = 80.0
    gpu_util_low_pct: float = 25.0
    mem_ctrl_high_pct: float = 70.0
    pcie_util_high_pct: float = 15.0
    pcie_busy_gbps: float = 0.5
    imbalance_pct: float = 15.0
    ram_pressure_pct: float = 90.0
    ram_rising_bytes: int = 256 * 1024 * 1024

    # Insight v2 — confirm, then hold the sentence long enough to read.
    insight_hold_samples: int = 3
    insight_clear_samples: int = 5
    insight_min_display_samples: int = 8
    insight_min_display_s: float = 8.0
    insight_clear_s: float = 4.0
    insight_hysteresis_pct: float = 10.0
    insight_max_overview: int = 3
    disk_busy_bps: float = 50 * 1024 * 1024
    cpu_starved_pct: float = 70.0
    cpu_transfer_pct: float = 50.0
    link_downshift_min_busy: float = 40.0
    vram_imbalance_pct: float = 20.0
    power_imbalance_pct: float = 25.0

    # Phase 3 optional
    theme: str = "dark"
    dcgm: bool = False
    dcgm_prof: bool = False
    prefer_dcgm: bool = False
    log_path: str | None = None
    prom_file: str | None = None
    vllm_url: str | None = None
    insight_log: bool = True
    insight_log_dir: str | None = None

    def __post_init__(self) -> None:
        if self.interval <= 0:
            raise ValueError("interval must be positive")
        if self.interval < 0.1:
            object.__setattr__(self, "interval", 0.1)
        if self.history_size < 1:
            raise ValueError("history_size must be >= 1")
        if self.insight_log_dir == "":
            object.__setattr__(self, "insight_log_dir", None)


_CONFIG_TYPES = {f.name: f.type for f in fields(Config)}

_DEFAULTS = Config()


def default_config_path() -> Path:
    override = os.environ.get("SORYN_CONFIG")
    if override:
        return Path(override)
    if sys.platform == "win32":
        root = Path(os.environ.get("APPDATA", Path.home()))
        return root / "soryn" / "config.toml"
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg else Path.home() / ".config"
    return base / "soryn" / "config.toml"


def default_data_dir() -> Path:
    """XDG data dir (or %APPDATA%\\soryn). Insight journals live under ``insights/``."""
    if sys.platform == "win32":
        root = Path(os.environ.get("APPDATA", Path.home()))
        return root / "soryn"
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg) if xdg else Path.home() / ".local" / "share"
    return base / "soryn"


def default_insight_dir() -> Path:
    return default_data_dir() / "insights"


def load_config(path: Path | None = None) -> tuple[Config, tuple[str, ...]]:
    """Load TOML config. Unknown keys are warned and ignored.

    A missing file is empty. It is warned about only when the path was chosen
    explicitly (``path`` or ``$SORYN_CONFIG``), not at the default location.
    """
    explicit = path is not None or bool(os.environ.get("SORYN_CONFIG"))
    target = path or default_config_path()
    if not target.is_file():
        if not explicit:
            return Config(), ()
        if target.exists():
            return Config(), (f"config path is not a regular file, using defaults: {target}",)
        return Config(), (f"config file not found, using defaults: {target}",)
    raw = target.read_text(encoding="utf-8")
    data, parse_err = _parse_toml(raw)
    if parse_err:
        return Config(), (parse_err,)
    known = {f.name for f in fields(Config)}
    warnings: list[str] = []
    kwargs: dict[str, object] = {}
    for key, value in data.items():
        if key not in known:
            warnings.append(f"unknown config key ignored: {key}")
            continue
        try:
            coerced = _coerce(key, value)
        except (TypeError, ValueError) as exc:
            warnings.append(f"invalid {key}: {exc}")
            continue
        try:
            Config(**{key: coerced})
        except (TypeError, ValueError) as exc:
            default = getattr(_DEFAULTS, key)
            warnings.append(f"invalid {key}: {exc}; using default {default}")
            continue
        kwargs[key] = coerced
    return Config(**kwargs), tuple(warnings)


def merge_config(base: Config, **overrides: object) -> Config:
    """Apply non-None CLI overrides on top of a loaded config."""
    cleaned = {k: v for k, v in overrides.items() if v is not None}
    return replace(base, **cleaned) if cleaned else base


def _coerce(key: str, value: object) -> object:
    annotation = str(_CONFIG_TYPES.get(key, ""))
    if "bool" in annotation:
        if isinstance(value, bool):
            return value
        raise ValueError(f"expected true or false, got {value!r}")
    if isinstance(value, bool):
        raise ValueError(f"expected {annotation}, got {value!r}")
    if "int" in annotation:
        if isinstance(value, int):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        raise ValueError(f"expected a whole number, got {value!r}")
    if "float" in annotation:
        if isinstance(value, (int, float)):
            return float(value)
        raise ValueError(f"expected a number, got {value!r}")
    if "str" in annotation:
        if not isinstance(value, str):
            raise ValueError(f"expected a string, got {value!r}")
        if value == "" and "None" in annotation:
            return None
        return value
    return value


def _parse_toml(text: str) -> tuple[dict[str, object], str | None]:
    try:
        import tomllib
    except ImportError:  # pragma: no cover - 3.10
        try:
            import tomli as tomllib  # type: ignore[no-redef]
        except ImportError:
            return {}, "tomllib/tomli is not available; cannot read config"
    try:
        payload = tomllib.loads(text)
    except Exception as exc:
        return {}, f"config parse error: {exc}"
    if not isinstance(payload, dict):
        return {}, "config root must be a table"
    return payload, None
