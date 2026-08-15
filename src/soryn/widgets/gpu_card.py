"""One card per GPU: util, VRAM, power/temp, PCIe, clocks, throttle."""

from __future__ import annotations

from rich.console import Group, RenderableType
from rich.panel import Panel
from rich.text import Text
from textual.widgets import Static

from soryn.formatters import (
    bar,
    format_bytes,
    format_mhz,
    format_pct,
    format_temp,
    format_watts,
    threshold_level,
)
from soryn.models.metrics import GPUState
from soryn.widgets.pcie_gauge import render_pcie

_LEVEL_STYLE = {
    "ok": "green",
    "warn": "yellow",
    "critical": "red",
    "unknown": "dim",
}


class GPUCard(Static):
    DEFAULT_CSS = """
    GPUCard {
        height: auto;
        margin: 0 1 1 0;
    }
    """

    def __init__(self, gpu: GPUState, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self.gpu_index = gpu.index
        self._gpu = gpu

    def update_state(self, gpu: GPUState) -> None:
        self.gpu_index = gpu.index
        self._gpu = gpu
        self.update(self.render())

    def render(self) -> RenderableType:
        return render_gpu_card(self._gpu)


def render_gpu_card(gpu: GPUState) -> Panel:
    vram_level = threshold_level(gpu.vram_pct)
    border = _LEVEL_STYLE[vram_level]
    if gpu.is_thermal_throttle:
        border = "red"
    elif gpu.is_power_throttle:
        border = "yellow"

    title = Text()
    if gpu.parent_index is not None:
        title.append(f"GPU {gpu.parent_index}.{gpu.mig_id}  ", style="bold")
    else:
        title.append(f"GPU {gpu.index}  ", style="bold")
    title.append(gpu.name)
    if gpu.mig_enabled:
        title.append("  (MIG on)", style="dim")

    rows: list = [
        _metric_bar(
            "GPU busy",
            gpu.utilization_gpu,
            suffix=format_pct(gpu.utilization_gpu),
            warn=75,
            critical=90,
        ),
        _metric_bar(
            "VRAM",
            gpu.vram_pct,
            suffix=(
                f"{format_bytes(gpu.memory_used)} / {format_bytes(gpu.memory_total)}  "
                f"({format_pct(gpu.vram_pct)})"
            ),
            warn=75,
            critical=90,
        ),
    ]
    if gpu.gpm is not None and gpu.gpm.available and gpu.gpm.sm_activity is not None:
        rows.append(
            _metric_bar(
                "SM act",
                gpu.gpm.sm_activity,
                suffix=format_pct(gpu.gpm.sm_activity),
                warn=75,
                critical=90,
            )
        )
    rows.extend((_power_temp(gpu), render_pcie(gpu.pcie), _clocks(gpu)))
    if gpu.gpm is not None and ((gpu.gpm.nvlink_tx_mibps or 0) > 0 or (gpu.gpm.nvlink_rx_mibps or 0) > 0):
        nvl = Text()
        nvl.append("NVLink ", style="bold")
        nvl.append(f"TX {gpu.gpm.nvlink_tx_mibps or 0:.0f}  RX {gpu.gpm.nvlink_rx_mibps or 0:.0f} MiB/s")
        rows.append(nvl)
    body = Group(*rows)
    return Panel(body, title=title, border_style=border, padding=(0, 1))


def _metric_bar(
    label: str,
    pct: float | None,
    *,
    suffix: str,
    width: int = 16,
    warn: float = 75.0,
    critical: float = 90.0,
) -> Text:
    level = threshold_level(pct, warn=warn, critical=critical)
    style = _LEVEL_STYLE[level]
    line = Text()
    line.append(f"{label:<9}", style="bold")
    ratio = None if pct is None else pct / 100.0
    line.append(bar(ratio, width), style=style)
    line.append("  ")
    line.append(suffix)
    return line


def _power_temp(gpu: GPUState) -> Text:
    line = Text()
    line.append("Pwr  ", style="bold")
    line.append(f"{format_watts(gpu.power_draw_w)} / {format_watts(gpu.power_limit_w)}")
    line.append("    ")
    line.append("Temp ", style="bold")
    temp_style = _LEVEL_STYLE[threshold_level(gpu.temperature_c, warn=75, critical=85)]
    if gpu.temperature_c is not None and gpu.temp_slowdown_c:
        # Scale against the slowdown threshold rather than a 0–100 percent.
        temp_style = _LEVEL_STYLE[
            threshold_level(
                (gpu.temperature_c / gpu.temp_slowdown_c) * 100.0,
                warn=85,
                critical=95,
            )
        ]
    line.append(format_temp(gpu.temperature_c), style=temp_style)
    if gpu.fan_speed_pct is not None:
        line.append(f"  fan {gpu.fan_speed_pct}%", style="dim")
    return line


def _clocks(gpu: GPUState) -> Text:
    line = Text()
    line.append("Clk  ", style="bold")
    line.append(f"SM {format_mhz(gpu.clock_sm_mhz)}")
    if gpu.clock_sm_max_mhz:
        line.append(f"/{gpu.clock_sm_max_mhz}", style="dim")
    line.append(f"  MEM {format_mhz(gpu.clock_mem_mhz)}")
    line.append("  ")
    if gpu.is_thermal_throttle:
        line.append("THERMAL", style="bold red")
    elif gpu.is_power_throttle:
        line.append("POWER CAP", style="bold yellow")
    elif gpu.throttle_reasons == ("gpu_idle",):
        line.append("idle", style="dim")
    elif gpu.throttle_reasons:
        line.append(", ".join(gpu.throttle_reasons), style="yellow")
    else:
        line.append("OK", style="green")
    if gpu.utilization_memory is not None:
        dram = gpu.dram_or_ctrl
        if dram is not None:
            style = _LEVEL_STYLE[threshold_level(dram, warn=70, critical=90)]
            line.append(f"   Mem-ctrl {format_pct(dram)}", style=style)
    return line
