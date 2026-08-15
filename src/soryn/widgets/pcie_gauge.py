"""PCIe TX/RX readout: absolute GB/s plus % of theoretical link."""

from __future__ import annotations

from rich.console import Group, RenderableType
from rich.text import Text
from textual.widgets import Static

from soryn.formatters import bar, format_gbps, format_pct, threshold_level
from soryn.models.metrics import PCIeLink

_LEVEL_STYLE = {
    "ok": "green",
    "warn": "yellow",
    "critical": "red",
    "unknown": "dim",
}


class PCIeGauge(Static):
    """Compact two-row TX / RX gauge used on GPU cards and the detail screen."""

    DEFAULT_CSS = """
    PCIeGauge {
        height: auto;
    }
    """

    def __init__(self, link: PCIeLink | None = None, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self._link = link

    def update_link(self, link: PCIeLink | None) -> None:
        self._link = link
        self.update(self.render())

    def render(self) -> RenderableType:
        return render_pcie(self._link)


def render_pcie(link: PCIeLink | None, *, bar_width: int = 10) -> RenderableType:
    if link is None:
        return Text("PCIe  —", style="dim")
    header = Text()
    header.append("PCIe  ", style="bold")
    header.append(link.label)
    if link.gen_max or link.width_max:
        if link.label != link.max_label:
            header.append(f"  (max {link.max_label})", style="dim")
    return Group(
        header,
        _direction("TX", link.tx_gbps, link.tx_util_pct, bar_width),
        _direction("RX", link.rx_gbps, link.rx_util_pct, bar_width),
    )


def _direction(label: str, gbps: float | None, util: float | None, width: int) -> Text:
    level = threshold_level(util, warn=15.0, critical=40.0)
    style = _LEVEL_STYLE[level]
    line = Text()
    line.append(f"  {label} ", style="dim")
    ratio = None if util is None else util / 100.0
    line.append(bar(ratio, width), style=style)
    line.append("  ")
    line.append(format_gbps(gbps), style=style)
    if util is not None:
        line.append(f"  {format_pct(util, 1)}", style="dim")
    return line
