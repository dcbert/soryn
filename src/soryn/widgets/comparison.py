"""Multi-GPU comparison strip. Hidden when there is only one card."""

from __future__ import annotations

from rich.table import Table
from textual.widgets import Static

from soryn.formatters import format_pct
from soryn.models.metrics import Snapshot


class ComparisonStrip(Static):
    DEFAULT_CSS = """
    ComparisonStrip {
        height: auto;
        padding: 0 1 1 1;
    }
    """

    def update_snapshot(self, snapshot: Snapshot) -> None:
        if len(snapshot.gpus) < 2:
            self.display = False
            self.update("")
            return
        self.display = True
        table = Table(box=None, expand=True, pad_edge=False, show_header=True)
        table.add_column("GPU", style="bold")
        table.add_column("busy", justify="right")
        table.add_column("VRAM%", justify="right")
        table.add_column("power", justify="right")
        table.add_column("PCIe%", justify="right")
        table.add_column("NVLink", justify="right")
        for gpu in snapshot.gpus:
            pcie = None
            if gpu.pcie is not None:
                pcie = max(gpu.pcie.tx_util_pct or 0.0, gpu.pcie.rx_util_pct or 0.0)
            nvl = "—"
            if gpu.gpm is not None and (
                (gpu.gpm.nvlink_tx_mibps or 0) > 0 or (gpu.gpm.nvlink_rx_mibps or 0) > 0
            ):
                nvl = f"{(gpu.gpm.nvlink_tx_mibps or 0) + (gpu.gpm.nvlink_rx_mibps or 0):.0f}"
            table.add_row(
                str(gpu.index),
                format_pct(gpu.sm_or_busy),
                format_pct(gpu.vram_pct),
                format_pct(gpu.power_pct),
                format_pct(pcie),
                nvl,
            )
        self.update(table)
