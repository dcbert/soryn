"""Default dashboard: system strip, GPU cards, processes, insights."""

from __future__ import annotations

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import Screen
from textual.widgets import Footer, Static

from soryn.formatters import bar, format_bytes, format_pct, threshold_level
from soryn.models.metrics import AppMetrics, Snapshot, SystemState
from soryn.widgets.comparison import ComparisonStrip
from soryn.widgets.gpu_card import GPUCard
from soryn.widgets.insight_panel import InsightPanel
from soryn.widgets.process_table import ProcessTable

_LEVEL_STYLE = {
    "ok": "green",
    "warn": "yellow",
    "critical": "red",
    "unknown": "dim",
}


class HeaderBar(Static):
    DEFAULT_CSS = """
    HeaderBar {
        dock: top;
        height: 3;
        background: #161b22;
        color: #79c0ff;
        padding: 0 2;
        content-align: left middle;
    }
    """

    def update_snapshot(self, snapshot: Snapshot, interval: float) -> None:
        host = snapshot.host
        text = Text()
        text.append("SORYN", style="bold")
        text.append("  ·  ")
        text.append(host.hostname)
        text.append("  ·  ")
        text.append(f"{host.gpu_count} GPU" + ("" if host.gpu_count == 1 else "s"))
        text.append("  ·  driver ")
        text.append(host.driver_version or "—")
        text.append("  ·  CUDA ")
        text.append(host.cuda_version or "—")
        text.append(f"  ·  {interval:.1f}s")
        if not host.nvml_available:
            text.append("  ·  NVML unavailable", style="bold yellow")
        dcgm_err = next((e for e in snapshot.errors if e.source == "dcgm"), None)
        if dcgm_err:
            text.append("  ·  DCGM off", style="yellow")
        self.update(text)


class SystemStrip(Horizontal):
    DEFAULT_CSS = """
    SystemStrip {
        height: 5;
        padding: 0 1;
    }
    """

    def compose(self) -> ComposeResult:
        yield Static(id="sys-cpu", classes="sys-card")
        yield Static(id="sys-ram", classes="sys-card")
        yield Static(id="sys-disk", classes="sys-card")

    def update_system(self, system: SystemState) -> None:
        self.query_one("#sys-cpu", Static).update(_cpu_card(system))
        self.query_one("#sys-ram", Static).update(_ram_card(system))
        self.query_one("#sys-disk", Static).update(_disk_card(system))


class OverviewScreen(Screen[None]):
    BINDINGS = [
        ("d", "app.gpu_detail", "GPU detail"),
        ("2", "app.show_processes", "Processes"),
    ]

    def compose(self) -> ComposeResult:
        yield HeaderBar(id="header-bar")
        yield SystemStrip(id="system-strip")
        yield Static(id="app-strip")
        with VerticalScroll(id="gpu-grid"):
            yield Vertical(id="gpu-cards")
        yield ComparisonStrip(id="compare")
        with Horizontal(id="bottom"):
            yield ProcessTable(id="processes")
            yield InsightPanel(id="insights")
        yield Footer()

    def on_mount(self) -> None:
        app = self.app
        snapshot = getattr(app, "snapshot", None)
        if snapshot is not None:
            self.apply_snapshot(snapshot, app.config.interval)

    def apply_snapshot(self, snapshot: Snapshot, interval: float) -> None:
        self.query_one(HeaderBar).update_snapshot(snapshot, interval)
        self.query_one(SystemStrip).update_system(snapshot.system)
        app_widget = self.query_one("#app-strip", Static)
        if snapshot.app is None:
            app_widget.display = False
            app_widget.update("")
        else:
            app_widget.display = True
            app_widget.update(_app_strip(snapshot.app))
        self.query_one(InsightPanel).update_snapshot(snapshot, limit=3)
        self.query_one(ProcessTable).update_snapshot(snapshot, compute_only=True)
        self.query_one(ComparisonStrip).update_snapshot(snapshot)
        self._sync_cards(snapshot)

    def on_resize(self) -> None:
        snapshot = getattr(self.app, "snapshot", None)
        if snapshot is not None:
            self._layout_grid(len(snapshot.gpus))

    def _sync_cards(self, snapshot: Snapshot) -> None:
        container = self.query_one("#gpu-cards", Vertical)
        existing = {card.gpu_index: card for card in container.query(GPUCard)}
        wanted = [gpu.index for gpu in snapshot.gpus]
        if list(existing.keys()) != wanted:
            container.remove_children()
            if not snapshot.gpus:
                container.mount(Static(_no_gpu_message(snapshot), id="no-gpu"))
                return
            for gpu in snapshot.gpus:
                container.mount(GPUCard(gpu, id=f"gpu-card-{gpu.index}"))
        else:
            for gpu in snapshot.gpus:
                existing[gpu.index].update_state(gpu)
        self._layout_grid(len(snapshot.gpus))

    def _layout_grid(self, gpu_count: int) -> None:
        if gpu_count <= 0:
            return
        try:
            container = self.query_one("#gpu-cards", Vertical)
        except Exception:
            return
        width = self.size.width
        if gpu_count >= 6 and width >= 180:
            cols = 3
        elif gpu_count >= 2 and width >= 120:
            cols = 2
        else:
            cols = 1
        if cols == 1:
            container.styles.layout = "vertical"
            return
        rows = max(1, (gpu_count + cols - 1) // cols)
        container.styles.layout = "grid"
        container.styles.grid_size_columns = cols
        container.styles.grid_size_rows = rows


def _app_strip(app: AppMetrics | None) -> Text:
    if app is None:
        return Text("")
    text = Text()
    text.append(f"{app.source}  ", style="bold cyan")
    text.append("tokens/s ")
    text.append("—" if app.tokens_per_s is None else f"{app.tokens_per_s:.1f}")
    text.append("   running ")
    text.append("—" if app.running is None else str(app.running))
    text.append("   waiting ")
    text.append("—" if app.waiting is None else str(app.waiting))
    return text


def _no_gpu_message(snapshot: Snapshot) -> str:
    if not snapshot.host.nvml_available:
        return (
            "NVML is not available — GPU metrics are missing. "
            "Check the NVIDIA driver. System metrics are still live."
        )
    return "No NVIDIA GPUs were enumerated by NVML. System metrics are still live."


def _cpu_card(system: SystemState) -> Text:
    text = Text()
    text.append("CPU\n", style="bold")
    text.append(bar(None if system.cpu_percent is None else system.cpu_percent / 100.0, 16))
    text.append("  ")
    text.append(format_pct(system.cpu_percent), style=_LEVEL_STYLE[threshold_level(system.cpu_percent)])
    if system.load_avg:
        text.append(f"\nload {system.load_avg[0]:.2f}  {system.load_avg[1]:.2f}  {system.load_avg[2]:.2f}", style="dim")
    elif system.cpu_per_core:
        text.append(f"\n{len(system.cpu_per_core)} cores", style="dim")
    return text


def _ram_card(system: SystemState) -> Text:
    text = Text()
    text.append("System RAM\n", style="bold")
    text.append(bar(None if system.ram_pct is None else system.ram_pct / 100.0, 16))
    text.append("  ")
    text.append(format_pct(system.ram_pct), style=_LEVEL_STYLE[threshold_level(system.ram_pct)])
    text.append(
        f"\n{format_bytes(system.ram_used)} / {format_bytes(system.ram_total)}",
        style="dim",
    )
    return text


def _disk_card(system: SystemState) -> Text:
    text = Text()
    text.append("Disk I/O\n", style="bold")
    text.append(f"R  {format_bytes(system.disk_read_bps)}/s\n")
    text.append(f"W  {format_bytes(system.disk_write_bps)}/s")
    return text
