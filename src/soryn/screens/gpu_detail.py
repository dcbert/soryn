"""Per-GPU detail: full metric dump plus short-history sparklines."""

from __future__ import annotations

from rich.console import Group
from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Vertical, VerticalScroll
from textual.screen import Screen
from textual.widgets import Footer, Static

from soryn.formatters import format_bytes, format_mhz, format_pct, format_temp, format_watts
from soryn.models.metrics import GPUState, Snapshot
from soryn.widgets.gpu_card import render_gpu_card
from soryn.widgets.process_table import ProcessTable
from soryn.widgets.sparkline_history import SparklineHistory


class GPUDetailScreen(Screen[None]):
    BINDINGS = [
        ("escape", "app.pop_screen", "Back"),
        ("1", "app.show_overview", "Overview"),
        ("left", "app.prev_gpu", "Prev GPU"),
        ("right", "app.next_gpu", "Next GPU"),
        ("[", "app.prev_gpu", "Prev GPU"),
        ("]", "app.next_gpu", "Next GPU"),
    ]

    def compose(self) -> ComposeResult:
        yield Static(id="detail-title")
        with VerticalScroll():
            yield Static(id="detail-card")
            yield Static(id="detail-fields")
            with Vertical(id="detail-sparks"):
                yield SparklineHistory("busy", id="spark-util")
                yield SparklineHistory("vram", id="spark-vram")
                yield SparklineHistory("pcie", id="spark-pcie")
                yield SparklineHistory("dram", id="spark-dram")
                yield SparklineHistory("pwr ", id="spark-power")
            yield ProcessTable(id="detail-procs")
        yield Footer()

    def on_mount(self) -> None:
        app = self.app
        snapshot = getattr(app, "snapshot", None)
        if snapshot is not None:
            self.apply_snapshot(snapshot, getattr(app, "selected_gpu", 0))

    def apply_snapshot(self, snapshot: Snapshot, gpu_index: int) -> None:
        if not snapshot.gpus:
            self.query_one("#detail-title", Static).update("No GPUs")
            return
        gpu = _pick(snapshot, gpu_index)
        self.query_one("#detail-title", Static).update(
            Text.from_markup(f"[bold]GPU {gpu.index}[/]  {gpu.name}  [dim]{gpu.uuid}[/]")
        )
        self.query_one("#detail-card", Static).update(render_gpu_card(gpu))
        self.query_one("#detail-fields", Static).update(_fields(gpu))
        self.query_one(ProcessTable).update_snapshot(snapshot, gpu_index=gpu.index)

        util_hist, vram_hist, pcie_hist, dram_hist, pwr_hist = _history_series(
            snapshot, gpu.index, self.app
        )
        self.query_one("#spark-util", SparklineHistory).update_series(util_hist, label="busy")
        self.query_one("#spark-vram", SparklineHistory).update_series(vram_hist, label="vram")
        self.query_one("#spark-pcie", SparklineHistory).update_series(pcie_hist, label="pcie")
        self.query_one("#spark-dram", SparklineHistory).update_series(dram_hist, label="dram")
        self.query_one("#spark-power", SparklineHistory).update_series(pwr_hist, label="pwr ")


def _pick(snapshot: Snapshot, gpu_index: int) -> GPUState:
    for gpu in snapshot.gpus:
        if gpu.index == gpu_index:
            return gpu
    return snapshot.gpus[0]


def _fields(gpu: GPUState) -> Group:
    rows = [
        ("VRAM used / free / reserved", f"{format_bytes(gpu.memory_used)} / {format_bytes(gpu.memory_free)} / {format_bytes(gpu.memory_reserved)}"),
        ("BAR1", f"{format_bytes(gpu.bar1_used)} / {format_bytes(gpu.bar1_total)}"),
        ("Mem-ctrl / DRAM", format_pct(gpu.utilization_memory)),
        ("Power", f"{format_watts(gpu.power_draw_w)} / {format_watts(gpu.power_limit_w)}"),
        ("Temperature", f"{format_temp(gpu.temperature_c)}  (slowdown {format_temp(gpu.temp_slowdown_c)}, shutdown {format_temp(gpu.temp_shutdown_c)})"),
        ("SM clock", f"{format_mhz(gpu.clock_sm_mhz)} / {format_mhz(gpu.clock_sm_max_mhz)}"),
        ("MEM clock", f"{format_mhz(gpu.clock_mem_mhz)} / {format_mhz(gpu.clock_mem_max_mhz)}"),
        ("Fan", "—" if gpu.fan_speed_pct is None else f"{gpu.fan_speed_pct}%"),
        ("Throttle", ", ".join(gpu.throttle_reasons) or "none"),
    ]
    if gpu.pcie:
        rows.append(("PCIe replay counter", str(gpu.pcie.replay_counter) if gpu.pcie.replay_counter is not None else "—"))
        rows.append(("PCIe theoretical", f"{gpu.pcie.theoretical_gbps:.2f} GB/s" if gpu.pcie.theoretical_gbps else "—"))
    if gpu.gpm is not None and gpu.gpm.available:
        gpm = gpu.gpm
        rows.append(("GPM SM act / occupancy", f"{format_pct(gpm.sm_activity)} / {format_pct(gpm.occupancy)}"))
        rows.append(("GPM Tensor / DRAM", f"{format_pct(gpm.tensor)} / {format_pct(gpm.dram)}"))
        rows.append(("GPM FP16 / FP32 / FP64", f"{format_pct(gpm.fp16)} / {format_pct(gpm.fp32)} / {format_pct(gpm.fp64)}"))
        rows.append(
            (
                "GPM PCIe TX / RX",
                f"{_mib(gpm.pcie_tx_mibps)} / {_mib(gpm.pcie_rx_mibps)}",
            )
        )
        if (gpm.nvlink_tx_mibps or 0) > 0 or (gpm.nvlink_rx_mibps or 0) > 0:
            rows.append(("GPM NVLink TX / RX", f"{_mib(gpm.nvlink_tx_mibps)} / {_mib(gpm.nvlink_rx_mibps)}"))
    if gpu.p2p:
        rows.append(("Peers", " · ".join(f"GPU{e.peer_index} {e.kind}" for e in gpu.p2p)))
    if gpu.ecc_enabled is not None or gpu.ecc_sbe is not None or gpu.ecc_dbe is not None:
        rows.append(
            (
                "ECC SBE / DBE / retired",
                f"{gpu.ecc_sbe} / {gpu.ecc_dbe} / {gpu.retired_pages}  "
                f"(enabled={gpu.ecc_enabled})",
            )
        )
    if gpu.mig_enabled:
        rows.append(("MIG", "on (parent)"))
    if gpu.parent_index is not None:
        rows.append(("MIG instance", f"{gpu.parent_index}.{gpu.mig_id}"))
    lines = [Text("Full sample", style="bold")]
    for label, value in rows:
        line = Text()
        line.append(f"  {label:<28}", style="dim")
        line.append(value)
        lines.append(line)
    return Group(*lines)


def _mib(value: float | None) -> str:
    return "—" if value is None else f"{value:.0f} MiB/s"


def _history_series(
    snapshot: Snapshot, gpu_index: int, app: object
) -> tuple[list[float], list[float], list[float], list[float], list[float]]:
    history = getattr(app, "monitor", None)
    samples = history.history if history is not None else (snapshot,)
    util: list[float] = []
    vram: list[float] = []
    pcie: list[float] = []
    dram: list[float] = []
    power: list[float] = []
    for snap in samples:
        gpu = next((g for g in snap.gpus if g.index == gpu_index), None)
        if gpu is None:
            continue
        if gpu.sm_or_busy is not None:
            util.append(gpu.sm_or_busy)
        if gpu.vram_pct is not None:
            vram.append(gpu.vram_pct)
        if gpu.pcie is not None:
            pcie.append(max(gpu.pcie.tx_gbps or 0.0, gpu.pcie.rx_gbps or 0.0))
        if gpu.dram_or_ctrl is not None:
            dram.append(gpu.dram_or_ctrl)
        if gpu.power_draw_w is not None:
            power.append(gpu.power_draw_w)
    return util, vram, pcie, dram, power
