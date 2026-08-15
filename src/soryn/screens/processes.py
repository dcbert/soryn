"""Process-focus view."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.screen import Screen
from textual.widgets import Footer, Static

from soryn.models.metrics import Snapshot
from soryn.widgets.process_table import ProcessTable


class ProcessesScreen(Screen[None]):
    BINDINGS = [
        Binding("escape", "app.pop_screen", "Back"),
        Binding("1", "app.show_overview", "Overview"),
        Binding("a", "toggle_all", "All PIDs"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self._show_all = False
        self._snapshot: Snapshot | None = None

    def compose(self) -> ComposeResult:
        yield Static(id="proc-title")
        yield ProcessTable(id="proc-table")
        yield Footer()

    def on_mount(self) -> None:
        snapshot = getattr(self.app, "snapshot", None)
        if snapshot is not None:
            self.apply_snapshot(snapshot)

    def apply_snapshot(self, snapshot: Snapshot) -> None:
        self._snapshot = snapshot
        mode = "all PIDs" if self._show_all else "CUDA compute (a = all)"
        self.query_one("#proc-title", Static).update(f"GPU processes — {mode}")
        self.query_one(ProcessTable).update_snapshot(snapshot, compute_only=not self._show_all)

    def action_toggle_all(self) -> None:
        self._show_all = not self._show_all
        if self._snapshot is not None:
            self.apply_snapshot(self._snapshot)
