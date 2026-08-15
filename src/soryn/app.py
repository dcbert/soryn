"""Textual application: worker-thread collection, UI consumes Snapshots."""

from __future__ import annotations

from textual.app import App
from textual.binding import Binding

from soryn.config import Config
from soryn.models.metrics import Snapshot
from soryn.monitor import Monitor
from soryn.screens.gpu_detail import GPUDetailScreen
from soryn.screens.help import HelpScreen
from soryn.screens.overview import OverviewScreen
from soryn.screens.processes import ProcessesScreen
from soryn.theme import render_css


class SorynApp(App[None]):
    TITLE = "Soryn"
    CSS = render_css("dark")
    BINDINGS = [
        Binding("q", "quit", "Quit"),
        Binding("question_mark", "help", "Help"),
        Binding("1", "show_overview", "Overview"),
        Binding("2", "show_processes", "Processes"),
        Binding("d", "gpu_detail", "GPU detail"),
        Binding("left_square_bracket", "prev_gpu", "Prev GPU", show=False),
        Binding("right_square_bracket", "next_gpu", "Next GPU", show=False),
    ]

    def __init__(self, config: Config | None = None, *, monitor: Monitor | None = None) -> None:
        self.config = config or Config()
        super().__init__()
        self.monitor = monitor or Monitor(self.config)
        self.snapshot: Snapshot | None = None
        self.selected_gpu = 0

    def on_mount(self) -> None:
        self.monitor.start()
        self.push_screen(OverviewScreen())
        self.set_interval(self.config.interval, self._kick)
        self._kick()

    def on_unmount(self) -> None:
        self.monitor.stop()

    def _kick(self) -> None:
        self.run_worker(self._poll, exclusive=True, thread=True, group="collect")

    def _poll(self) -> None:
        snapshot = self.monitor.collect()
        self.call_from_thread(self._apply, snapshot)

    def _apply(self, snapshot: Snapshot) -> None:
        self.snapshot = snapshot
        if snapshot.gpus:
            indexes = [gpu.index for gpu in snapshot.gpus]
            if self.selected_gpu not in indexes:
                self.selected_gpu = indexes[0]
        screen = self.screen
        if isinstance(screen, OverviewScreen):
            screen.apply_snapshot(snapshot, self.config.interval)
        elif isinstance(screen, GPUDetailScreen):
            screen.apply_snapshot(snapshot, self.selected_gpu)
        elif isinstance(screen, ProcessesScreen):
            screen.apply_snapshot(snapshot)

    def action_show_overview(self) -> None:
        self._show(OverviewScreen)

    def action_show_processes(self) -> None:
        self._show(ProcessesScreen)

    def action_gpu_detail(self) -> None:
        self._show(GPUDetailScreen)

    def action_help(self) -> None:
        self.push_screen(HelpScreen())

    def action_prev_gpu(self) -> None:
        self._nudge_gpu(-1)

    def action_next_gpu(self) -> None:
        self._nudge_gpu(1)

    def _nudge_gpu(self, delta: int) -> None:
        if not self.snapshot or not self.snapshot.gpus:
            return
        indexes = [gpu.index for gpu in self.snapshot.gpus]
        try:
            pos = indexes.index(self.selected_gpu)
        except ValueError:
            pos = 0
        self.selected_gpu = indexes[(pos + delta) % len(indexes)]
        if isinstance(self.screen, GPUDetailScreen):
            self.screen.apply_snapshot(self.snapshot, self.selected_gpu)
        else:
            self.notify(f"Selected GPU {self.selected_gpu}")

    def _show(self, screen_cls: type) -> None:
        if isinstance(self.screen, screen_cls):
            return
        # Keep Help as a modal on top; replace the current working screen.
        if isinstance(self.screen, HelpScreen):
            return
        if isinstance(self.screen, OverviewScreen) and screen_cls is OverviewScreen:
            return
        # Pop non-overview screens back to overview, then push the target.
        while not isinstance(self.screen, OverviewScreen) and len(self.screen_stack) > 1:
            self.pop_screen()
        if screen_cls is OverviewScreen:
            if self.snapshot is not None and isinstance(self.screen, OverviewScreen):
                self.screen.apply_snapshot(self.snapshot, self.config.interval)
            return
        self.push_screen(screen_cls())
