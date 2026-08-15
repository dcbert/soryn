"""Plain-language diagnosis from the rule engine."""

from __future__ import annotations

from rich.console import Group, RenderableType
from rich.text import Text
from textual.widgets import Static

from soryn.models.metrics import Insight, Snapshot

_MARK = {
    "critical": ("!", "bold red"),
    "warning": ("*", "bold yellow"),
    "info": ("·", "cyan"),
}


class InsightPanel(Static):
    DEFAULT_CSS = """
    InsightPanel {
        height: 1fr;
        border: tall #30363d;
        padding: 0 1;
    }
    """

    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self.border_title = "Insights"
        self._signature: tuple[tuple[object, ...], ...] | None = None

    def update_snapshot(self, snapshot: Snapshot, *, limit: int | None = None) -> None:
        insights = snapshot.insights if limit is None else snapshot.insights[:limit]
        signature = tuple((i.severity, i.code, i.gpu_index, i.message) for i in insights)
        if signature == self._signature:
            return
        self._signature = signature
        self.update(_render(insights))


def _render(insights: tuple[Insight, ...] | list[Insight]) -> RenderableType:
    if not insights:
        return Text("No active diagnosis.", style="dim")
    lines: list[Text] = []
    for insight in insights:
        mark, style = _MARK.get(insight.severity, ("·", "white"))
        line = Text()
        line.append(f"{mark} ", style=style)
        line.append(insight.message)
        lines.append(line)
    return Group(*lines)
