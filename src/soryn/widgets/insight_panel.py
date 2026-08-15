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

    def update_snapshot(self, snapshot: Snapshot, *, limit: int | None = None) -> None:
        insights = snapshot.insights if limit is None else snapshot.insights[:limit]
        self.update(_render(insights))


def _render(insights: tuple[Insight, ...] | list[Insight]) -> RenderableType:
    if not insights:
        return Text("No issues detected on this sample.", style="dim")
    lines: list[Text] = []
    for insight in insights:
        mark, style = _MARK.get(insight.severity, ("·", "white"))
        line = Text()
        line.append(f"{mark} ", style=style)
        line.append(insight.message)
        lines.append(line)
    return Group(*lines)
