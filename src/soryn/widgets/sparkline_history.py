"""Short-history sparkline for a named GPU series."""

from __future__ import annotations

from collections.abc import Sequence

from rich.text import Text
from textual.widgets import Static

from soryn.formatters import sparkline


class SparklineHistory(Static):
    DEFAULT_CSS = """
    SparklineHistory {
        height: 1;
    }
    """

    def __init__(self, label: str = "", **kwargs: object) -> None:
        super().__init__(**kwargs)
        self._label = label
        self._values: tuple[float, ...] = ()

    def update_series(self, values: Sequence[float], *, label: str | None = None) -> None:
        if label is not None:
            self._label = label
        self._values = tuple(values)
        self.update(self.render())

    def render(self) -> Text:
        width = max(8, self.size.width - len(self._label) - 2) if self.size.width else 24
        line = Text()
        if self._label:
            line.append(f"{self._label} ", style="dim")
        line.append(sparkline(self._values, width=width), style="cyan")
        return line
