"""Filterable table of GPU processes across every card."""

from __future__ import annotations

from rich.text import Text
from textual.widgets import DataTable

from soryn.desktop import is_compute_pid, is_desktop_noise
from soryn.formatters import format_bytes, format_pct
from soryn.models.metrics import Snapshot


class ProcessTable(DataTable[str]):
    DEFAULT_CSS = """
    ProcessTable {
        height: 1fr;
    }
    """

    def on_mount(self) -> None:
        self.cursor_type = "row"
        self.zebra_stripes = True
        self.add_columns("GPU", "PID", "Name", "VRAM", "Type", "SM%")

    def update_snapshot(
        self,
        snapshot: Snapshot,
        *,
        gpu_index: int | None = None,
        compute_only: bool = False,
    ) -> None:
        self.clear()
        rows: list[tuple[int, int, str, int | None, str, float | None]] = []
        for gpu in snapshot.gpus:
            if gpu_index is not None and gpu.index != gpu_index:
                continue
            for proc in gpu.processes:
                if compute_only and not is_compute_pid(proc):
                    continue
                rows.append(
                    (
                        gpu.index,
                        proc.pid,
                        proc.name,
                        proc.vram_used_bytes,
                        proc.kind,
                        proc.sm_util,
                    )
                )
        rows.sort(key=lambda r: (r[3] is None, -(r[3] or 0), r[0], r[1]))
        for gpu_i, pid, name, vram, kind, sm in rows:
            dim = is_desktop_noise(name)
            self.add_row(
                _cell(str(gpu_i), dim),
                _cell(str(pid), dim),
                _cell(name, dim),
                _cell(format_bytes(vram), dim),
                _cell(kind, dim),
                _cell("—" if sm is None else format_pct(sm), dim),
                key=f"{gpu_i}:{pid}:{kind}",
            )


def _cell(text: str, dim: bool) -> Text | str:
    if not dim:
        return text
    return Text(text, style="dim")
