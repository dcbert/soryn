from __future__ import annotations

import pytest
from textual.app import App, ComposeResult

from soryn.models.metrics import GPUProcess
from soryn.widgets.process_table import ProcessTable
from tests.conftest import make_gpu, make_snapshot


class _TableApp(App[None]):
    def compose(self) -> ComposeResult:
        yield ProcessTable()


@pytest.mark.asyncio
async def test_zero_vram_shows_zero_and_unknown_shows_dash() -> None:
    procs = (
        GPUProcess(pid=10, name="unknown", vram_used_bytes=None),
        GPUProcess(pid=20, name="zero", vram_used_bytes=0),
        GPUProcess(pid=30, name="big", vram_used_bytes=2 * 1024**3),
    )
    snapshot = make_snapshot(gpus=(make_gpu(0, processes=procs),))
    app = _TableApp()
    async with app.run_test() as pilot:
        table = app.query_one(ProcessTable)
        table.update_snapshot(snapshot)
        await pilot.pause()
        rows = [[str(c) for c in table.get_row_at(i)] for i in range(table.row_count)]

    assert [r[2] for r in rows] == ["big", "zero", "unknown"]
    assert rows[0][3] == "2.0 GiB"
    assert rows[1][3] == "0 B"
    assert rows[2][3] == "—"
