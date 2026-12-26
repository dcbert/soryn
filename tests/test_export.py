import json
import os
import stat
from pathlib import Path

import pytest

from soryn import export
from soryn.export import append_jsonl, render_prom, write_prom
from soryn.export import _escape, append_jsonl, render_prom, write_prom
from soryn.models.metrics import AppMetrics
from tests.conftest import make_snapshot


def test_jsonl_matches_to_dict(tmp_path: Path) -> None:
    snap = make_snapshot()
    path = tmp_path / "out.jsonl"
    append_jsonl(path, snap)
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert set(loaded) == set(snap.to_dict())
    assert "gpus" in loaded
    assert "mfu" not in loaded


def test_prom_has_core_metrics_not_mfu() -> None:
    snap = make_snapshot()
    text = render_prom(snap)
    assert "soryn_gpu_busy_ratio" in text
    assert "soryn_vram_used_bytes" in text
    assert "soryn_pcie_tx_bytes_per_second" in text
    assert "mfu" not in text.lower()


def test_prom_app_tokens_only_from_hook() -> None:
    snap = make_snapshot(app=AppMetrics(source="vllm", tokens_per_s=12.5))
    text = render_prom(snap)
    assert "soryn_app_tokens_per_second" in text
    assert 'source="vllm"' in text


def test_write_prom(tmp_path: Path) -> None:
    path = tmp_path / "soryn.prom"
    write_prom(path, make_snapshot())
    assert path.is_file()
    assert "soryn_gpu_count" in path.read_text(encoding="utf-8")


def test_write_prom_content_matches_render(tmp_path: Path) -> None:
    snap = make_snapshot()
    path = tmp_path / "soryn.prom"
    write_prom(path, snap)
    assert path.read_text(encoding="utf-8") == render_prom(snap)
    assert [p.name for p in tmp_path.iterdir()] == ["soryn.prom"]


def test_write_prom_replaces_old_file(tmp_path: Path) -> None:
    path = tmp_path / "soryn.prom"
    path.write_text("old_metric 1\n", encoding="utf-8")
    snap = make_snapshot()
    write_prom(path, snap)
    text = path.read_text(encoding="utf-8")
    assert "old_metric" not in text
    assert text == render_prom(snap)
    assert [p.name for p in tmp_path.iterdir()] == ["soryn.prom"]


def test_write_prom_new_file_is_world_readable(tmp_path: Path) -> None:
    path = tmp_path / "soryn.prom"
    write_prom(path, make_snapshot())
    assert stat.S_IMODE(path.stat().st_mode) == 0o644


def test_write_prom_keeps_existing_mode(tmp_path: Path) -> None:
    path = tmp_path / "soryn.prom"
    path.write_text("old_metric 1\n", encoding="utf-8")
    path.chmod(0o640)
    write_prom(path, make_snapshot())
    assert stat.S_IMODE(path.stat().st_mode) == 0o640


def test_write_prom_failed_write_keeps_old_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "soryn.prom"
    path.write_text("old_metric 1\n", encoding="utf-8")

    def broken_fdopen(*args: object, **kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(export.os, "fdopen", broken_fdopen)
    with pytest.raises(OSError, match="disk full"):
        write_prom(path, make_snapshot())
    monkeypatch.undo()
    assert path.read_text(encoding="utf-8") == "old_metric 1\n"
    assert [p.name for p in tmp_path.iterdir()] == ["soryn.prom"]


def test_write_prom_failed_replace_keeps_old_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "soryn.prom"
    path.write_text("old_metric 1\n", encoding="utf-8")

    def broken_replace(*args: object, **kwargs: object) -> None:
        raise OSError("rename failed")

    monkeypatch.setattr(export.os, "replace", broken_replace)
    with pytest.raises(OSError, match="rename failed"):
        write_prom(path, make_snapshot())
    monkeypatch.undo()
    assert path.read_text(encoding="utf-8") == "old_metric 1\n"
    assert [p.name for p in tmp_path.iterdir()] == ["soryn.prom"]


def test_write_prom_temp_name_is_unique_and_not_prom(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []
    real_replace = os.replace

    def spy(src: str, dst: Path) -> None:
        seen.append(Path(src).name)
        real_replace(src, dst)

    monkeypatch.setattr(export.os, "replace", spy)
    path = tmp_path / "soryn.prom"
    write_prom(path, make_snapshot())
    write_prom(path, make_snapshot())
    assert len(seen) == 2
    assert seen[0] != seen[1]
    for name in seen:
        assert name.startswith(".soryn.prom.")
        assert name.endswith(".tmp")
        assert not name.endswith(".prom")
def test_escape_backslash() -> None:
    assert _escape("a\\b") == "a\\\\b"


def test_escape_double_quote() -> None:
    assert _escape('a"b') == 'a\\"b'


def test_escape_line_break() -> None:
    assert _escape("a\nb") == "a\\nb"


def test_escape_all_three() -> None:
    assert _escape('\\"\n') == '\\\\\\"\\n'


def test_escape_literal_backslash_n_differs_from_line_break() -> None:
    assert _escape("a\\nb") == "a\\\\nb"
    assert _escape("a\\nb") != _escape("a\nb")
