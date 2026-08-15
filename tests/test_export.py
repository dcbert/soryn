import json
from pathlib import Path

from soryn.export import append_jsonl, render_prom, write_prom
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
