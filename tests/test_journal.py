import json
from pathlib import Path

from soryn.config import Config
from soryn.journal import (
    TUNE_HINTS,
    InsightJournal,
    format_duration,
    latest_session_text,
    read_report,
)
from soryn.main import main
from soryn.models.metrics import Insight
from soryn.monitor import Monitor
from tests.conftest import make_gpu, make_snapshot
from tests.test_monitor import FakeGpu, FakeSystem


def _snap(ts: float, *insights: Insight, **kwargs):
    return make_snapshot(timestamp=ts, insights=insights, **kwargs)


def test_format_duration() -> None:
    assert format_duration(0) == "0s"
    assert format_duration(8) == "8s"
    assert format_duration(90) == "1m 30s"
    assert format_duration(3600) == "1h 00m"


def test_journal_records_start_and_end_once(tmp_path: Path) -> None:
    journal = InsightJournal(tmp_path, stamp="sess")
    fired = Insight(
        "warning",
        "mem_bandwidth_bound",
        "GPU 0 looks memory-bandwidth bound (busy 90%).",
        0,
    )
    journal.observe(_snap(1_700_000_000.0, fired, gpus=(make_gpu(utilization_gpu=90, utilization_memory=85),)))
    journal.observe(_snap(1_700_000_005.0, fired, gpus=(make_gpu(utilization_gpu=90, utilization_memory=85),)))
    journal.observe(_snap(1_700_000_020.0, gpus=(make_gpu(utilization_gpu=10),)))
    journal.close()

    events = [json.loads(line) for line in journal.jsonl.read_text(encoding="utf-8").splitlines()]
    kinds = [row["event"] for row in events]
    assert kinds == ["start", "end", "session"]
    assert events[0]["code"] == "mem_bandwidth_bound"
    assert events[1]["duration_s"] == 20.0

    text = journal.text.read_text(encoding="utf-8")
    assert "WHAT TO TUNE FIRST" in text
    assert "mem_bandwidth_bound" in text
    assert TUNE_HINTS["mem_bandwidth_bound"] in text
    assert "20s" in text
    assert "busy 90%" in text


def test_idle_is_logged_but_not_ranked_as_a_knob(tmp_path: Path) -> None:
    journal = InsightJournal(tmp_path, stamp="idle")
    idle = Insight("info", "idle", "No active CUDA workload detected.")
    bw = Insight("warning", "mem_bandwidth_bound", "GPU 0 looks memory-bandwidth bound.", 0)
    journal.observe(_snap(100.0, idle))
    journal.observe(_snap(110.0, bw, gpus=(make_gpu(utilization_gpu=90, utilization_memory=85),)))
    journal.observe(_snap(140.0))
    journal.close()
    text = journal.text.read_text(encoding="utf-8")
    first = text.split("TIME IN EACH DIAGNOSIS")[0]
    assert "1. mem_bandwidth_bound" in first
    assert "1. idle" not in first
    assert "idle" in text.split("TIME IN EACH DIAGNOSIS")[1]


def test_latest_session_and_report(tmp_path: Path) -> None:
    older = InsightJournal(tmp_path, stamp="20260101T000000Z")
    older.observe(_snap(1.0, Insight("info", "idle", "idle")))
    older.close(_snap(2.0))
    newer = InsightJournal(tmp_path, stamp="20260102T000000Z")
    newer.observe(_snap(3.0, Insight("warning", "cpu_starved", "starved", 0)))
    newer.close(_snap(4.0))

    found = latest_session_text(tmp_path)
    assert found is not None
    assert found.parent.name == "20260102T000000Z"
    report = read_report(None, default_root=tmp_path)
    assert "cpu_starved" in report
    assert "starved" in report


def test_main_report_prints_latest(tmp_path: Path, capsys) -> None:
    journal = InsightJournal(tmp_path, stamp="cli")
    journal.observe(_snap(1.0, Insight("warning", "transfer_bound", "data loader", 0)))
    journal.close(_snap(5.0))
    rc = main(["--insight-log", str(tmp_path), "--report"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "transfer_bound" in out
    assert "DataLoader" in out or "data loader" in out


def test_main_report_missing(tmp_path: Path) -> None:
    rc = main(["--insight-log", str(tmp_path / "empty"), "--report"])
    assert rc == 1


def test_monitor_writes_journal_when_dir_set(tmp_path: Path) -> None:
    mon = Monitor(
        Config(insight_log=True, insight_log_dir=str(tmp_path), history_size=8),
        gpu=FakeGpu(),
        system=FakeSystem(),
    )
    with mon:
        mon.collect()
        mon.collect()
    assert mon.journal is not None
    assert mon.journal.text.is_file()
    assert "Soryn insight journal" in mon.journal.text.read_text(encoding="utf-8")


def test_monitor_does_not_write_home_without_dir() -> None:
    mon = Monitor(Config(), gpu=FakeGpu(), system=FakeSystem())
    assert mon.journal is None
    mon.collect()
    mon.stop()
