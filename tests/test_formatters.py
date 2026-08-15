from soryn.formatters import bar, format_bytes, format_gbps, format_pct, sparkline, threshold_level


def test_format_bytes_binary() -> None:
    assert format_bytes(24 * 1024**3) == "24.0 GiB"
    assert format_bytes(512) == "512 B"
    assert format_bytes(None) == "—"


def test_format_pct_and_gbps() -> None:
    assert format_pct(84.2, 0) == "84%"
    assert format_pct(None) == "—"
    assert format_gbps(2.5) == "2.50 GB/s"
    assert format_gbps(0.004) == "4 MB/s"


def test_bar_clamps() -> None:
    assert bar(0, 4) == "░░░░"
    assert bar(1, 4) == "████"
    assert bar(None, 4) == "░░░░"
    assert len(bar(0.5, 10)) == 10


def test_sparkline_empty_and_flat() -> None:
    assert sparkline([], 8) == " " * 8
    assert sparkline([3, 3, 3], 4) == "▁" * 4
    drawn = sparkline([0, 1, 2, 3, 4, 5, 6, 7], 8)
    assert len(drawn) == 8
    assert drawn[0] == "▁"
    assert drawn[-1] == "█"


def test_threshold_level() -> None:
    assert threshold_level(10) == "ok"
    assert threshold_level(80) == "warn"
    assert threshold_level(95) == "critical"
    assert threshold_level(None) == "unknown"
