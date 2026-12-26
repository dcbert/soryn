from soryn.formatters import bar, format_bytes, format_gbps, format_pct, sparkline, threshold_level


def test_format_bytes_binary() -> None:
    assert format_bytes(24 * 1024**3) == "24.0 GiB"
    assert format_bytes(512) == "512 B"
    assert format_bytes(None) == "—"


def test_format_bytes_rounds_up_to_next_unit() -> None:
    assert format_bytes(1024**2 - 1) == "1.0 MiB"
    assert format_bytes(1024**3 - 1) == "1.0 GiB"
    assert format_bytes(1000**2 - 1, binary=False) == "1.0 MB"
    assert format_bytes(1000**3 - 1, binary=False) == "1.0 GB"
    assert format_bytes(1024**2 - 1, precision=0) == "1 MiB"
    assert format_bytes(1024**2 - 1, precision=3) == "1023.999 KiB"
    assert format_bytes(1024**2 - 1, precision=6) == "1023.999023 KiB"
    assert format_bytes(1024**2 - 512, precision=0) == "1 MiB"
    assert format_bytes(1024**2 - 1024 * 51) == "973.0 KiB"


def test_format_bytes_byte_border() -> None:
    assert format_bytes(1023) == "1023 B"
    assert format_bytes(1024) == "1.0 KiB"
    assert format_bytes(999, binary=False) == "999 B"


def test_format_bytes_largest_unit() -> None:
    assert format_bytes(1024**6 - 1) == "1024.0 PiB"
    assert format_bytes(5000 * 1024**5) == "5000.0 PiB"
    assert format_bytes(1000**6, binary=False) == "1000.0 PB"
    assert format_bytes(1024**8) == f"{1024**3:.1f} PiB"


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
