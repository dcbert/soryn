from pathlib import Path

import pytest

from soryn.config import Config, load_config, merge_config


def test_missing_config_is_defaults(tmp_path: Path) -> None:
    cfg, warnings = load_config(tmp_path / "nope.toml")
    assert cfg == Config()
    assert warnings == ()


def test_unknown_keys_are_ignored(tmp_path: Path) -> None:
    path = tmp_path / "cfg.toml"
    path.write_text('interval = 0.5\nfrobnicate = 1\n', encoding="utf-8")
    cfg, warnings = load_config(path)
    assert cfg.interval == 0.5
    assert any("frobnicate" in w for w in warnings)


def test_cli_overrides_file() -> None:
    base = Config(interval=2.0, dcgm=False)
    merged = merge_config(base, interval=0.5, dcgm=True, log_path=None)
    assert merged.interval == 0.5
    assert merged.dcgm is True


def test_bool_coercion(tmp_path: Path) -> None:
    path = tmp_path / "cfg.toml"
    path.write_text('dcgm = true\ndcgm_prof = false\n', encoding="utf-8")
    cfg, warnings = load_config(path)
    assert cfg.dcgm is True
    assert cfg.dcgm_prof is False
    assert warnings == ()


@pytest.mark.parametrize(
    ("line", "key"),
    [
        ("history_size = true", "history_size"),
        ("interval = true", "interval"),
        ("history_size = 2.7", "history_size"),
        ("log_path = 5", "log_path"),
        ('history_size = "60"', "history_size"),
        ('interval = "0.5"', "interval"),
        ('dcgm = "true"', "dcgm"),
        ("dcgm = 1", "dcgm"),
        ("theme = 5", "theme"),
        ("interval = [1]", "interval"),
    ],
)
def test_wrong_type_warns_and_uses_default(tmp_path: Path, line: str, key: str) -> None:
    path = tmp_path / "cfg.toml"
    path.write_text(line + "\n", encoding="utf-8")
    cfg, warnings = load_config(path)
    assert getattr(cfg, key) == getattr(Config(), key)
    assert len(warnings) == 1
    assert key in warnings[0]


def test_whole_numbers_are_accepted(tmp_path: Path) -> None:
    path = tmp_path / "cfg.toml"
    path.write_text("interval = 1\nhistory_size = 60.0\n", encoding="utf-8")
    cfg, warnings = load_config(path)
    assert cfg.interval == 1.0
    assert isinstance(cfg.interval, float)
    assert cfg.history_size == 60
    assert isinstance(cfg.history_size, int)
    assert warnings == ()


def test_string_path_is_accepted(tmp_path: Path) -> None:
    path = tmp_path / "cfg.toml"
    path.write_text('log_path = "/var/log/soryn.jsonl"\nprom_file = ""\n', encoding="utf-8")
    cfg, warnings = load_config(path)
    assert cfg.log_path == "/var/log/soryn.jsonl"
    assert cfg.prom_file is None
    assert warnings == ()
