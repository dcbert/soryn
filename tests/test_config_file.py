from pathlib import Path

import pytest

from soryn.config import Config, load_config, merge_config
from soryn.main import main


def test_missing_config_is_defaults(tmp_path: Path) -> None:
    missing = tmp_path / "nope.toml"
    cfg, warnings = load_config(missing)
    assert cfg == Config()
    assert warnings == (f"config file not found, using defaults: {missing}",)


def test_config_path_not_a_file_warns(tmp_path: Path) -> None:
    cfg, warnings = load_config(tmp_path)
    assert cfg == Config()
    assert warnings == (f"config path is not a regular file, using defaults: {tmp_path}",)


def test_missing_config_from_env_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = tmp_path / "typo.toml"
    monkeypatch.setenv("SORYN_CONFIG", str(missing))
    cfg, warnings = load_config()
    assert cfg == Config()
    assert warnings == (f"config file not found, using defaults: {missing}",)


def test_missing_default_config_is_silent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SORYN_CONFIG", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setenv("APPDATA", str(tmp_path))
    cfg, warnings = load_config()
    assert cfg == Config()
    assert warnings == ()


def test_cli_missing_config_warns_on_stderr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "typo.toml"
    report_dir = tmp_path / "insights"
    main(["--config", str(missing), "--report", "--insight-log", str(report_dir)])
    err = capsys.readouterr().err
    assert f"soryn: config file not found, using defaults: {missing}" in err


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
