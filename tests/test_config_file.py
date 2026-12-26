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


def test_non_utf8_config_warns_and_uses_defaults(tmp_path: Path) -> None:
    path = tmp_path / "cfg.toml"
    path.write_bytes(b'theme = "\xe9"\n')
    cfg, warnings = load_config(path)
    assert cfg == Config()
    assert len(warnings) == 1
    assert str(path) in warnings[0]
    assert "UTF-8" in warnings[0]


def test_unreadable_config_warns_and_uses_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "cfg.toml"
    path.write_text('interval = 0.5\n', encoding="utf-8")

    def deny(self: Path, *args: object, **kwargs: object) -> str:
        raise PermissionError(13, "Permission denied", str(self))

    monkeypatch.setattr(Path, "read_text", deny)
    cfg, warnings = load_config(path)
    assert cfg == Config()
    assert len(warnings) == 1
    assert str(path) in warnings[0]
    assert "Permission denied" in warnings[0]
