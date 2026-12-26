from soryn.main import render_snapshot
from soryn.widgets.gpu_card import render_gpu_card
from tests.conftest import make_gpu, make_pcie, make_snapshot


def test_render_snapshot_mentions_gpu_and_insights() -> None:
    from soryn.models.metrics import Insight

    snap = make_snapshot(
        gpus=(make_gpu(),),
        insights=(Insight("warning", "demo", "demo insight", 0),),
    )
    text = render_snapshot(snap)
    assert "GPU 0" in text
    assert "RTX 4090" in text
    assert "demo insight" in text
    assert "PCIe" in text
    assert "GPU busy" in text
    assert "Mem-ctrl" in text


def test_gpu_card_uses_locked_labels() -> None:
    from io import StringIO

    from rich.console import Console

    gpu = make_gpu(pcie=make_pcie(gen_current=1, gen_max=5, width_current=16, width_max=16))
    buf = StringIO()
    Console(file=buf, width=80, color_system=None, force_terminal=False).print(render_gpu_card(gpu))
    out = buf.getvalue()
    assert "GPU busy" in out
    assert "Mem-ctrl" in out
    assert "max Gen5 x16" in out


def test_json_without_once_exits_2_before_monitor(monkeypatch, capsys) -> None:
    import pytest

    from soryn import main as main_mod

    def fail(*_args, **_kwargs):
        pytest.fail("must not start before the --json check")

    monkeypatch.setattr(main_mod, "load_config", fail)
    monkeypatch.setattr(main_mod, "Monitor", fail)
    assert main_mod.main(["--json"]) == 2
    captured = capsys.readouterr()
    assert "--json needs --once" in captured.err
    assert captured.out == ""
