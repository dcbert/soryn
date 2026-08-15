from soryn.desktop import compute_pids, is_compute_pid, is_desktop_noise
from soryn.models.metrics import GPUProcess
from tests.conftest import make_gpu


def test_desktop_noise_names() -> None:
    assert is_desktop_noise("chrome")
    assert is_desktop_noise("chrome-sandbox")
    assert is_desktop_noise("Hyprland")
    assert is_desktop_noise("Code")
    assert is_desktop_noise("kitty")
    assert not is_desktop_noise("python")
    assert not is_desktop_noise("vllm")


def test_compute_pids_skip_desktop() -> None:
    gpu = make_gpu(
        processes=(
            GPUProcess(1, "chrome", 100, "compute"),
            GPUProcess(2, "python", 8 * 1024**3, "compute"),
            GPUProcess(3, "Hyprland", 50, "graphics"),
        )
    )
    pids = compute_pids(gpu)
    assert [p.name for p in pids] == ["python"]
    assert is_compute_pid(pids[0])
