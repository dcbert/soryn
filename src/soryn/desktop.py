"""Desktop / compositor PIDs that are not a CUDA training or inference job.

Insights treat these as noise. The process table still lists them, dimmed.
"""

from __future__ import annotations

from soryn.models.metrics import GPUProcess, GPUState

# Locked in docs/03-insights-engine.md. Do not expand without a spec change.
DESKTOP_NOISE_NAMES: frozenset[str] = frozenset(
    {
        "chrome",
        "chromium",
        "firefox",
        "hyprland",
        "xorg",
        "xorg.bin",
        "gnome-shell",
        "kwin",
        "kwin_wayland",
        "kwin_x11",
        "kitty",
        "alacritty",
        "code",
        "code-oss",
        "slack",
        "discord",
        "qs",  # quickshell / bar — seen on this development box
    }
)


def is_desktop_noise(name: str) -> bool:
    base = name.rsplit("/", 1)[-1].lower()
    if base in DESKTOP_NOISE_NAMES:
        return True
    # Chromium helpers: chrome, chrome-sandbox, chromium-browser
    return base.startswith("chrome") or base.startswith("chromium")


def is_compute_pid(proc: GPUProcess) -> bool:
    if is_desktop_noise(proc.name):
        return False
    return proc.kind in {"compute", "mps"}


def compute_pids(gpu: GPUState) -> tuple[GPUProcess, ...]:
    return tuple(proc for proc in gpu.processes if is_compute_pid(proc))
