#!/usr/bin/env python3
"""Render README screenshots from a frozen demo snapshot (no live NVML)."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

# Headless CI / agent shells often set NO_COLOR. Screenshots need the real theme.
os.environ.pop("NO_COLOR", None)
os.environ["FORCE_COLOR"] = "1"
if os.environ.get("TERM", "dumb") in {"dumb", ""}:
    os.environ["TERM"] = "xterm-256color"

from soryn.app import SorynApp
from soryn.config import Config
from soryn.models.metrics import (
    AppMetrics,
    GPMState,
    GPUProcess,
    GPUState,
    HostInfo,
    Insight,
    PCIeLink,
    Snapshot,
    SystemState,
)
from soryn.screens.gpu_detail import GPUDetailScreen
from soryn.screens.help import HelpScreen
from soryn.screens.overview import OverviewScreen
from soryn.screens.processes import ProcessesScreen

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images"


class FrozenMonitor:
    """Stand-in so the app never opens NVML or writes a journal."""

    def __init__(self, snapshot: Snapshot) -> None:
        self._snapshot = snapshot
        self.journal = None
        self.history: tuple[Snapshot, ...] = (snapshot,)

    def start(self) -> None:
        return None

    def stop(self) -> None:
        return None

    def collect(self) -> Snapshot:
        return self._snapshot


def demo_snapshot() -> Snapshot:
    """A decode-shaped load: high busy + high mem-ctrl, quiet PCIe after load."""
    vram_total = int(15.9 * 1024**3)
    vram_used = int(14.2 * 1024**3)
    gpu = GPUState(
        index=0,
        name="NVIDIA GeForce RTX 5080",
        uuid="GPU-demo",
        utilization_gpu=91.0,
        utilization_memory=84.0,
        memory_used=vram_used,
        memory_total=vram_total,
        memory_free=vram_total - vram_used,
        memory_reserved=431 * 1024**2,
        power_draw_w=278.0,
        power_limit_w=360.0,
        temperature_c=67,
        clock_sm_mhz=2610,
        clock_mem_mhz=30000,
        clock_sm_max_mhz=3090,
        clock_mem_max_mhz=30000,
        pcie=PCIeLink(
            gen_current=5,
            gen_max=5,
            width_current=16,
            width_max=16,
            tx_kbps=int(0.18 * 1_000_000_000 / 1024),
            rx_kbps=int(0.04 * 1_000_000_000 / 1024),
            replay_counter=0,
        ),
        gpm=GPMState(
            available=True,
            sm_activity=62.0,
            occupancy=38.0,
            tensor=11.0,
            dram=81.0,
            pcie_tx_mibps=170.0,
            pcie_rx_mibps=40.0,
        ),
        processes=(
            GPUProcess(18421, "vllm", 13 * 1024**3, "compute", sm_util=88.0),
            GPUProcess(2104, "chrome", 180 * 1024**2, "graphics"),
            GPUProcess(1564, "Hyprland", 90 * 1024**2, "graphics"),
        ),
    )
    return Snapshot(
        timestamp=1_700_000_000.0,
        host=HostInfo(
            hostname="lab",
            driver_version="610.57",
            cuda_version="13.3",
            gpu_count=1,
            nvml_available=True,
            gpm_available=True,
        ),
        gpus=(gpu,),
        system=SystemState(
            hostname="lab",
            cpu_percent=22.0,
            cpu_per_core=(18.0, 24.0, 20.0, 26.0),
            load_avg=(1.4, 1.1, 0.8),
            ram_total=32 * 1024**3,
            ram_used=18 * 1024**3,
            ram_available=14 * 1024**3,
            swap_total=8 * 1024**3,
            swap_used=0,
            disk_read_bps=2_400_000.0,
            disk_write_bps=180_000.0,
        ),
        insights=(
            Insight(
                "warning",
                "mem_bandwidth_bound",
                (
                    "GPU 0 looks memory-bandwidth bound (busy 91% · DRAM/mem-ctrl 84%). "
                    "Typical of LLM decode at small batch — raise batch, use paged/"
                    "quantized KV, or more memory-efficient attention if you need "
                    "throughput. This is not MFU."
                ),
                0,
                "high",
                8,
            ),
        ),
        app=AppMetrics(source="vllm", tokens_per_s=48.2, running=1, waiting=0),
    )


async def _capture() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    snap = demo_snapshot()
    app = SorynApp(Config(interval=1.0, insight_log=False), monitor=FrozenMonitor(snap))
    async with app.run_test(size=(120, 42)) as pilot:
        app._apply(snap)
        await pilot.pause()
        assert isinstance(app.screen, OverviewScreen)
        app.save_screenshot("overview.svg", path=str(OUT))

        await pilot.press("2")
        await pilot.pause()
        assert isinstance(app.screen, ProcessesScreen)
        app._apply(snap)
        await pilot.press("a")
        await pilot.pause()
        app.save_screenshot("processes.svg", path=str(OUT))

        app.action_gpu_detail()
        await pilot.pause()
        assert isinstance(app.screen, GPUDetailScreen)
        app._apply(snap)
        await pilot.pause()
        app.save_screenshot("detail.svg", path=str(OUT))

        await pilot.press("question_mark")
        await pilot.pause()
        assert isinstance(app.screen, HelpScreen)
        app.save_screenshot("help.svg", path=str(OUT))


def main() -> None:
    asyncio.run(_capture())
    written = sorted(OUT.glob("*.svg"))
    for path in written:
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
