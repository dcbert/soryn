"""Snapshot sinks: JSONL log and Prometheus textfile. No invented MFU."""

from __future__ import annotations

import json
import os
import stat
import tempfile
from pathlib import Path

from soryn.models.metrics import Snapshot


def append_jsonl(path: str | Path, snapshot: Snapshot) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(snapshot.to_dict(), default=str)
    with target.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def write_prom(path: str | Path, snapshot: Snapshot) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        mode = stat.S_IMODE(target.stat().st_mode)
    except FileNotFoundError:
        mode = 0o644
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    try:
        # mkstemp creates the file as 0600; a collector running as another user must read it.
        os.fchmod(fd, mode)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(render_prom(snapshot))
        os.replace(tmp_name, target)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def render_prom(snapshot: Snapshot) -> str:
    lines = [
        "# HELP soryn_gpu_count Number of GPUs enumerated.",
        "# TYPE soryn_gpu_count gauge",
        f"soryn_gpu_count {snapshot.host.gpu_count}",
    ]
    if snapshot.system.cpu_percent is not None:
        lines.append("# HELP soryn_cpu_busy_ratio Host CPU busy 0-1.")
        lines.append("# TYPE soryn_cpu_busy_ratio gauge")
        lines.append(f"soryn_cpu_busy_ratio {snapshot.system.cpu_percent / 100.0}")
    if snapshot.system.ram_used is not None:
        lines.append("# HELP soryn_ram_used_bytes Host RAM used.")
        lines.append("# TYPE soryn_ram_used_bytes gauge")
        lines.append(f"soryn_ram_used_bytes {snapshot.system.ram_used}")
    for gpu in snapshot.gpus:
        labels = _labels(gpu.index, gpu.uuid, gpu.name)
        if gpu.utilization_gpu is not None:
            _gauge(lines, "soryn_gpu_busy_ratio", gpu.utilization_gpu / 100.0, labels)
        if gpu.memory_used is not None:
            _gauge(lines, "soryn_vram_used_bytes", gpu.memory_used, labels)
        if gpu.memory_total is not None:
            _gauge(lines, "soryn_vram_total_bytes", gpu.memory_total, labels)
        if gpu.pcie and gpu.pcie.tx_kbps is not None:
            _gauge(lines, "soryn_pcie_tx_bytes_per_second", gpu.pcie.tx_kbps * 1024, labels)
        if gpu.pcie and gpu.pcie.rx_kbps is not None:
            _gauge(lines, "soryn_pcie_rx_bytes_per_second", gpu.pcie.rx_kbps * 1024, labels)
        if gpu.power_draw_w is not None:
            _gauge(lines, "soryn_power_watts", gpu.power_draw_w, labels)
        if gpu.temperature_c is not None:
            _gauge(lines, "soryn_temperature_celsius", gpu.temperature_c, labels)
        if gpu.gpm and gpu.gpm.sm_activity is not None:
            _gauge(lines, "soryn_sm_activity_ratio", gpu.gpm.sm_activity / 100.0, labels)
    if snapshot.app is not None and snapshot.app.tokens_per_s is not None:
        src = _escape(snapshot.app.source)
        lines.append("# HELP soryn_app_tokens_per_second Application-reported tokens/s.")
        lines.append("# TYPE soryn_app_tokens_per_second gauge")
        lines.append(f'soryn_app_tokens_per_second{{source="{src}"}} {snapshot.app.tokens_per_s}')
    return "\n".join(lines) + "\n"


def _gauge(lines: list[str], name: str, value: float, labels: str) -> None:
    if not any(line.startswith(f"# HELP {name} ") for line in lines):
        lines.append(f"# HELP {name} Soryn export.")
        lines.append(f"# TYPE {name} gauge")
    lines.append(f"{name}{{{labels}}} {value}")


def _labels(index: int, uuid: str, name: str) -> str:
    return f'gpu="{index}",uuid="{_escape(uuid)}",name="{_escape(name)}"'


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
