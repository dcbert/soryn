"""Session insight journal: episodes a user can re-read to decide what to tune."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from soryn.desktop import compute_pids
from soryn.formatters import format_bytes, format_gbps, format_pct, format_temp, format_watts
from soryn.models.metrics import GPUState, Insight, Snapshot

# Codes that are status, not a knob. Still logged; omitted from "tune first".
_STATUS_CODES = frozenset({"idle", "no_gpus", "nvml_unavailable"})

# What the diagnosis implies after the run. Honest: tune vs upgrade, never MFU.
TUNE_HINTS: dict[str, str] = {
    "thermal_throttle": (
        "Fix cooling before changing batch or the model. Hardware is leaving performance on the table."
    ),
    "power_throttle": (
        "Raise the power limit or check PSU/headroom before tuning software. The card is capped."
    ),
    "hw_slowdown": "Check power and cooling. Do not chase batch or precision until this clears.",
    "vram_critical": (
        "OOM or forced offload is imminent. Shrink context, batch, or the model — or add VRAM."
    ),
    "offload_tax": (
        "Layers or KV are spilling over PCIe. Reduce context, batch, or offloaded layers, or add VRAM. "
        "More FLOPS will not fix this."
    ),
    "link_downshift": (
        "The slot, riser, or bifurcation is capping the link while the GPU is busy. "
        "Software knobs will not restore the missing generation or width."
    ),
    "mem_bandwidth_bound": (
        "Typical of LLM decode at small batch. Raise batch, use paged or quantized KV, "
        "or a more memory-efficient attention. A faster GPU only helps if it has more memory bandwidth. "
        "This is not MFU."
    ),
    "compute_bound": (
        "Kernel / FLOPS limited. Occupancy, precision, or a bigger/faster GPU can help. "
        "Check the Tensor pipe on the detail view."
    ),
    "transfer_bound": (
        "The GPU is waiting on the host path. Check DataLoader workers, pin_memory, and storage I/O — not FLOPS."
    ),
    "cpu_starved": (
        "A CUDA process is present but the GPU is idle and PCIe is quiet. Tokenization, the batcher, "
        "or Python callbacks are the wait — more GPU will not help."
    ),
    "gpu_imbalance": (
        "Check the data-parallel split, pipeline bubbles, or NVLink/PCIe P2P. "
        "One quiet card with no shared job is not imbalance."
    ),
    "vram_headroom": (
        "Training: you can likely raise batch. Inference: you can likely raise concurrency. "
        "Do not blindly raise context — KV grows linearly."
    ),
    "idle": "No active CUDA workload on these GPUs for this stretch.",
    "nvml_unavailable": "GPU metrics were missing. Check the NVIDIA driver before reading the rest.",
    "no_gpus": "NVML enumerated no NVIDIA GPUs.",
}


@dataclass
class Episode:
    code: str
    severity: str
    gpu_index: int | None
    message: str
    started_at: float
    ended_at: float | None = None
    context_start: dict[str, Any] = field(default_factory=dict)
    context_end: dict[str, Any] | None = None
    tune: str = ""

    @property
    def duration_s(self) -> float:
        end = self.ended_at if self.ended_at is not None else self.started_at
        return max(0.0, end - self.started_at)

    @property
    def key(self) -> tuple[str, int | None]:
        return (self.code, self.gpu_index)


class InsightJournal:
    """Records insight *episodes* (start/end), not every sample."""

    def __init__(self, directory: str | Path, *, stamp: str | None = None) -> None:
        self.root = Path(directory)
        self.stamp = stamp or session_stamp()
        self.directory = self.root / self.stamp
        self.jsonl = self.directory / "journal.jsonl"
        self.text = self.directory / "session.txt"
        self._open: dict[tuple[str, int | None], Episode] = {}
        self._closed: list[Episode] = []
        self._host = ""
        self._driver: str | None = None
        self._cuda: str | None = None
        self._gpu_names: list[str] = []
        self._started: float | None = None
        self._last: float | None = None
        self._closed_session = False
        self.directory.mkdir(parents=True, exist_ok=True)
        self._rewrite_text()

    def observe(self, snapshot: Snapshot) -> None:
        if self._closed_session:
            return
        try:
            self._observe(snapshot)
        except OSError:
            return

    def close(self, snapshot: Snapshot | None = None) -> None:
        if self._closed_session:
            return
        self._closed_session = True
        ts = snapshot.timestamp if snapshot is not None else (self._last or time.time())
        try:
            for key in list(self._open):
                self._end(key, ts, snapshot)
            self._append_jsonl(
                {
                    "event": "session",
                    "ts": ts,
                    "started_at": self._started,
                    "ended_at": ts,
                    "duration_s": None if self._started is None else max(0.0, ts - self._started),
                    "episodes": len(self._closed),
                    "host": self._host,
                }
            )
            self._rewrite_text()
        except OSError:
            return

    @property
    def episodes(self) -> tuple[Episode, ...]:
        open_eps = tuple(self._open.values())
        return tuple(self._closed) + open_eps

    def _observe(self, snapshot: Snapshot) -> None:
        if self._started is None:
            self._started = snapshot.timestamp
            self._host = snapshot.host.hostname
            self._driver = snapshot.host.driver_version
            self._cuda = snapshot.host.cuda_version
            self._gpu_names = [f"GPU {g.index}  {g.name}" for g in snapshot.gpus]
        self._last = snapshot.timestamp
        current = {(item.code, item.gpu_index): item for item in snapshot.insights}
        for key in list(self._open):
            if key not in current:
                self._end(key, snapshot.timestamp, snapshot)
        for key, item in current.items():
            if key not in self._open:
                self._start(item, snapshot)
        self._rewrite_text()

    def _start(self, item: Insight, snapshot: Snapshot) -> None:
        episode = Episode(
            code=item.code,
            severity=item.severity,
            gpu_index=item.gpu_index,
            message=item.message,
            started_at=snapshot.timestamp,
            context_start=_context(snapshot, item.gpu_index),
            tune=TUNE_HINTS.get(item.code, ""),
        )
        self._open[episode.key] = episode
        self._append_jsonl(
            {
                "event": "start",
                "ts": episode.started_at,
                "code": episode.code,
                "severity": episode.severity,
                "gpu_index": episode.gpu_index,
                "message": episode.message,
                "context": episode.context_start,
                "tune": episode.tune,
            }
        )

    def _end(
        self, key: tuple[str, int | None], ts: float, snapshot: Snapshot | None
    ) -> None:
        episode = self._open.pop(key)
        episode.ended_at = ts
        episode.context_end = None if snapshot is None else _context(snapshot, episode.gpu_index)
        self._closed.append(episode)
        self._append_jsonl(
            {
                "event": "end",
                "ts": ts,
                "code": episode.code,
                "severity": episode.severity,
                "gpu_index": episode.gpu_index,
                "duration_s": episode.duration_s,
                "message": episode.message,
                "context": episode.context_end,
            }
        )

    def _append_jsonl(self, payload: dict[str, Any]) -> None:
        with self.jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, default=str) + "\n")

    def _rewrite_text(self) -> None:
        body = render_session(
            host=self._host,
            driver=self._driver,
            cuda=self._cuda,
            gpu_names=self._gpu_names,
            started=self._started,
            ended=self._last,
            closed=self._closed_session,
            episodes=self.episodes,
        )
        tmp = self.text.with_suffix(".txt.tmp")
        tmp.write_text(body, encoding="utf-8")
        tmp.replace(self.text)


def session_stamp(ts: float | None = None) -> str:
    moment = datetime.fromtimestamp(ts or time.time(), tz=timezone.utc)
    return moment.strftime("%Y%m%dT%H%M%SZ")


def latest_session_text(root: str | Path) -> Path | None:
    """Newest ``session.txt`` under an insights directory."""
    base = Path(root)
    if not base.is_dir():
        return None
    direct = base / "session.txt"
    if direct.is_file():
        return direct
    sessions = sorted(
        path for path in base.iterdir() if path.is_dir() and (path / "session.txt").is_file()
    )
    return None if not sessions else sessions[-1] / "session.txt"


def read_report(path: str | Path | None, *, default_root: str | Path | None = None) -> str:
    """Load a session report. ``path`` may be a file, a session dir, or omitted (latest)."""
    if path is None or str(path) == "":
        if default_root is None:
            raise FileNotFoundError("no insight journal directory configured")
        found = latest_session_text(default_root)
        if found is None:
            raise FileNotFoundError(f"no insight journal under {default_root}")
        return found.read_text(encoding="utf-8")
    target = Path(path)
    if target.is_dir():
        candidate = target / "session.txt"
        if not candidate.is_file():
            found = latest_session_text(target)
            if found is None:
                raise FileNotFoundError(f"no session.txt in {target}")
            return found.read_text(encoding="utf-8")
        return candidate.read_text(encoding="utf-8")
    if not target.is_file():
        raise FileNotFoundError(str(target))
    return target.read_text(encoding="utf-8")


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    total = int(round(max(0.0, seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {secs:02d}s" if secs else f"{minutes}m"
    return f"{secs}s"


def render_session(
    *,
    host: str,
    driver: str | None,
    cuda: str | None,
    gpu_names: list[str],
    started: float | None,
    ended: float | None,
    closed: bool,
    episodes: tuple[Episode, ...] | list[Episode],
) -> str:
    lines = [
        "Soryn insight journal",
        "=====================",
        "",
        f"session   {_stamp(started)}  →  {_stamp(ended)}"
        + (
            f"  ({format_duration(None if started is None or ended is None else ended - started)})"
            if started is not None and ended is not None
            else ""
        ),
        f"status    {'closed' if closed else 'recording'}",
        f"host      {host or '—'}",
        f"driver    {driver or '—'}    CUDA {cuda or '—'}",
    ]
    if gpu_names:
        lines.append("gpus      " + " · ".join(gpu_names))
    lines.append("")
    lines.append(
        "Episodes are diagnoses that stayed latched, not every sample. "
        "Use the ranking to decide tune-software vs upgrade-hardware."
    )
    lines.append("")

    session_s = 0.0
    if started is not None and ended is not None:
        session_s = max(0.0, ended - started)

    ranked = _rank(episodes)
    actionable = [item for item in ranked if item[0] not in _STATUS_CODES]
    lines.append("WHAT TO TUNE FIRST")
    if not actionable:
        if any(code == "idle" for code, *_ in ranked) and not any(
            code not in _STATUS_CODES for code, *_ in ranked
        ):
            lines.append("  No workload diagnosis this session — the GPUs were idle or unset.")
        else:
            lines.append("  Nothing latched yet. Leave Soryn running through a real job.")
    else:
        for index, (code, total, count, hint) in enumerate(actionable[:5], start=1):
            share = f"  ({_share(total, session_s)} of session)" if session_s else ""
            noun = "episode" if count == 1 else "episodes"
            lines.append(
                f"  {index}. {code}  —  {format_duration(total)} across {count} {noun}{share}"
            )
            if hint:
                lines.append(f"     {hint}")
    lines.append("")

    lines.append("TIME IN EACH DIAGNOSIS")
    if not ranked:
        lines.append("  (none yet)")
    else:
        width = max(len(code) for code, *_ in ranked)
        for code, total, count, _hint in ranked:
            noun = "×1" if count == 1 else f"×{count}"
            share = f"  {_share(total, session_s)}" if session_s else ""
            lines.append(f"  {code:<{width}}  {format_duration(total):>10}  {noun}{share}")
    lines.append("")

    lines.append("EPISODES")
    if not episodes:
        lines.append("  (none yet)")
    else:
        for episode in episodes:
            gpu = "" if episode.gpu_index is None else f"  GPU {episode.gpu_index}"
            end = _clock(episode.ended_at) if episode.ended_at is not None else "…"
            lines.append(
                f"  {_clock(episode.started_at)} → {end}  "
                f"({format_duration(episode.duration_s)})  "
                f"{episode.severity}  {episode.code}{gpu}"
            )
            lines.append(f"    {episode.message}")
            ctx = _format_context(episode.context_start)
            if ctx:
                lines.append(f"    at start: {ctx[0]}")
                for extra in ctx[1:]:
                    lines.append(f"              {extra}")
            if episode.tune:
                lines.append(f"    tune: {episode.tune}")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _rank(
    episodes: tuple[Episode, ...] | list[Episode],
) -> list[tuple[str, float, int, str]]:
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    for episode in episodes:
        totals[episode.code] = totals.get(episode.code, 0.0) + episode.duration_s
        counts[episode.code] = counts.get(episode.code, 0) + 1
    ranked = sorted(totals, key=lambda code: (-totals[code], code))
    return [(code, totals[code], counts[code], TUNE_HINTS.get(code, "")) for code in ranked]


def _share(part: float, whole: float) -> str:
    if whole <= 0:
        return "—"
    return f"{min(100.0, 100.0 * part / whole):.0f}%"


def _stamp(ts: float | None) -> str:
    if ts is None:
        return "—"
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def _clock(ts: float | None) -> str:
    if ts is None:
        return "—"
    return datetime.fromtimestamp(ts).strftime("%H:%M:%S")


def _context(snapshot: Snapshot, gpu_index: int | None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "cpu_pct": snapshot.system.cpu_percent,
        "ram_pct": snapshot.system.ram_pct,
        "ram_used_bytes": snapshot.system.ram_used,
        "disk_read_bps": snapshot.system.disk_read_bps,
        "disk_write_bps": snapshot.system.disk_write_bps,
    }
    if snapshot.app is not None:
        payload["app"] = {
            "source": snapshot.app.source,
            "tokens_per_s": snapshot.app.tokens_per_s,
            "running": snapshot.app.running,
            "waiting": snapshot.app.waiting,
        }
    if gpu_index is None:
        payload["gpus"] = [_gpu_context(gpu) for gpu in snapshot.gpus]
        return payload
    for gpu in snapshot.gpus:
        if gpu.index == gpu_index:
            payload.update(_gpu_context(gpu))
            return payload
    return payload


def _gpu_context(gpu: GPUState) -> dict[str, Any]:
    pcie = gpu.pcie
    return {
        "gpu_index": gpu.index,
        "name": gpu.name,
        "busy_pct": gpu.utilization_gpu,
        "mem_ctrl_pct": gpu.utilization_memory,
        "vram_pct": gpu.vram_pct,
        "vram_used_bytes": gpu.memory_used,
        "vram_total_bytes": gpu.memory_total,
        "pcie_tx_gbps": None if pcie is None else pcie.tx_gbps,
        "pcie_rx_gbps": None if pcie is None else pcie.rx_gbps,
        "pcie_link": None if pcie is None else pcie.label,
        "power_w": gpu.power_draw_w,
        "power_limit_w": gpu.power_limit_w,
        "temp_c": gpu.temperature_c,
        "throttle": list(gpu.throttle_reasons),
        "compute": [
            {"pid": proc.pid, "name": proc.name, "vram_bytes": proc.vram_used_bytes}
            for proc in compute_pids(gpu)
        ],
    }


def _format_context(ctx: dict[str, Any]) -> list[str]:
    if not ctx:
        return []
    bits: list[str] = []
    if "busy_pct" in ctx:
        bits.append(f"busy {format_pct(ctx.get('busy_pct'))}")
        bits.append(f"mem-ctrl {format_pct(ctx.get('mem_ctrl_pct'))}")
        bits.append(
            "VRAM "
            f"{format_bytes(ctx.get('vram_used_bytes'))}/"
            f"{format_bytes(ctx.get('vram_total_bytes'))} "
            f"({format_pct(ctx.get('vram_pct'))})"
        )
        bits.append(
            f"PCIe TX {format_gbps(ctx.get('pcie_tx_gbps'))} / "
            f"RX {format_gbps(ctx.get('pcie_rx_gbps'))}"
        )
        if ctx.get("pcie_link"):
            bits[-1] += f"  {ctx['pcie_link']}"
        bits.append(
            f"power {format_watts(ctx.get('power_w'))}/{format_watts(ctx.get('power_limit_w'))}  "
            f"temp {format_temp(ctx.get('temp_c'))}"
        )
    bits.append(f"CPU {format_pct(ctx.get('cpu_pct'))}  RAM {format_pct(ctx.get('ram_pct'))}")
    compute = ctx.get("compute") or []
    if compute:
        names = ", ".join(
            f"{item.get('name')} pid {item.get('pid')} ({format_bytes(item.get('vram_bytes'))})"
            for item in compute[:4]
        )
        bits.append(f"compute: {names}")
    gpus = ctx.get("gpus") or []
    if gpus:
        bits.append(
            "gpus: "
            + ", ".join(
                f"GPU {g.get('gpu_index')} busy {format_pct(g.get('busy_pct'))} "
                f"VRAM {format_pct(g.get('vram_pct'))}"
                for g in gpus
            )
        )
    app = ctx.get("app")
    if isinstance(app, dict) and app.get("source"):
        tok = app.get("tokens_per_s")
        tok_s = "—" if tok is None else f"{tok:.1f}"
        bits.append(f"app {app['source']} tokens/s {tok_s}")
    # Two compact lines.
    if len(bits) <= 2:
        return ["  ".join(bits)] if bits else []
    return ["  ".join(bits[:3]), "  ".join(bits[3:])]



