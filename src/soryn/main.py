"""CLI entry: live TUI or a single collector snapshot."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from soryn import __version__
from soryn.config import default_insight_dir, load_config, merge_config
from soryn.formatters import (
    format_bytes,
    format_gbps,
    format_mhz,
    format_pct,
    format_temp,
    format_watts,
)
from soryn.journal import read_report
from soryn.models.metrics import Snapshot
from soryn.monitor import Monitor


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="soryn",
        description="Soryn — AI workload monitor TUI (GPU, VRAM, PCIe, offload).",
    )
    parser.add_argument("--version", action="version", version=f"soryn {__version__}")
    parser.add_argument(
        "--interval",
        type=float,
        default=None,
        help="Refresh interval in seconds (default: 1.0, minimum 0.1 for GPM).",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Collect one snapshot and print it, then exit (no TUI).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="With --once, emit the snapshot as JSON.",
    )
    parser.add_argument(
        "--dcgm",
        action="store_true",
        help="Attach to an already-running DCGM daemon (never started by Soryn).",
    )
    parser.add_argument(
        "--dcgm-prof",
        action="store_true",
        dest="dcgm_prof",
        help="Enable DCGM PROF fields (overhead; off by default). Implies --dcgm.",
    )
    parser.add_argument(
        "--prefer-dcgm",
        action="store_true",
        dest="prefer_dcgm",
        help="When both GPM and DCGM PROF exist, keep DCGM values.",
    )
    parser.add_argument(
        "--log",
        dest="log_path",
        metavar="FILE",
        help="Append each snapshot as JSONL.",
    )
    parser.add_argument(
        "--insight-log",
        dest="insight_log_dir",
        metavar="DIR",
        help="Directory for the insight journal (default: ~/.local/share/soryn/insights).",
    )
    parser.add_argument(
        "--no-insight-log",
        action="store_true",
        dest="no_insight_log",
        help="Do not write the insight journal.",
    )
    parser.add_argument(
        "--report",
        nargs="?",
        const="",
        metavar="FILE",
        help="Print an insight journal (latest session if FILE is omitted) and exit.",
    )
    parser.add_argument(
        "--prom-file",
        dest="prom_file",
        metavar="FILE",
        help="Overwrite a Prometheus textfile each sample.",
    )
    parser.add_argument(
        "--vllm-url",
        dest="vllm_url",
        metavar="URL",
        help="Scrape vLLM /metrics (e.g. http://127.0.0.1:8000). Never inferred from GPU busy.",
    )
    parser.add_argument(
        "--config",
        dest="config_path",
        metavar="FILE",
        help="TOML config path (default: $SORYN_CONFIG or ~/.config/soryn/config.toml).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.json and not args.once:
        print("soryn: --json needs --once", file=sys.stderr)
        return 2
    base, warnings = load_config(Path(args.config_path) if args.config_path else None)
    for warning in warnings:
        print(f"soryn: {warning}", file=sys.stderr)
    if args.report is not None:
        root = args.insight_log_dir or base.insight_log_dir or default_insight_dir()
        try:
            print(read_report(args.report or None, default_root=root), end="")
        except FileNotFoundError as exc:
            print(f"soryn: {exc}", file=sys.stderr)
            return 1
        return 0

    try:
        config = merge_config(
            base,
            interval=args.interval,
            dcgm=True if (args.dcgm or args.dcgm_prof) else None,
            dcgm_prof=True if args.dcgm_prof else None,
            prefer_dcgm=True if args.prefer_dcgm else None,
            log_path=args.log_path,
            prom_file=args.prom_file,
            vllm_url=args.vllm_url,
            insight_log=False if args.no_insight_log else (True if args.insight_log_dir else None),
            insight_log_dir=args.insight_log_dir,
        )
    except ValueError as exc:
        print(f"soryn: {exc}", file=sys.stderr)
        return 2

    # TUI: resolve the XDG default so a session is recorded without extra flags.
    # --once stays silent unless the user passed --insight-log (script-friendly).
    if config.insight_log and not config.insight_log_dir:
        if args.once:
            config = merge_config(config, insight_log=False)
        else:
            config = merge_config(config, insight_log_dir=str(default_insight_dir()))

    try:
        monitor = Monitor(config)
    except ValueError as exc:
        print(f"soryn: {exc}", file=sys.stderr)
        return 2

    if monitor.journal is not None:
        print(f"soryn: insight journal → {monitor.journal.text}", file=sys.stderr)

    if args.once:
        with monitor:
            # Two ticks so GPM has a delta and N=2 insights can fire.
            # Sleep lives here, never inside collect().
            monitor.collect()
            time.sleep(0.1)
            snapshot = monitor.collect()
        if args.json:
            print(json.dumps(snapshot.to_dict(), indent=2, default=str))
        else:
            print(render_snapshot(snapshot))
        return 0

    from soryn.app import SorynApp

    SorynApp(config, monitor=monitor).run()
    if monitor.journal is not None:
        print(f"soryn: insight journal → {monitor.journal.text}", file=sys.stderr)
        print("       review with:  soryn --report", file=sys.stderr)
    return 0



def render_snapshot(snapshot: Snapshot) -> str:
    ts = datetime.fromtimestamp(snapshot.timestamp, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    host = snapshot.host
    lines = [
        (
            f"Soryn snapshot  {ts}  host={host.hostname}  "
            f"driver={host.driver_version or '—'}  CUDA={host.cuda_version or '—'}  "
            f"GPUs={host.gpu_count}  gpm={'yes' if host.gpm_available else 'no'}"
        ),
        "",
    ]
    sys_ = snapshot.system
    load = ""
    if sys_.load_avg:
        load = f"  load {sys_.load_avg[0]:.2f} {sys_.load_avg[1]:.2f} {sys_.load_avg[2]:.2f}"
    lines.append(
        "SYSTEM  "
        f"CPU {format_pct(sys_.cpu_percent)}  "
        f"RAM {format_bytes(sys_.ram_used)}/{format_bytes(sys_.ram_total)} "
        f"({format_pct(sys_.ram_pct)})  "
        f"swap {format_bytes(sys_.swap_used)}  "
        f"disk R {format_bytes(sys_.disk_read_bps)}/s  W {format_bytes(sys_.disk_write_bps)}/s"
        f"{load}"
    )
    if snapshot.app is not None:
        app = snapshot.app
        lines.append(
            f"APP[{app.source}]  tokens/s {app.tokens_per_s if app.tokens_per_s is not None else '—'}  "
            f"running {app.running if app.running is not None else '—'}  "
            f"waiting {app.waiting if app.waiting is not None else '—'}"
        )
    lines.append("")

    if not snapshot.gpus:
        if snapshot.errors:
            lines.append("No GPU data:")
            for err in snapshot.errors:
                lines.append(f"  - {err.source}: {err.message}")
        else:
            lines.append("No GPUs enumerated.")
    for gpu in snapshot.gpus:
        title = f"GPU {gpu.index}  {gpu.name}"
        if gpu.mig_enabled:
            title += "  (MIG on)"
        if gpu.parent_index is not None:
            title = f"GPU {gpu.parent_index}.{gpu.mig_id}  {gpu.name}"
        lines.append(title)
        lines.append(
            f"  GPU busy  {format_pct(gpu.utilization_gpu)}  "
            f"Mem-ctrl  {format_pct(gpu.utilization_memory)}  "
            f"VRAM  {format_bytes(gpu.memory_used)}/{format_bytes(gpu.memory_total)} "
            f"({format_pct(gpu.vram_pct)})"
            + (
                f"  reserved {format_bytes(gpu.memory_reserved)}"
                if gpu.memory_reserved
                else ""
            )
        )
        lines.append(
            f"  power {format_watts(gpu.power_draw_w)} / {format_watts(gpu.power_limit_w)}  "
            f"temp {format_temp(gpu.temperature_c)}  "
            f"SM {format_mhz(gpu.clock_sm_mhz)}/{format_mhz(gpu.clock_sm_max_mhz)}  "
            f"MEM {format_mhz(gpu.clock_mem_mhz)}"
        )
        if gpu.pcie:
            pcie = gpu.pcie
            max_bit = f"  (max {pcie.max_label})" if pcie.label != pcie.max_label else ""
            theo = f"{pcie.theoretical_gbps:.2f} GB/s" if pcie.theoretical_gbps else "—"
            lines.append(
                f"  PCIe  {pcie.label}{max_bit}  pipe {theo}  "
                f"TX {format_gbps(pcie.tx_gbps)} ({format_pct(pcie.tx_util_pct, 1)})  "
                f"RX {format_gbps(pcie.rx_gbps)} ({format_pct(pcie.rx_util_pct, 1)})"
            )
        if gpu.gpm is not None and gpu.gpm.available and gpu.gpm.sm_activity is not None:
            gpm = gpu.gpm
            nvl = ""
            if (gpm.nvlink_tx_mibps or 0) > 0 or (gpm.nvlink_rx_mibps or 0) > 0:
                nvl = f"  NVLink TX {gpm.nvlink_tx_mibps or 0:.0f} / RX {gpm.nvlink_rx_mibps or 0:.0f} MiB/s"
            lines.append(
                f"  GPM  SM act {format_pct(gpm.sm_activity)}  DRAM {format_pct(gpm.dram)}  "
                f"Tensor {format_pct(gpm.tensor)}  "
                f"PCIe {gpm.pcie_tx_mibps or 0:.0f}/{gpm.pcie_rx_mibps or 0:.0f} MiB/s"
                f"{nvl}"
            )
        if gpu.p2p:
            peers = "  ".join(f"GPU{e.peer_index} {e.kind}" for e in gpu.p2p)
            lines.append(f"  peers  {peers}")
        if gpu.ecc_enabled is not None or gpu.ecc_sbe is not None or gpu.ecc_dbe is not None:
            lines.append(
                f"  ECC  enabled={gpu.ecc_enabled}  SBE={gpu.ecc_sbe}  DBE={gpu.ecc_dbe}  "
                f"retired={gpu.retired_pages}"
            )
        throttle = ", ".join(gpu.throttle_reasons) if gpu.throttle_reasons else "none"
        lines.append(f"  throttle: {throttle}")
        if gpu.processes:
            for proc in gpu.processes:
                sm = f"  SM {format_pct(proc.sm_util)}" if proc.sm_util is not None else ""
                lines.append(
                    f"  proc  {proc.pid:>7}  {proc.name:<20}  "
                    f"{format_bytes(proc.vram_used_bytes)}  ({proc.kind}){sm}"
                )
        else:
            lines.append("  processes: none")
        lines.append("")

    if snapshot.errors:
        lines.append("ERRORS")
        for err in snapshot.errors:
            lines.append(f"  - {err.source}: {err.message}")
        lines.append("")

    lines.append("INSIGHTS")
    if snapshot.insights:
        marks = {"critical": "!", "warning": "*", "info": "-"}
        for insight in snapshot.insights:
            lines.append(f"  {marks.get(insight.severity, '-')} {insight.message}")
    else:
        lines.append("  (none)")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
