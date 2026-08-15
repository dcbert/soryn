"""Merge optional DCGM PROF into GPM holes. Never invent values."""

from __future__ import annotations

from dataclasses import replace

from soryn.collectors.dcgm import DcgmSample
from soryn.models.metrics import GPMState, GPUState


def merge_dcgm(gpu: GPUState, sample: DcgmSample | None, *, prefer: bool) -> GPUState:
    if sample is None:
        return gpu
    if prefer:
        return replace(
            gpu,
            gpm=_overlay(gpu.gpm, sample, prefer=True),
        )
    if gpu.gpm is None or not gpu.gpm.available:
        gpm = _overlay(None, sample, prefer=True)
        return replace(gpu, gpm=gpm)
    return replace(gpu, gpm=_overlay(gpu.gpm, sample, prefer=False))


def _overlay(existing: GPMState | None, sample: DcgmSample, *, prefer: bool) -> GPMState:
    base = existing or GPMState(available=True)

    def pick(current: float | None, incoming: float | None) -> float | None:
        if prefer:
            return incoming if incoming is not None else current
        return current if current is not None else incoming

    nvlink_tx = None if sample.nvlink_tx_bps is None else sample.nvlink_tx_bps / (1024 * 1024)
    nvlink_rx = None if sample.nvlink_rx_bps is None else sample.nvlink_rx_bps / (1024 * 1024)
    return GPMState(
        available=True,
        sm_activity=pick(base.sm_activity, sample.sm_active),
        occupancy=pick(base.occupancy, sample.occupancy),
        tensor=pick(base.tensor, sample.tensor),
        dram=pick(base.dram, sample.dram),
        fp16=base.fp16,
        fp32=base.fp32,
        fp64=base.fp64,
        pcie_tx_mibps=base.pcie_tx_mibps,
        pcie_rx_mibps=base.pcie_rx_mibps,
        nvlink_tx_mibps=pick(base.nvlink_tx_mibps, nvlink_tx),
        nvlink_rx_mibps=pick(base.nvlink_rx_mibps, nvlink_rx),
    )
