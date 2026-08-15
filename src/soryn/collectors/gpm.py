"""NVML GPM rolling sampler.

Two samples per GPU, one new ``SampleGet`` per tick. Never sleeps.
Probe once; NOT_SUPPORTED disables the sampler for the process.
"""

from __future__ import annotations

from typing import Any

from soryn.models.metrics import GPMState

# dmon / nvmlGpmMetricId_t ids we actually use.
GPM_IDS: dict[str, int] = {
    "sm_activity": 2,
    "occupancy": 3,
    "tensor": 5,
    "dram": 10,
    "fp64": 11,
    "fp32": 12,
    "fp16": 13,
    "pcie_tx_mibps": 20,
    "pcie_rx_mibps": 21,
    "nvlink_rx_mibps": 60,
    "nvlink_tx_mibps": 61,
}


class GpmSampler:
    def __init__(self, nvml: Any) -> None:
        self._nvml = nvml
        self._supported: bool | None = None
        self._slots: dict[int, tuple[Any, Any, int]] = {}
        self._fills: dict[int, int] = {}

    def stop(self) -> None:
        free = getattr(self._nvml, "nvmlGpmSampleFree", None)
        for a, b, _ in self._slots.values():
            if free is None:
                break
            for sample in (a, b):
                try:
                    free(sample)
                except Exception:
                    pass
        self._slots.clear()
        self._fills.clear()
        self._supported = None

    def sample(self, handle: Any, index: int) -> GPMState | None:
        if self._supported is False:
            return None
        nvml = self._nvml
        if not hasattr(nvml, "nvmlGpmSampleAlloc") or not hasattr(nvml, "nvmlGpmSampleGet"):
            self._supported = False
            return None
        if self._supported is None:
            self._supported = _probe(nvml, handle)
            if not self._supported:
                return None

        slot = self._slots.get(index)
        if slot is None:
            try:
                a = nvml.nvmlGpmSampleAlloc()
                b = nvml.nvmlGpmSampleAlloc()
            except Exception:
                self._supported = False
                return None
            slot = (a, b, 0)
            self._slots[index] = slot

        a, b, nxt = slot
        current = a if nxt == 0 else b
        try:
            nvml.nvmlGpmSampleGet(handle, current)
        except Exception:
            self._supported = False
            self._slots.pop(index, None)
            return None

        prev = b if nxt == 0 else a
        fills = self._fills.get(index, 0) + 1
        self._fills[index] = fills
        self._slots[index] = (a, b, 1 - nxt)
        if fills < 2:
            return GPMState(available=True)

        values = _metrics_get(nvml, prev, current)
        if values is None:
            return GPMState(available=True)
        return GPMState(
            available=True,
            sm_activity=values.get(2),
            occupancy=values.get(3),
            tensor=values.get(5),
            dram=values.get(10),
            fp64=values.get(11),
            fp32=values.get(12),
            fp16=values.get(13),
            pcie_tx_mibps=values.get(20),
            pcie_rx_mibps=values.get(21),
            nvlink_rx_mibps=values.get(60),
            nvlink_tx_mibps=values.get(61),
        )


def _probe(nvml: Any, handle: Any) -> bool:
    query = getattr(nvml, "nvmlGpmQueryDeviceSupport", None)
    if query is None:
        return True  # try SampleGet; first failure disables
    try:
        info = query(handle)
    except Exception:
        return False
    flag = getattr(info, "isSupportedDevice", 1)
    try:
        return int(flag) != 0
    except (TypeError, ValueError):
        return bool(flag)


def _metrics_get(nvml: Any, sample1: Any, sample2: Any) -> dict[int, float | None] | None:
    hook = getattr(nvml, "soryn_gpm_metrics", None)
    if callable(hook):
        raw = hook()
        return {int(k): (None if v is None else float(v)) for k, v in raw.items()}

    struct_cls = getattr(nvml, "c_nvmlGpmMetricsGet_t", None)
    if struct_cls is None:
        return None
    ids = list(GPM_IDS.values())
    getter = struct_cls()
    getter.version = getattr(nvml, "NVML_GPM_METRICS_GET_VERSION", 1)
    getter.numMetrics = len(ids)
    getter.sample1 = sample1
    getter.sample2 = sample2
    for i, mid in enumerate(ids):
        getter.metrics[i].metricId = mid
    try:
        nvml.nvmlGpmMetricsGet(getter)
    except Exception:
        return None
    out: dict[int, float | None] = {}
    for i, mid in enumerate(ids):
        metric = getter.metrics[i]
        status = getattr(metric, "nvmlReturn", 0)
        if status not in (0, None):
            out[mid] = None
            continue
        try:
            out[mid] = float(metric.value)
        except (TypeError, ValueError):
            out[mid] = None
    return out
