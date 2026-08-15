"""NVIDIA GPU collector via NVML / pynvml.

``nvmlInit`` is called once in ``start`` and paired with ``nvmlShutdown``
in ``stop``. Every per-device query is isolated so one unsupported metric
does not drop the rest of the card.
"""

from __future__ import annotations

import socket
from dataclasses import dataclass, replace
from typing import Any

from soryn.collectors.base import Collector
from soryn.collectors.gpm import GpmSampler
from soryn.models.metrics import CollectionError, GPUProcess, GPUState, HostInfo, P2PEdge, PCIeLink

# NVML reports "not available" as the max unsigned 64-bit value.
_NVML_NOT_AVAILABLE = 0xFFFFFFFFFFFFFFFF

# Fallback throttle bits (NVML spec) used when pynvml constant names differ.
_THROTTLE_BITS: tuple[tuple[int, str], ...] = (
    (0x0000000000000001, "gpu_idle"),
    (0x0000000000000002, "applications_clocks"),
    (0x0000000000000004, "sw_power_cap"),
    (0x0000000000000008, "hw_slowdown"),
    (0x0000000000000010, "sync_boost"),
    (0x0000000000000020, "sw_thermal"),
    (0x0000000000000040, "hw_thermal"),
    (0x0000000000000080, "hw_power_brake"),
    (0x0000000000000100, "display_clocks"),
)

_THROTTLE_ATTRS: tuple[tuple[str, str], ...] = (
    ("nvmlClocksThrottleReasonGpuIdle", "gpu_idle"),
    ("nvmlClocksThrottleReasonApplicationsClocksSetting", "applications_clocks"),
    ("nvmlClocksThrottleReasonSwPowerCap", "sw_power_cap"),
    ("nvmlClocksThrottleReasonHwSlowdown", "hw_slowdown"),
    ("nvmlClocksThrottleReasonSyncBoost", "sync_boost"),
    ("nvmlClocksThrottleReasonSwThermalSlowdown", "sw_thermal"),
    ("nvmlClocksThrottleReasonHwThermalSlowdown", "hw_thermal"),
    ("nvmlClocksThrottleReasonHwPowerBrakeSlowdown", "hw_power_brake"),
    ("nvmlClocksThrottleReasonDisplayClockSetting", "display_clocks"),
)


def _decode(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _is_not_supported(exc: BaseException) -> bool:
    name = type(exc).__name__.lower()
    text = str(exc).lower()
    return any(token in name or token in text for token in ("notsupported", "notfound", "function_not_found"))


def decode_throttle_reasons(mask: int, nvml: Any | None = None) -> tuple[str, ...]:
    """Decode an NVML clocks-throttle bitmask into stable reason codes."""
    if mask == 0:
        return ()
    mapping: list[tuple[int, str]] = []
    if nvml is not None:
        for attr, label in _THROTTLE_ATTRS:
            bit = getattr(nvml, attr, None)
            if isinstance(bit, int):
                mapping.append((bit, label))
    if not mapping:
        mapping = list(_THROTTLE_BITS)
    reasons = [label for bit, label in mapping if mask & bit]
    return tuple(reasons)


def _vram_or_none(raw: object) -> int | None:
    if raw is None:
        return None
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return None
    if value < 0 or value >= _NVML_NOT_AVAILABLE:
        return None
    return value


def format_cuda_version(raw: int | None) -> str | None:
    """``12040`` → ``12.4`` (NVML packed CUDA driver version)."""
    if raw is None:
        return None
    major = raw // 1000
    minor = (raw % 1000) // 10
    return f"{major}.{minor}"


@dataclass
class GpuCollection:
    host: HostInfo
    gpus: tuple[GPUState, ...]
    errors: tuple[CollectionError, ...] = ()


class NvmlGpuCollector(Collector):
    """Enumerate every visible GPU and sample Phase-0 NVML metrics."""

    def __init__(self, nvml: Any | None = None, *, process_namer: Any | None = None) -> None:
        self._injected = nvml
        self._nvml: Any | None = None
        self._started = False
        self._init_error: CollectionError | None = None
        self._process_namer = process_namer or _psutil_process_name
        self._gpm: GpmSampler | None = None

    def start(self) -> None:
        if self._started:
            return
        self._init_error = None
        nvml = self._injected
        if nvml is None:
            try:
                import pynvml  # type: ignore[import-untyped]
            except Exception as exc:  # pragma: no cover - missing optional import path
                self._init_error = CollectionError("nvml", f"pynvml is not available: {exc}")
                self._started = True
                return
            nvml = pynvml
        try:
            nvml.nvmlInit()
        except Exception as exc:
            self._init_error = CollectionError("nvml", f"nvmlInit failed: {exc}")
            self._started = True
            return
        self._nvml = nvml
        self._gpm = GpmSampler(nvml)
        self._started = True

    def stop(self) -> None:
        if not self._started:
            return
        if self._gpm is not None:
            self._gpm.stop()
            self._gpm = None
        nvml, self._nvml = self._nvml, None
        self._started = False
        self._init_error = None
        if nvml is not None:
            try:
                nvml.nvmlShutdown()
            except Exception:
                pass

    def collect(self) -> GpuCollection:
        hostname = socket.gethostname()
        if not self._started:
            self.start()
        if self._nvml is None:
            err = self._init_error or CollectionError("nvml", "NVML is not initialised")
            return GpuCollection(
                host=HostInfo(hostname=hostname, gpu_count=0, nvml_available=False),
                gpus=(),
                errors=(err,),
            )

        nvml = self._nvml
        errors: list[CollectionError] = []
        driver = self._call(nvml.nvmlSystemGetDriverVersion, errors, "nvml.driver")
        cuda_raw = self._cuda_version(nvml, errors)
        try:
            count = int(nvml.nvmlDeviceGetCount())
        except Exception as exc:
            errors.append(CollectionError("nvml.device_count", str(exc)))
            return GpuCollection(
                host=HostInfo(
                    hostname=hostname,
                    driver_version=_decode(driver) if driver is not None else None,
                    cuda_version=format_cuda_version(cuda_raw),
                    gpu_count=0,
                    nvml_available=True,
                ),
                gpus=(),
                errors=tuple(errors),
            )

        raw: list[tuple[Any, GPUState]] = []
        for index in range(count):
            try:
                handle = nvml.nvmlDeviceGetHandleByIndex(index)
            except Exception as exc:
                errors.append(CollectionError(f"gpu:{index}", f"handle: {exc}"))
                raw.append((None, GPUState(index=index, name=f"GPU {index}", errors=(CollectionError(f"gpu:{index}", str(exc)),))))
                continue
            raw.append((handle, self._collect_device(nvml, handle, index, errors)))
        expanded: list[tuple[Any, GPUState]] = []
        for handle, gpu in raw:
            expanded.append((handle, gpu))
            if handle is not None and gpu.mig_enabled:
                for inst in self._mig_instances(nvml, handle, gpu.index, errors):
                    expanded.append((None, inst))
        handles = [item[0] for item in expanded]
        gpus = tuple(
            replace(gpu, p2p=_p2p_edges(nvml, handles, gpu.index))
            if handle is not None and gpu.parent_index is None
            else gpu
            for handle, gpu in expanded
        )
        gpm_available = any(gpu.gpm is not None and gpu.gpm.available for gpu in gpus)
        return GpuCollection(
            host=HostInfo(
                hostname=hostname,
                driver_version=_decode(driver) if driver is not None else None,
                cuda_version=format_cuda_version(cuda_raw),
                gpu_count=count,
                nvml_available=True,
                gpm_available=gpm_available,
            ),
            gpus=gpus,
            errors=tuple(errors),
        )

    def _cuda_version(self, nvml: Any, errors: list[CollectionError]) -> int | None:
        for name in ("nvmlSystemGetCudaDriverVersion_v2", "nvmlSystemGetCudaDriverVersion"):
            fn = getattr(nvml, name, None)
            if fn is None:
                continue
            value = self._call(fn, errors, "nvml.cuda")
            if value is not None:
                try:
                    return int(value)
                except (TypeError, ValueError):
                    return None
        return None

    def _collect_device(
        self, nvml: Any, handle: Any, index: int, errors: list[CollectionError]
    ) -> GPUState:
        src = f"gpu:{index}"
        device_errors: list[CollectionError] = []
        name = self._call(nvml.nvmlDeviceGetName, device_errors, f"{src}.name", handle)
        uuid = self._call(nvml.nvmlDeviceGetUUID, device_errors, f"{src}.uuid", handle)

        util = self._call(nvml.nvmlDeviceGetUtilizationRates, device_errors, f"{src}.util", handle)
        gpu_util = float(util.gpu) if util is not None else None
        mem_util = float(util.memory) if util is not None else None

        used, total, free, reserved = self._memory(nvml, handle, device_errors, src)
        bar1_used, bar1_total = self._bar1(nvml, handle, device_errors, src)

        power_mw = self._call(nvml.nvmlDeviceGetPowerUsage, device_errors, f"{src}.power", handle)
        limit_mw = self._power_limit(nvml, handle, device_errors, src)

        temp = self._temperature(nvml, handle, device_errors, src)
        slowdown = self._temp_threshold(nvml, handle, "SLOWDOWN", device_errors, src)
        shutdown = self._temp_threshold(nvml, handle, "SHUTDOWN", device_errors, src)

        sm = self._clock(nvml, handle, "SM", device_errors, src)
        mem_clk = self._clock(nvml, handle, "MEM", device_errors, src)
        sm_max = self._max_clock(nvml, handle, "SM", device_errors, src)
        mem_max = self._max_clock(nvml, handle, "MEM", device_errors, src)

        throttle_mask = self._call(
            nvml.nvmlDeviceGetCurrentClocksThrottleReasons,
            device_errors,
            f"{src}.throttle",
            handle,
        )
        reasons = decode_throttle_reasons(int(throttle_mask), nvml) if throttle_mask is not None else ()

        pcie = self._pcie(nvml, handle, device_errors, src)
        processes = self._processes(nvml, handle, device_errors, src)
        fan = self._call(nvml.nvmlDeviceGetFanSpeed, device_errors, f"{src}.fan", handle)
        gpm = self._gpm.sample(handle, index) if self._gpm is not None else None
        mig_on = self._mig_enabled(nvml, handle, device_errors, src)
        ecc_on, sbe, dbe, retired = self._ecc(nvml, handle, device_errors, src)

        errors.extend(device_errors)
        return GPUState(
            index=index,
            name=_decode(name) if name is not None else f"GPU {index}",
            uuid=_decode(uuid) if uuid is not None else "",
            utilization_gpu=gpu_util,
            utilization_memory=mem_util,
            memory_used=used,
            memory_total=total,
            memory_free=free,
            memory_reserved=reserved,
            bar1_used=bar1_used,
            bar1_total=bar1_total,
            power_draw_w=None if power_mw is None else float(power_mw) / 1000.0,
            power_limit_w=None if limit_mw is None else float(limit_mw) / 1000.0,
            temperature_c=None if temp is None else int(temp),
            temp_slowdown_c=slowdown,
            temp_shutdown_c=shutdown,
            clock_sm_mhz=sm,
            clock_mem_mhz=mem_clk,
            clock_sm_max_mhz=sm_max,
            clock_mem_max_mhz=mem_max,
            throttle_reasons=reasons,
            pcie=pcie,
            processes=processes,
            fan_speed_pct=None if fan is None else int(fan),
            gpm=gpm,
            mig_enabled=mig_on,
            ecc_enabled=ecc_on,
            ecc_sbe=sbe,
            ecc_dbe=dbe,
            retired_pages=retired,
            errors=tuple(device_errors),
        )

    def _memory(
        self, nvml: Any, handle: Any, errors: list[CollectionError], src: str
    ) -> tuple[int | None, int | None, int | None, int | None]:
        mem = self._memory_info(nvml, handle, errors, src)
        if mem is None:
            return None, None, None, None
        return (
            _vram_or_none(getattr(mem, "used", None)),
            _vram_or_none(getattr(mem, "total", None)),
            _vram_or_none(getattr(mem, "free", None)),
            _vram_or_none(getattr(mem, "reserved", None)),
        )

    def _memory_info(self, nvml: Any, handle: Any, errors: list[CollectionError], src: str) -> Any:
        """Prefer the v2 struct (includes reserved) when the binding supports it."""
        version = getattr(nvml, "nvmlMemory_v2", None)
        if version is not None:
            try:
                return nvml.nvmlDeviceGetMemoryInfo(handle, version)
            except TypeError:
                pass
            except Exception as exc:
                if not _is_not_supported(exc):
                    # Fall through to v1; only record if that fails too.
                    pass
        return self._call(nvml.nvmlDeviceGetMemoryInfo, errors, f"{src}.memory", handle)

    def _bar1(
        self, nvml: Any, handle: Any, errors: list[CollectionError], src: str
    ) -> tuple[int | None, int | None]:
        fn = getattr(nvml, "nvmlDeviceGetBAR1MemoryInfo", None)
        if fn is None:
            return None, None
        info = self._call(fn, errors, f"{src}.bar1", handle)
        if info is None:
            return None, None
        used = _vram_or_none(getattr(info, "bar1Used", None))
        total = _vram_or_none(getattr(info, "bar1Total", None))
        return used, total

    def _power_limit(
        self, nvml: Any, handle: Any, errors: list[CollectionError], src: str
    ) -> int | None:
        for name in ("nvmlDeviceGetEnforcedPowerLimit", "nvmlDeviceGetPowerManagementLimit"):
            fn = getattr(nvml, name, None)
            if fn is None:
                continue
            value = self._call(fn, errors, f"{src}.power_limit", handle)
            if value is not None:
                return int(value)
        return None

    def _temperature(
        self, nvml: Any, handle: Any, errors: list[CollectionError], src: str
    ) -> int | None:
        sensor = getattr(nvml, "NVML_TEMPERATURE_GPU", 0)
        value = self._call(nvml.nvmlDeviceGetTemperature, errors, f"{src}.temp", handle, sensor)
        return None if value is None else int(value)

    def _temp_threshold(
        self, nvml: Any, handle: Any, kind: str, errors: list[CollectionError], src: str
    ) -> int | None:
        const = getattr(nvml, f"NVML_TEMPERATURE_THRESHOLD_{kind}", None)
        fn = getattr(nvml, "nvmlDeviceGetTemperatureThreshold", None)
        if const is None or fn is None:
            return None
        value = self._call(fn, errors, f"{src}.temp_{kind.lower()}", handle, const)
        return None if value is None else int(value)

    def _clock(
        self, nvml: Any, handle: Any, kind: str, errors: list[CollectionError], src: str
    ) -> int | None:
        const = getattr(nvml, f"NVML_CLOCK_{kind}", None)
        if const is None:
            return None
        value = self._call(nvml.nvmlDeviceGetClockInfo, errors, f"{src}.clock_{kind.lower()}", handle, const)
        return None if value is None else int(value)

    def _max_clock(
        self, nvml: Any, handle: Any, kind: str, errors: list[CollectionError], src: str
    ) -> int | None:
        const = getattr(nvml, f"NVML_CLOCK_{kind}", None)
        fn = getattr(nvml, "nvmlDeviceGetMaxClockInfo", None)
        if const is None or fn is None:
            return None
        value = self._call(fn, errors, f"{src}.clock_{kind.lower()}_max", handle, const)
        return None if value is None else int(value)

    def _pcie(self, nvml: Any, handle: Any, errors: list[CollectionError], src: str) -> PCIeLink | None:
        gen = self._call(nvml.nvmlDeviceGetCurrPcieLinkGeneration, errors, f"{src}.pcie.gen", handle)
        gen_max = self._call(nvml.nvmlDeviceGetMaxPcieLinkGeneration, errors, f"{src}.pcie.gen_max", handle)
        width = self._call(nvml.nvmlDeviceGetCurrPcieLinkWidth, errors, f"{src}.pcie.width", handle)
        width_max = self._call(nvml.nvmlDeviceGetMaxPcieLinkWidth, errors, f"{src}.pcie.width_max", handle)

        tx_const = getattr(nvml, "NVML_PCIE_UTIL_TX_BYTES", 0)
        rx_const = getattr(nvml, "NVML_PCIE_UTIL_RX_BYTES", 1)
        tx = self._call(nvml.nvmlDeviceGetPcieThroughput, errors, f"{src}.pcie.tx", handle, tx_const)
        rx = self._call(nvml.nvmlDeviceGetPcieThroughput, errors, f"{src}.pcie.rx", handle, rx_const)

        replay_fn = getattr(nvml, "nvmlDeviceGetPcieReplayCounter", None)
        replay = self._call(replay_fn, errors, f"{src}.pcie.replay", handle) if replay_fn else None

        if all(v is None for v in (gen, gen_max, width, width_max, tx, rx, replay)):
            return None
        return PCIeLink(
            gen_current=None if gen is None else int(gen),
            gen_max=None if gen_max is None else int(gen_max),
            width_current=None if width is None else int(width),
            width_max=None if width_max is None else int(width_max),
            tx_kbps=None if tx is None else int(tx),
            rx_kbps=None if rx is None else int(rx),
            replay_counter=None if replay is None else int(replay),
        )

    def _processes(
        self, nvml: Any, handle: Any, errors: list[CollectionError], src: str
    ) -> tuple[GPUProcess, ...]:
        found: dict[int, GPUProcess] = {}
        queries: tuple[tuple[str, str], ...] = (
            ("nvmlDeviceGetComputeRunningProcesses_v3", "compute"),
            ("nvmlDeviceGetComputeRunningProcesses", "compute"),
            ("nvmlDeviceGetGraphicsRunningProcesses_v3", "graphics"),
            ("nvmlDeviceGetGraphicsRunningProcesses", "graphics"),
            ("nvmlDeviceGetMPSComputeRunningProcesses_v3", "mps"),
            ("nvmlDeviceGetMPSComputeRunningProcesses", "mps"),
        )
        seen_kinds: set[str] = set()
        for attr, kind in queries:
            if kind in seen_kinds:
                continue
            fn = getattr(nvml, attr, None)
            if fn is None:
                continue
            try:
                procs = fn(handle) or []
            except Exception as exc:
                if not _is_not_supported(exc):
                    errors.append(CollectionError(f"{src}.processes.{kind}", str(exc)))
                continue
            seen_kinds.add(kind)
            for proc in procs:
                pid = int(getattr(proc, "pid", 0) or 0)
                if pid <= 0:
                    continue
                vram = _vram_or_none(
                    getattr(proc, "usedGpuMemory", None) or getattr(proc, "usedGpuMemory", None)
                )
                # Prefer compute attribution if the same PID appears twice.
                existing = found.get(pid)
                if existing is None or (existing.kind != "compute" and kind == "compute"):
                    found[pid] = GPUProcess(
                        pid=pid,
                        name=self._process_namer(pid),
                        vram_used_bytes=vram,
                        kind=kind,
                    )
        sm_by_pid = self._process_sm(nvml, handle, errors, src)
        if sm_by_pid:
            found = {
                pid: GPUProcess(
                    pid=proc.pid,
                    name=proc.name,
                    vram_used_bytes=proc.vram_used_bytes,
                    kind=proc.kind,
                    sm_util=sm_by_pid.get(pid),
                )
                for pid, proc in found.items()
            }
        return tuple(sorted(found.values(), key=lambda p: (-(p.vram_used_bytes or 0), p.pid)))

    def _mig_enabled(self, nvml: Any, handle: Any, errors: list[CollectionError], src: str) -> bool:
        fn = getattr(nvml, "nvmlDeviceGetMigMode", None)
        if fn is None:
            return False
        mode = self._call(fn, errors, f"{src}.mig", handle)
        if mode is None:
            return False
        try:
            current = mode[0] if not isinstance(mode, (int, float)) else mode
            return int(current) != 0
        except (TypeError, ValueError, IndexError):
            return False

    def _mig_instances(
        self, nvml: Any, parent: Any, parent_index: int, errors: list[CollectionError]
    ) -> tuple[GPUState, ...]:
        count_fn = getattr(nvml, "nvmlDeviceGetMaxMigDeviceCount", None)
        handle_fn = getattr(nvml, "nvmlDeviceGetMigDeviceHandleByIndex", None)
        if count_fn is None or handle_fn is None:
            return ()
        try:
            count = int(count_fn(parent))
        except Exception as exc:
            if not _is_not_supported(exc):
                errors.append(CollectionError(f"gpu:{parent_index}.mig", str(exc)))
            return ()
        instances: list[GPUState] = []
        for i in range(count):
            try:
                mig_handle = handle_fn(parent, i)
            except Exception:
                continue
            child = self._collect_device(nvml, mig_handle, parent_index * 100 + i, errors)
            instances.append(
                replace(
                    child,
                    name=f"{child.name} MIG {i}",
                    parent_index=parent_index,
                    mig_id=i,
                    mig_enabled=False,
                )
            )
        return tuple(instances)

    def _ecc(
        self, nvml: Any, handle: Any, errors: list[CollectionError], src: str
    ) -> tuple[bool | None, int | None, int | None, int | None]:
        mode_fn = getattr(nvml, "nvmlDeviceGetCurrentEccMode", None)
        mode = self._call(mode_fn, errors, f"{src}.ecc", handle) if mode_fn else None
        enabled: bool | None
        if mode is None:
            enabled = None
        else:
            try:
                enabled = int(mode) != 0
            except (TypeError, ValueError):
                enabled = None
        sbe = self._ecc_count(nvml, handle, errors, src, 0)
        dbe = self._ecc_count(nvml, handle, errors, src, 1)
        retired_fn = getattr(nvml, "nvmlDeviceGetRetiredPages", None)
        retired_raw = self._call(retired_fn, errors, f"{src}.retired", handle, 0) if retired_fn else None
        retired: int | None
        if retired_raw is None:
            retired = None
        elif isinstance(retired_raw, (list, tuple)):
            retired = len(retired_raw)
        else:
            try:
                retired = int(retired_raw)
            except (TypeError, ValueError):
                retired = None
        return enabled, sbe, dbe, retired

    def _ecc_count(
        self, nvml: Any, handle: Any, errors: list[CollectionError], src: str, kind: int
    ) -> int | None:
        fn = getattr(nvml, "nvmlDeviceGetTotalEccErrors", None)
        if fn is None:
            return None
        value = self._call(fn, errors, f"{src}.ecc_{kind}", handle, kind, 0)
        if value is None:
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    def _process_sm(
        self, nvml: Any, handle: Any, errors: list[CollectionError], src: str
    ) -> dict[int, float]:
        fn = getattr(nvml, "nvmlDeviceGetProcessUtilization", None)
        if fn is None:
            return {}
        try:
            samples = fn(handle, 0) or []
        except Exception as exc:
            if not _is_not_supported(exc):
                errors.append(CollectionError(f"{src}.process_sm", str(exc)))
            return {}
        out: dict[int, float] = {}
        for sample in samples:
            pid = int(getattr(sample, "pid", 0) or 0)
            sm = getattr(sample, "smUtil", None)
            if pid > 0 and sm is not None:
                try:
                    out[pid] = float(sm)
                except (TypeError, ValueError):
                    continue
        return out

    def _call(self, fn: Any, errors: list[CollectionError], source: str, *args: Any) -> Any:
        if fn is None:
            return None
        try:
            return fn(*args)
        except Exception as exc:
            if not _is_not_supported(exc):
                errors.append(CollectionError(source, str(exc)))
            return None


def _p2p_edges(nvml: Any, handles: list[Any], index: int) -> tuple[P2PEdge, ...]:
    if len(handles) < 2 or handles[index] is None:
        return ()
    fn = getattr(nvml, "nvmlDeviceGetP2PStatus", None)
    if fn is None:
        return tuple(
            P2PEdge(peer_index=j, kind="unknown")
            for j, other in enumerate(handles)
            if j != index and other is not None
        )
    ok = getattr(nvml, "NVML_P2P_STATUS_OK", 0)
    nvlink_cap = 2  # NVML_P2P_CAPS_INDEX_NVLINK (pynvml's READ constant is a tuple)
    read_cap = 0
    edges: list[P2PEdge] = []
    src = handles[index]
    for j, dst in enumerate(handles):
        if j == index or dst is None:
            continue
        kind: str = "unknown"
        try:
            if fn(src, dst, nvlink_cap) == ok:
                kind = "nvlink"
            elif fn(src, dst, read_cap) == ok:
                kind = "pcie_p2p"
            else:
                kind = "host"
        except Exception:
            kind = "unknown"
        edges.append(P2PEdge(peer_index=j, kind=kind))  # type: ignore[arg-type]
    return tuple(edges)


def _psutil_process_name(pid: int) -> str:
    try:
        import psutil
    except Exception:
        return f"pid:{pid}"
    try:
        return psutil.Process(pid).name()
    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
        return f"pid:{pid}"
    except Exception:
        return f"pid:{pid}"
