"""NVML collector tests against an in-process fake."""

from __future__ import annotations

from types import SimpleNamespace

from soryn.collectors.nvml_gpu import NvmlGpuCollector, decode_throttle_reasons, format_cuda_version


class FakeNvmlError(Exception):
    pass


class NotSupported(FakeNvmlError):
    """Name contains NotSupported so the collector treats it as optional."""


class FakeNvml:
    NVML_TEMPERATURE_GPU = 0
    NVML_TEMPERATURE_THRESHOLD_SLOWDOWN = 1
    NVML_TEMPERATURE_THRESHOLD_SHUTDOWN = 2
    NVML_CLOCK_SM = 0
    NVML_CLOCK_MEM = 1
    NVML_PCIE_UTIL_TX_BYTES = 0
    NVML_PCIE_UTIL_RX_BYTES = 1
    nvmlClocksThrottleReasonSwPowerCap = 0x4
    nvmlClocksThrottleReasonHwThermalSlowdown = 0x40

    def __init__(self) -> None:
        self.inited = False
        self.fail_pcie_tx = False
        self.skip_fan = False

    def nvmlInit(self) -> None:
        self.inited = True

    def nvmlShutdown(self) -> None:
        self.inited = False

    def nvmlSystemGetDriverVersion(self) -> str:
        return "560.35.03"

    def nvmlSystemGetCudaDriverVersion_v2(self) -> int:
        return 12060

    def nvmlDeviceGetCount(self) -> int:
        return 2

    def nvmlDeviceGetHandleByIndex(self, index: int) -> int:
        return index

    def nvmlDeviceGetName(self, handle: int) -> bytes:
        return b"NVIDIA RTX 4090" if handle == 0 else "NVIDIA RTX 4090"

    def nvmlDeviceGetUUID(self, handle: int) -> str:
        return f"GPU-{handle}"

    def nvmlDeviceGetUtilizationRates(self, handle: int) -> SimpleNamespace:
        return SimpleNamespace(gpu=70 + handle, memory=40 + handle)

    nvmlMemory_v2 = 0x02000028

    def nvmlDeviceGetMemoryInfo(self, handle: int, version: int | None = None) -> SimpleNamespace:
        reserved = 128 * 1024**2 if version else 0
        return SimpleNamespace(
            used=(20 + handle) * 1024**3,
            total=24 * 1024**3,
            free=(4 - handle) * 1024**3,
            reserved=reserved,
        )

    def nvmlDeviceGetBAR1MemoryInfo(self, handle: int) -> SimpleNamespace:
        return SimpleNamespace(bar1Used=256 * 1024**2, bar1Total=256 * 1024**2)

    def nvmlDeviceGetPowerUsage(self, handle: int) -> int:
        return 300_000

    def nvmlDeviceGetEnforcedPowerLimit(self, handle: int) -> int:
        return 450_000

    def nvmlDeviceGetTemperature(self, handle: int, sensor: int) -> int:
        return 62

    def nvmlDeviceGetTemperatureThreshold(self, handle: int, kind: int) -> int:
        return 83 if kind == 1 else 90

    def nvmlDeviceGetClockInfo(self, handle: int, kind: int) -> int:
        return 2520 if kind == 0 else 10501

    def nvmlDeviceGetMaxClockInfo(self, handle: int, kind: int) -> int:
        return 2520 if kind == 0 else 10501

    def nvmlDeviceGetCurrentClocksThrottleReasons(self, handle: int) -> int:
        return 0x4 if handle == 1 else 0

    def nvmlDeviceGetCurrPcieLinkGeneration(self, handle: int) -> int:
        return 4

    def nvmlDeviceGetMaxPcieLinkGeneration(self, handle: int) -> int:
        return 4

    def nvmlDeviceGetCurrPcieLinkWidth(self, handle: int) -> int:
        return 16

    def nvmlDeviceGetMaxPcieLinkWidth(self, handle: int) -> int:
        return 16

    def nvmlDeviceGetPcieThroughput(self, handle: int, direction: int) -> int:
        if self.fail_pcie_tx and direction == 0:
            raise NotSupported("pcie tx not supported")
        return 2_000_000 if direction == 0 else 250_000

    def nvmlDeviceGetPcieReplayCounter(self, handle: int) -> int:
        return 0

    def nvmlDeviceGetComputeRunningProcesses_v3(self, handle: int) -> list[SimpleNamespace]:
        if handle != 0:
            return []
        return [SimpleNamespace(pid=4242, usedGpuMemory=8 * 1024**3)]

    def nvmlDeviceGetProcessUtilization(self, handle: int, timestamp: int) -> list[SimpleNamespace]:
        if handle != 0:
            return []
        return [SimpleNamespace(pid=4242, smUtil=55)]

    def nvmlDeviceGetGraphicsRunningProcesses(self, handle: int) -> list[SimpleNamespace]:
        raise NotSupported("no graphics")

    def nvmlDeviceGetFanSpeed(self, handle: int) -> int:
        if self.skip_fan:
            raise NotSupported("no fan")
        return 40


def test_collects_two_gpus_and_pcie() -> None:
    fake = FakeNvml()
    collector = NvmlGpuCollector(fake, process_namer=lambda pid: "python")
    sample = collector.collect()
    assert sample.host.nvml_available is True
    assert sample.host.gpu_count == 2
    assert sample.host.driver_version == "560.35.03"
    assert sample.host.cuda_version == "12.6"
    assert len(sample.gpus) == 2
    gpu0 = sample.gpus[0]
    assert gpu0.name == "NVIDIA RTX 4090"
    assert gpu0.utilization_gpu == 70
    assert gpu0.memory_reserved == 128 * 1024**2
    assert gpu0.bar1_used == 256 * 1024**2
    assert gpu0.power_draw_w == 300.0
    assert gpu0.pcie is not None
    assert gpu0.pcie.gen_current == 4
    assert gpu0.pcie.tx_kbps == 2_000_000
    assert gpu0.processes[0].pid == 4242
    assert gpu0.processes[0].name == "python"
    assert gpu0.processes[0].sm_util == 55.0
    assert sample.gpus[1].throttle_reasons == ("sw_power_cap",)
    collector.stop()
    assert fake.inited is False


def test_missing_optional_metric_does_not_drop_card() -> None:
    fake = FakeNvml()
    fake.fail_pcie_tx = True
    fake.skip_fan = True
    sample = NvmlGpuCollector(fake, process_namer=str).collect()
    gpu = sample.gpus[0]
    assert gpu.pcie is not None
    assert gpu.pcie.tx_kbps is None
    assert gpu.pcie.rx_kbps == 250_000
    assert gpu.fan_speed_pct is None
    assert gpu.utilization_gpu == 70


def test_init_failure_is_soft() -> None:
    class Dead:
        def nvmlInit(self) -> None:
            raise RuntimeError("no driver")

    sample = NvmlGpuCollector(Dead()).collect()
    assert sample.host.nvml_available is False
    assert sample.gpus == ()
    assert sample.errors
    assert "nvmlInit" in sample.errors[0].message


def test_decode_throttle_and_cuda() -> None:
    assert decode_throttle_reasons(0) == ()
    assert "sw_power_cap" in decode_throttle_reasons(0x4)
    assert format_cuda_version(12040) == "12.4"
    assert format_cuda_version(None) is None
