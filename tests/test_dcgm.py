from soryn.collectors.dcgm import DcgmCollector, DcgmSample
from soryn.merge import merge_dcgm
from soryn.models.metrics import GPMState
from tests.conftest import make_gpu


def test_dcgm_missing_bindings_is_soft() -> None:
    sample = DcgmCollector().collect()
    assert sample.samples == ()
    assert sample.errors
    assert sample.errors[0].source == "dcgm"
    msg = sample.errors[0].message.lower()
    assert "adapter" in msg or "not wired" in msg or "not reachable" in msg


class _FakeImpl:
    def __init__(self) -> None:
        self.connected = False

    def connect(self) -> None:
        self.connected = True

    def disconnect(self) -> None:
        self.connected = False

    def fetch(self, *, prof: bool = False) -> list[DcgmSample]:
        return [DcgmSample(index=0, sm_active=55.0, dram=80.0)]


def test_dcgm_fake_impl() -> None:
    impl = _FakeImpl()
    col = DcgmCollector(impl=impl)
    out = col.collect()
    assert out.samples[0].sm_active == 55.0
    col.stop()
    assert impl.connected is False


def test_merge_does_not_overwrite_gpm_unless_preferred() -> None:
    gpu = make_gpu(gpm=GPMState(available=True, sm_activity=10.0, dram=20.0))
    dcgm = DcgmSample(index=0, sm_active=99.0, dram=88.0)
    kept = merge_dcgm(gpu, dcgm, prefer=False)
    assert kept.gpm is not None
    assert kept.gpm.sm_activity == 10.0
    preferred = merge_dcgm(gpu, dcgm, prefer=True)
    assert preferred.gpm is not None
    assert preferred.gpm.sm_activity == 99.0


def test_merge_fills_gpm_holes() -> None:
    gpu = make_gpu(gpm=GPMState(available=True, sm_activity=10.0, dram=None))
    filled = merge_dcgm(gpu, DcgmSample(index=0, dram=70.0), prefer=False)
    assert filled.gpm is not None
    assert filled.gpm.sm_activity == 10.0
    assert filled.gpm.dram == 70.0
