from soryn.pcie import kbps_to_gbps, link_label, pcie_theoretical_gbps, pcie_util_pct


def test_gen4_x16_is_about_31_5_gbps() -> None:
    bw = pcie_theoretical_gbps(4, 16)
    assert 31.4 < bw < 31.6


def test_gen3_x16_is_about_15_75_gbps() -> None:
    bw = pcie_theoretical_gbps(3, 16)
    assert 15.7 < bw < 15.8


def test_gen5_x8_matches_half_of_x16() -> None:
    assert pcie_theoretical_gbps(5, 8) == pcie_theoretical_gbps(5, 16) / 2


def test_invalid_inputs_are_zero() -> None:
    assert pcie_theoretical_gbps(0, 16) == 0.0
    assert pcie_theoretical_gbps(4, 0) == 0.0
    assert pcie_theoretical_gbps(-1, 16) == 0.0


def test_unknown_future_gen_scales_from_gen6() -> None:
    assert pcie_theoretical_gbps(7, 1) == pcie_theoretical_gbps(6, 1) * 2


def test_kbps_conversion_and_util() -> None:
    # 1_000_000 KB/s * 1024 / 1e9 ≈ 1.024 GB/s
    gbps = kbps_to_gbps(1_000_000)
    assert abs(gbps - 1.024) < 1e-9
    assert pcie_util_pct(15.75, 31.5) == 50.0
    assert pcie_util_pct(1.0, 0.0) is None
    assert pcie_util_pct(None, 31.5) is None


def test_link_label() -> None:
    assert link_label(4, 16) == "Gen4 x16"
    assert link_label(None, None) == "—"
    assert link_label(5, None) == "Gen5 x?"
