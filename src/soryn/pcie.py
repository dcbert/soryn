"""PCIe generation / width tables and theoretical bandwidth.

NVML reports throughput in KB/s over a ~20 ms window. Theoretical max is
derived from the negotiated generation and width using the standard
encoding-overhead tables (unidirectional payload).
"""

from __future__ import annotations

# Unidirectional payload GB/s (10^9 bytes/s) per lane after encoding.
# Gen1/2: 8b/10b. Gen3–5: 128b/130b. Gen6: Flit / PAM4.
PCIE_GBPS_PER_LANE: dict[int, float] = {
    1: 0.250,
    2: 0.500,
    3: 0.9846153846,  # 8.0 GT/s * 128/130
    4: 1.9692307692,  # 16.0 GT/s * 128/130
    5: 3.9384615385,  # 32.0 GT/s * 128/130
    6: 7.563,  # 64.0 GT/s Flit mode (approx.)
}

# NVML PCIe throughput is documented as KB/s. Treat the unit as 1024-byte KB
# and present GB/s in SI (1e9) so it sits next to the theoretical table.
_KB_TO_BYTES = 1024
_BYTES_PER_GB = 1_000_000_000


def pcie_theoretical_gbps(generation: int, width: int) -> float:
    """Unidirectional theoretical payload bandwidth in GB/s.

    Unknown generations above 6 are scaled as successive doublings of Gen6.
    Non-positive gen/width or unknown gen < 1 yield 0.0.
    """
    if generation <= 0 or width <= 0:
        return 0.0
    per_lane = PCIE_GBPS_PER_LANE.get(generation)
    if per_lane is None:
        if generation > 6:
            per_lane = PCIE_GBPS_PER_LANE[6] * (2 ** (generation - 6))
        else:
            return 0.0
    return per_lane * width


def kbps_to_gbps(kbps: int | float) -> float:
    """Convert NVML KB/s to SI GB/s."""
    return (float(kbps) * _KB_TO_BYTES) / _BYTES_PER_GB


def pcie_util_pct(throughput_gbps: float | None, theoretical_gbps: float | None) -> float | None:
    """Utilisation of one direction of the PCIe pipe, 0–100+."""
    if throughput_gbps is None or theoretical_gbps is None or theoretical_gbps <= 0:
        return None
    return (throughput_gbps / theoretical_gbps) * 100.0


def link_label(generation: int | None, width: int | None) -> str:
    """Human label such as ``Gen4 x16``."""
    if generation is None and width is None:
        return "—"
    gen = f"Gen{generation}" if generation is not None else "Gen?"
    lanes = f"x{width}" if width is not None else "x?"
    return f"{gen} {lanes}"
