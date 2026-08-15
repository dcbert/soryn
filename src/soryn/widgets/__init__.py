"""Textual widgets for the overview and detail screens."""

from soryn.widgets.comparison import ComparisonStrip
from soryn.widgets.gpu_card import GPUCard
from soryn.widgets.insight_panel import InsightPanel
from soryn.widgets.pcie_gauge import PCIeGauge
from soryn.widgets.process_table import ProcessTable
from soryn.widgets.sparkline_history import SparklineHistory

__all__ = [
    "ComparisonStrip",
    "GPUCard",
    "InsightPanel",
    "PCIeGauge",
    "ProcessTable",
    "SparklineHistory",
]
