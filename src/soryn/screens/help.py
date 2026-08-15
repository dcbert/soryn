"""Help overlay: what the metrics mean for training and inference."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Markdown, Static

HELP = """\
# What these metrics mean for AI

**Soryn** answers one question: *what is the GPU waiting on — tune software, or upgrade hardware?*

## Labels (read these literally)

| Number | Meaning |
|--------|---------|
| **GPU busy %** | Share of the sample window with *any* kernel running. Not SM activity, not occupancy, not MFU. |
| **Mem-ctrl / DRAM %** | Time the memory controller was active — bandwidth pressure, **not** VRAM fullness. |
| **VRAM used / total / reserved** | Capacity. Reserved is driver/context holdback, **not** CPU offload. Danger above ~85–90%. |
| **PCIe TX/RX** | H2D/D2H and host offload. Throughput is a **~20 ms** window. **% is of the max negotiated link** — current gen often downshifts to Gen1/2 when idle (ASPM). |
| **Power / temp / throttle** | Hardware leaving performance on the table. Fix this before changing batch. |

Soryn does **not** compute MFU or tokens/s from these numbers.

**GPM** (SM act, occupancy, Tensor, DRAM) is NVML GPU Performance Metrics.
Officially Hopper or newer **if the device supports it** — Soryn probes at
runtime and hides the rows when it does not. Insights latch on the stabler
NVML busy/mem-ctrl samples. A diagnosis has to hold for a few seconds
before it appears; the sentence then stays put (~8 s, and until the
condition has been gone for a few more) so you can read it. Live
percentages stay on the GPU cards — the insight text does not rewrite
mid-sentence.

## Insight journal

Each TUI session writes a journal under `~/.local/share/soryn/insights/`
(override with `--insight-log DIR`, disable with `--no-insight-log`).
It records **episodes** — when a diagnosis latched and when it cleared —
plus the GPU/host numbers at the start, and a “what to tune first”
ranking. After you quit:

```
soryn --report
```

`--log soryn.jsonl` is the raw per-sample dump; the journal is the
readable after-action review.

## The offloading signature

VRAM near full **and** PCIe TX/RX staying high **and** host RAM rising or already tight.
That combination usually means layers or KV-cache are spilling to the host.
Expect a latency/throughput tax until you shrink context/batch or add VRAM.
A single PCIe spike is not offload. Chrome + a compositor is not a CUDA workload.

## Training

- Target **sustained high GPU busy**. Low busy + busy PCIe + disk is usually the data loader.
- Watch **multi-GPU imbalance** (>15 pp). Pipeline bubbles and uneven shards waste cards.
- Disk write spikes during checkpoints are a frequent silent killer.

## Inference (especially LLM decode)

- Often **memory-bandwidth bound** at small batch: high GPU busy *and* high mem-ctrl.
- KV-cache pressure shows up as VRAM climbing with context. Do not blindly raise sequence length.
- Offload (CPU / disk) shows up as the offloading signature above.

## Keys

- `1` overview · `2` processes · `a` all PIDs · `d` GPU detail · `[` `]` prev/next GPU
- `?` this help · `q` quit
"""


class HelpScreen(ModalScreen[None]):
    BINDINGS = [("escape", "app.pop_screen", "Close"), ("q", "app.pop_screen", "Close")]

    def compose(self) -> ComposeResult:
        with VerticalScroll(id="help-body"):
            yield Static("Soryn — help  (Esc to close)", id="help-title")
            yield Markdown(HELP)
