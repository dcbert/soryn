# Changelog

## Unreleased

- `--prom-file` is now written to a unique hidden `.<name>.*.tmp` file in
  the same folder and then renamed, so a textfile collector never reads an
  empty or partial file. An existing file keeps its permissions; a new one
  is `0644`.
- Config file values of the wrong type (`history_size = true`,
  `interval = true`, `history_size = 2.7`, `log_path = 5`, or a number
  or boolean written as a string such as `dcgm = "true"`) now give a
  warning that names the key, and the default is used.
- A config file value that soryn refuses (`interval = 0`, a negative
  `interval`, `history_size = 0`) now gives a warning that names the key
  and uses the default of that key, instead of a traceback. Other keys
  still apply.
- On Python 3.10, `tomli` is now installed as a dependency, so the config
  file is read instead of being ignored. Python 3.11+ is unchanged.
- Prometheus export escapes a line break in a label value as `\n`, so a
  GPU name or source with a line break no longer breaks the textfile.
- A config file named by `--config` or `$SORYN_CONFIG` that does not
  exist, or is not a regular file, now prints a warning with the path on
  stderr. Soryn still starts with the defaults. No config file at the
  default place stays silent.
- `soryn --json` without `--once` now exits with code 2 and says on
  stderr that `--json` needs `--once`, instead of starting the TUI.
- Process table shows `0 B` for a process that uses 0 bytes of VRAM;
  `—` now means only "unknown", and unknown rows still sort last.
- Insights no longer flicker: they latch on NVML busy/mem-ctrl (not noisy
  GPM 100 ms samples), stay on screen for a wall-clock dwell (~8 s), use
  a 10 pp Schmitt band so values hovering on a threshold do not flip the
  diagnosis, and freeze the sentence until it clears. Competing rules
  cannot steal a slot mid-read.
- Each TUI session writes an insight journal (`session.txt` + JSONL
  episodes) under `~/.local/share/soryn/insights/`. `soryn --report`
  reprints the latest so you can rank what to tune after the run.
- Public-project files: `CONTRIBUTING.md`, `SECURITY.md`, README
  screenshots, Ruff on CI.
- `format_bytes` moves to the next unit when rounding reaches the unit
  border, so `1024**2 - 1` shows `1.0 MiB`, not `1024.0 KiB`.

## 0.1.0 — 2026-08-15

First public alpha.

- NVML + psutil collectors, immutable snapshots, worker-thread TUI
- PCIe throughput next to VRAM, theoretical % from the **max** negotiated link
- Insight engine v2 (sample holds, offload / transfer / starve / imbalance / throttle)
- NVML GPM when the device supports it (no DCGM daemon)
- Optional JSONL / Prometheus export and vLLM `/metrics` hook
- DCGM is an injected-adapter hook only; official bindings are not wrapped yet
