# Security policy

Soryn is a **local observer**. It reads NVML and host counters; it does
not start daemons, does not send telemetry, and does not kill processes.

## What it touches

- NVIDIA NVML on this machine
- `psutil` host stats
- Optional local files: JSONL logs, Prometheus textfile, insight journal
  (default `~/.local/share/soryn/insights/`)
- Optional HTTP GET to a `--vllm-url` you pass (your vLLM `/metrics`)

The journal and JSONL can record process names, PIDs, hostnames, and
utilization. Treat those files as machine-local. Do not commit them.

## Supported versions

| Version | Supported |
|---------|-----------|
| 0.1.x   | Yes       |

This is an alpha. Security fixes land on `main`.

## Reporting a vulnerability

Please **do not** open a public issue for a vulnerability.

Email [dc.bert@outlook.com](mailto:dc.bert@outlook.com) with:

- a description of the issue
- steps to reproduce
- impact (data leak, local code exec, unexpected network, …)

You should hear back within a few days. Please give a reasonable window
before any public disclosure.

## Scope notes

- Missing NVIDIA permissions or a failed NVML init is not a vulnerability;
  Soryn is supposed to stay up and say so.
- Scraping a vLLM URL you pointed it at is intended.
- Soryn will not wrap official DCGM in 0.1; `--dcgm` is an injected
  adapter hook only.
