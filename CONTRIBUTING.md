# Contributing to Soryn

Thanks for wanting to help. Soryn is a small, opinionated TUI. The
design contracts in [docs/README.md](docs/README.md) are the source of
truth — please read those before adding a metric, insight, or screen.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Python 3.10+ on Linux. An NVIDIA driver is optional: tests are mocked,
and `soryn --once` still starts if NVML is missing.

## Checks

```bash
pytest
ruff check src tests scripts
```

CI runs both on every push and pull request.

To refresh the README screenshots after a UI change:

```bash
python scripts/capture_screenshots.py
```

## What belongs here

- Fixes and tests that keep labels honest (`GPU busy` is not SM activity).
- Insights that fire only on **sustained** signals (see
  [docs/03-insights-engine.md](docs/03-insights-engine.md)).
- Collectors that degrade to `—` instead of inventing zeros.

## What does not

- Process kill, env-tree dumps, or niceness controls (nvitop’s job).
- MFU or tokens/s derived from GPU busy.
- AMD / Intel / Apple Silicon in this repo’s current scope.
- Copying a feature “because nvtop has it” when the catalog marks it Reject.

Unknown config keys are ignored on purpose. Keep that contract.

## Pull requests

1. One idea per PR.
2. Tests for the rule or label you change.
3. No drive-by refactors.
4. Update [CHANGELOG.md](CHANGELOG.md) under **Unreleased**.

By contributing you agree your work is licensed under the MIT License
in [LICENSE](LICENSE).
