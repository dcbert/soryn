"""Orchestrates collectors into immutable Snapshots plus a short history."""

from __future__ import annotations

import time
from collections import deque

from soryn.collectors.dcgm import DcgmCollector
from soryn.collectors.insights import InsightEngine
from soryn.collectors.nvml_gpu import NvmlGpuCollector
from soryn.collectors.system import SystemCollector
from soryn.collectors.vllm import VllmCollector
from soryn.config import Config
from soryn.export import append_jsonl, write_prom
from soryn.journal import InsightJournal
from soryn.merge import merge_dcgm
from soryn.models.metrics import Snapshot


class Monitor:
    """Thread-unsafe by design: call ``collect`` from a single worker thread."""

    def __init__(
        self,
        config: Config | None = None,
        *,
        gpu: NvmlGpuCollector | None = None,
        system: SystemCollector | None = None,
        insights: InsightEngine | None = None,
        dcgm: DcgmCollector | None = None,
        vllm: VllmCollector | None = None,
        journal: InsightJournal | None = None,
    ) -> None:
        self.config = config or Config()
        self._gpu = gpu or NvmlGpuCollector()
        self._system = system or SystemCollector()
        self._insights = insights or InsightEngine(self.config)
        self._dcgm = dcgm
        if self._dcgm is None and self.config.dcgm:
            self._dcgm = DcgmCollector(prof=self.config.dcgm_prof)
        self._vllm = vllm
        if self._vllm is None and self.config.vllm_url:
            self._vllm = VllmCollector(self.config.vllm_url)
        self._history: deque[Snapshot] = deque(maxlen=self.config.history_size)
        self._started = False
        # Only auto-open a journal when a directory is set. The CLI resolves
        # the XDG default so unit tests do not write into $HOME.
        if journal is not None:
            self._journal = journal
        elif self.config.insight_log and self.config.insight_log_dir:
            self._journal = InsightJournal(self.config.insight_log_dir)
        else:
            self._journal = None

    def start(self) -> None:
        if self._started:
            return
        self._gpu.start()
        self._system.start()
        if self._dcgm is not None:
            self._dcgm.start()
        if self._vllm is not None:
            self._vllm.start()
        self._started = True

    def stop(self) -> None:
        if not self._started:
            return
        self._gpu.stop()
        self._system.stop()
        if self._dcgm is not None:
            self._dcgm.stop()
        if self._vllm is not None:
            self._vllm.stop()
        if self._journal is not None:
            last = self._history[-1] if self._history else None
            self._journal.close(last)
        self._started = False

    def collect(self) -> Snapshot:
        if not self._started:
            self.start()
        gpu_sample = self._gpu.collect()
        system = self._system.collect()
        extra_errors = ()
        gpus = gpu_sample.gpus
        if self._dcgm is not None:
            dcgm = self._dcgm.collect()
            extra_errors = extra_errors + dcgm.errors
            by_index = {sample.index: sample for sample in dcgm.samples}
            gpus = tuple(
                merge_dcgm(gpu, by_index.get(gpu.index), prefer=self.config.prefer_dcgm)
                for gpu in gpus
            )
        app = None
        if self._vllm is not None:
            app, verrs = self._vllm.collect()
            extra_errors = extra_errors + verrs
        draft = Snapshot(
            timestamp=time.time(),
            host=gpu_sample.host,
            gpus=gpus,
            system=system,
            insights=(),
            errors=gpu_sample.errors + system.errors + extra_errors,
            app=app,
        )
        snapshot = Snapshot(
            timestamp=draft.timestamp,
            host=draft.host,
            gpus=draft.gpus,
            system=draft.system,
            insights=self._insights.evaluate(draft, tuple(self._history)),
            errors=draft.errors,
            app=draft.app,
        )
        self._history.append(snapshot)
        if self._journal is not None:
            self._journal.observe(snapshot)
        if self.config.log_path:
            append_jsonl(self.config.log_path, snapshot)
        if self.config.prom_file:
            write_prom(self.config.prom_file, snapshot)
        return snapshot

    @property
    def history(self) -> tuple[Snapshot, ...]:
        return tuple(self._history)

    @property
    def journal(self) -> InsightJournal | None:
        return self._journal

    def __enter__(self) -> Monitor:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()
