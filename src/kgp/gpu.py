"""Host GPU memory during a stage, sampled from ``nvidia-smi``.

The sampler reads ``nvidia-smi --query-gpu=memory.used`` about five times a
second while a stage runs. It records the baseline read before the stage, the
peak read during it, and the difference in MiB. When ``nvidia-smi`` fails,
every value is null.

The figure is for the whole card. A model server idling on the same host
counts in the baseline and in the peak, so it cancels out of the difference.
"""

from __future__ import annotations

import subprocess
import threading
from collections.abc import Callable
from dataclasses import dataclass

NVIDIA_SMI = ("nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits")
INTERVAL_SECONDS = 0.2
SMI_TIMEOUT = 10.0
MAX_FAILED_READS = 3

Reader = Callable[[], "int | None"]


def nvidia_smi_mib() -> int | None:
    """Memory in use on every GPU, summed, in MiB. ``None`` when the command
    fails or prints nothing usable."""
    try:
        done = subprocess.run(  # the command is fixed here
            NVIDIA_SMI, capture_output=True, text=True, timeout=SMI_TIMEOUT, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    values = [int(line.strip()) for line in done.stdout.splitlines() if line.strip().isdigit()]
    return sum(values) if values else None


@dataclass(frozen=True)
class GpuReading:
    """What the sampler saw: baseline and peak in MiB, and how many readings."""

    baseline_mib: int | None
    peak_mib: int | None
    samples: int

    @property
    def delta_mib(self) -> int | None:
        if self.baseline_mib is None or self.peak_mib is None:
            return None
        return self.peak_mib - self.baseline_mib

    def as_json(self) -> dict[str, int | None]:
        return {
            "baseline_mib": self.baseline_mib,
            "peak_mib": self.peak_mib,
            "delta_mib": self.delta_mib,
            "samples": self.samples,
        }


class GpuSampler:
    """``with GpuSampler() as sampler: ...`` then ``sampler.reading()``.

    ``reader`` is swapped in tests. The baseline counts as the first reading,
    so a stage too fast for the thread still has a peak.
    """

    def __init__(self, reader: Reader = nvidia_smi_mib, interval: float = INTERVAL_SECONDS) -> None:
        self._reader = reader
        self._interval = interval
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._baseline: int | None = None
        self._peak: int | None = None
        self._samples = 0
        self._failed = 0

    def _safe_read(self) -> int | None:
        try:
            return self._reader()
        except Exception:  # a broken reader must not kill the stage
            return None

    def __enter__(self) -> GpuSampler:
        self._baseline = self._safe_read()
        if self._baseline is not None:
            self._peak = self._baseline
            self._samples = 1
            self._thread = threading.Thread(target=self._loop, name="kgp-gpu-sampler", daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=SMI_TIMEOUT + 1.0)

    def _loop(self) -> None:
        while not self._stop.wait(self._interval):
            value = self._safe_read()
            if value is None:
                self._failed += 1
                if self._failed >= MAX_FAILED_READS:
                    return
                continue
            self._samples += 1
            if self._peak is None or value > self._peak:
                self._peak = value

    def reading(self) -> GpuReading:
        return GpuReading(self._baseline, self._peak, self._samples)
