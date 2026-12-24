"""Host GPU memory during a stage (``kgp.gpu``)."""

from __future__ import annotations

import time

from kgp.gpu import GpuReading, GpuSampler, nvidia_smi_mib


def rising(values):
    steps = iter(values)
    return lambda: next(steps, values[-1])


def test_the_sampler_records_baseline_peak_and_difference():
    with GpuSampler(reader=rising([3435, 3500, 4100, 3900]), interval=0.01) as sampler:
        time.sleep(0.09)
    reading = sampler.reading()
    assert reading == GpuReading(baseline_mib=3435, peak_mib=4100, samples=reading.samples)
    assert reading.samples >= 4
    assert reading.delta_mib == 665
    assert reading.as_json() == {
        "baseline_mib": 3435,
        "peak_mib": 4100,
        "delta_mib": 665,
        "samples": reading.samples,
    }


def test_a_stage_too_fast_for_the_thread_still_has_a_peak():
    with GpuSampler(reader=rising([1000, 4000]), interval=60.0) as sampler:
        pass
    assert sampler.reading() == GpuReading(baseline_mib=1000, peak_mib=1000, samples=1)
    assert sampler.reading().delta_mib == 0


def test_memory_that_only_sheds_never_gives_a_negative_difference():
    with GpuSampler(reader=rising([4000, 3000, 2900]), interval=0.01) as sampler:
        time.sleep(0.05)
    reading = sampler.reading()
    assert (reading.baseline_mib, reading.peak_mib, reading.delta_mib) == (4000, 4000, 0)
    assert reading.samples >= 2


def test_a_missing_nvidia_smi_gives_nulls():
    with GpuSampler(reader=lambda: None) as sampler:
        pass
    reading = sampler.reading()
    assert reading.as_json() == {
        "baseline_mib": None,
        "peak_mib": None,
        "delta_mib": None,
        "samples": 0,
    }


def test_a_reader_that_raises_or_starts_failing_midway():
    def broken():
        raise RuntimeError("no card")

    with GpuSampler(reader=broken) as sampler:
        pass
    assert sampler.reading().baseline_mib is None
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) > 2:
            return None
        return 2000 + len(calls)

    with GpuSampler(reader=flaky, interval=0.01) as sampler:
        time.sleep(0.2)
    assert sampler.reading().peak_mib == 2002  # the thread gave up after three failed reads
    assert len(calls) <= 6


def test_the_real_command():
    value = nvidia_smi_mib()
    assert value is None or (isinstance(value, int) and value >= 0)


def test_a_negative_sample_is_not_a_peak():
    with GpuSampler(reader=rising([10, 5, 7]), interval=0.01) as sampler:
        time.sleep(0.05)
    assert sampler.reading().peak_mib == 10 and sampler.reading().samples >= 3
