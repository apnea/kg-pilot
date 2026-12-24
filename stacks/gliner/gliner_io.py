"""Model plumbing for the GLiNER-stack scripts. Needs torch, so it lives in the
image (kgp/gliner) and is never imported by the host test-suite.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

from common import PINNED_REVISIONS, fail, log, next_batch_sizes


def choose_device(request: str) -> str:
    """``"cpu"`` or ``"cuda"`` for ``GLiNER.from_pretrained(map_location=...)``.

    ``auto`` takes CUDA when a device is visible. Before a model loads, one
    small matmul proves that this torch build has kernels for the card; a CUDA
    build without kernels for the GPU's compute capability otherwise dies on
    the first real call with "no kernel image is available".
    """
    import torch

    if request == "cpu":
        return "cpu"
    if not torch.cuda.is_available():
        if request == "cuda":
            fail(
                f"--device cuda was given but torch {torch.__version__} sees no CUDA device"
            )
        log(f"no CUDA device visible; torch {torch.__version__} runs on CPU")
        return "cpu"
    try:
        ones = torch.ones(16, 16, device="cuda")
        float((ones @ ones).sum().item())
    except RuntimeError as error:
        if "no kernel image" in str(error):
            fail(
                f"torch {torch.__version__} (CUDA {torch.version.cuda}) has no kernel for this GPU: "
                f"{torch.cuda.get_device_name(0)}, capability {torch.cuda.get_device_capability(0)}; "
                f"compiled for {torch.cuda.get_arch_list()}"
            )
        raise
    log(
        f"torch {torch.__version__} (CUDA {torch.version.cuda}) on "
        f"{torch.cuda.get_device_name(0)}, capability {torch.cuda.get_device_capability(0)}"
    )
    return "cuda"


def load_model(
    model_id: str,
    device: str,
    dtype: str | None = None,
    local_only: bool = True,
) -> Any:
    """``GLiNER.from_pretrained`` with the stack's defaults.

    Weights come from the cache volume (``HF_HOME``), filled once by
    ``warmup.py``. A job does not download: with ``local_only`` a missing
    weight is a clear error, not a slow network timeout.
    """
    from gliner import GLiNER

    kwargs: dict = {"map_location": device, "local_files_only": local_only}
    revision = PINNED_REVISIONS.get(model_id)
    if revision:
        kwargs["revision"] = revision
    if dtype:
        kwargs["dtype"] = dtype
    try:
        return GLiNER.from_pretrained(model_id, **kwargs)
    except Exception as error:
        if local_only:
            fail(
                f"cannot load {model_id!r} from the local cache (HF_HOME={os.environ.get('HF_HOME')!r}): "
                f"{type(error).__name__}: {error}. Run warmup.py once with network access."
            )
        raise


def run_with_backoff(label: str, call: Callable[[int], Any], batch_size: int) -> Any:
    """``(call(batch_size), batch_size_used)``. On a CUDA out-of-memory error the
    batch is halved and the call retried, down to one sentence per call. The
    batch size changes only speed, so the rows are the same either way."""
    import torch

    for size in next_batch_sizes(batch_size):
        try:
            return call(size), size
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if size == 1:
                raise
            log(
                f"{label}: CUDA out of memory at batch size {size}; retrying with {max(1, size // 2)}"
            )
    raise AssertionError("unreachable")
