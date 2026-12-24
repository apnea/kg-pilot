"""``kgp warmup``: run each job image once, with a network, so that weights
land in the image's cache volume before any job runs offline.

Per image, in order:

1. the warm-up script the registry lists, when the image has one. For
   ``kgp/gliner`` that is ``/work/warmup.py``, which downloads the GLiNER
   models into the ``kgp_hf_cache`` volume. It also gets every model id the
   experiment files name in a ``model`` parameter, so that a stack runs
   offline exactly as its experiment file spells it;
2. each component of the image, once, on the contract fixture.

Warm-up is the only time a container gets a network. It runs as the image's
own user (root): a fresh cache volume lets only root write into it, and the
jobs that follow only read.

A missing image is a recorded failure, not a crash. The exit code is 1 when
anything failed.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Sequence
from itertools import chain

import kgp_contract as kc

from kgp.docker import Docker, Mount, job_command, tail
from kgp.errors import HarnessError
from kgp.experiments import load_experiment
from kgp.paths import Repo
from kgp.registry import COMPONENTS, Component
from kgp.report import FAILED, OK, StageRecord
from kgp.stage import StageOptions, StageRunner

FIXTURE_SENTENCES = "contract/tests/fixtures/standin_00.sentences.json"
FIXTURE_SCHEMA = "contract/tests/fixtures/schema_min.json"


def job_images() -> dict[str, list[Component]]:
    """The job components of each image, by image, in registry order."""
    images: dict[str, list[Component]] = {}
    for spec in COMPONENTS.values():
        if spec.is_job:
            images.setdefault(spec.image, []).append(spec)
    return images


def referenced_models(repo: Repo) -> dict[str, list[str]]:
    """The model ids the experiment files name in a ``model`` parameter, by
    component. A file under ``experiments/`` that is not an experiment, such
    as the stack's health notes, is skipped."""
    models: dict[str, list[str]] = {}
    for name in repo.experiment_names():
        try:
            experiment = load_experiment(repo, name)
        except HarnessError:
            continue
        for spec in experiment.roles.values():
            if spec is None:
                continue
            model = spec.params.get("model")
            if (
                isinstance(model, str)
                and model
                and model not in models.setdefault(spec.component, [])
            ):
                models[spec.component].append(model)
    return models


def _pairs(values: Sequence[str]) -> Iterator[str]:
    return chain.from_iterable(("--extra-model", value) for value in values)


def _log_record(record: StageRecord, what: str, log: Callable[[str], None]) -> bool:
    """Report one warm-up run. Returns whether it failed."""
    if not record.failed:
        log(
            f"  PASS {what}: {record.seconds:.1f} s"
            + (f", {record.rows} rows" if record.rows else "")
        )
        return False
    log(f"  FAIL {what}: {record.outcome}: {record.error}")
    if record.stderr_tail:
        log("  stderr tail:\n    " + record.stderr_tail.replace("\n", "\n    "))
    return True


def warm_up(
    repo: Repo,
    only: Sequence[str] | None = None,
    options: StageOptions | None = None,
    docker: Docker | None = None,
    log: Callable[[str], None] = print,
) -> int:
    """Warm every job image, or only those named. Returns 1 when anything
    failed."""
    repo.require()
    options = options or StageOptions()
    docker = docker or Docker()
    images = job_images()
    if only:
        unknown = [image for image in only if image not in images]
        if unknown:
            known = ", ".join(sorted(images))
            raise HarnessError(f"not a job image: {', '.join(unknown)}; the job images are {known}")
    fixture, schema = repo.resolve(FIXTURE_SENTENCES), repo.resolve(FIXTURE_SCHEMA)
    if not fixture.is_file() or not schema.is_file():
        raise HarnessError("the contract fixture is missing; nothing can be warmed against it")
    doc = kc.load_sentences(str(fixture))
    runner = StageRunner(repo, schema, "warmup", docker, options, log)
    models = referenced_models(repo)
    failed = 0

    for image in only or sorted(images):
        components = images[image]
        image_id = runner.image_id(image)
        if image_id is None:
            failed += 1
            log(f"FAIL {image}: not installed; build it with: make images")
            continue
        log(f"{image} ({image_id[7:19]}): {', '.join(spec.name for spec in components)}")

        warmer = next((spec for spec in components if spec.warmup), None)
        if warmer is not None:
            failed += _run_warmer(repo, docker, options, image, warmer, components, models, log)

        for spec in components:
            record = StageRecord(stage=spec.name, paper_id=doc["paper_id"], kind=spec.kind)
            record, _ = runner.launch_job(record, spec, {}, doc, fixture, {}, network=True)
            failed += _log_record(record, f"{spec.name} on the fixture", log)
    log(f"warmup: {failed} failure(s)")
    return 1 if failed else 0


def _run_warmer(
    repo: Repo,
    docker: Docker,
    options: StageOptions,
    image: str,
    warmer: Component,
    components: Sequence[Component],
    models: dict[str, list[str]],
    log: Callable[[str], None],
) -> int:
    """Run an image's warm-up script, with a network and every model id the
    experiment files name. Returns 1 when it failed."""
    extra = sorted({model for spec in components for model in models.get(spec.name, [])})
    name = "kgp-warmup-" + image.replace("/", "-").replace(":", "-")
    argv = job_command(
        image,
        ["python", f"/work/{warmer.warmup}", *_pairs(extra)],
        [Mount(str(repo.resolve(warmer.mounted_code)), "/work")],
        volumes=warmer.volumes,
        name=name,
        gpus=options.gpus,
        network=True,
    )
    record = StageRecord(stage=warmer.warmup or warmer.name, paper_id=None, kind=warmer.kind)
    record.command = argv
    started = time.perf_counter()
    done, timed_out = docker.run(argv, options.job_timeout or None)
    record.seconds = time.perf_counter() - started
    if timed_out:
        docker.remove(name)
        record.status, record.outcome = FAILED, "timeout"
        record.error = f"timed out after {record.seconds:.0f} s"
    elif done is None:  # pragma: no cover - Docker.run returns one or the other
        record.status, record.outcome, record.error = FAILED, "crash", "no answer from docker"
    else:
        record.exit_code, record.stderr_tail = done.returncode, tail(done.stderr)
        if done.returncode == 0:
            record.status = OK
        else:
            record.status = FAILED
            record.outcome = "contract_error" if done.returncode == 2 else "crash"
            record.error = f"exit code {done.returncode}"
    return 1 if _log_record(record, warmer.warmup or warmer.name, log) else 0
