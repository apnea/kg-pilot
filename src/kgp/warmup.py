"""``kgp warmup``: run each job image once, with a network, so that weights
land in the image's cache volume before any job runs offline.

Per image, in order:

1. the warm-up script the registry lists, when the image has one. For
   ``kgp/gliner`` that is ``/work/warmup.py``, which downloads the GLiNER
   models into the ``kgp_hf_cache`` volume. It also gets every model id the
   experiment files name in a ``model`` parameter, so that a stack runs
   offline exactly as its experiment file spells it;
2. each component of the image, once, on the contract fixture.

Warm-up is the only time a container gets a network. Everything a cache
volume holds belongs to the host user, the user the jobs run as: a root
one-shot hands the volume over first, then the warm-up script itself runs as
the host user. A job with ``--network none`` only reads the cache
(``huggingface_hub`` 2.8.0 opens nothing for writing when it resolves a model
offline), but a later warm-up has to write into what the last one left.

A missing image is a recorded failure, not a crash. The exit code is 1 when
anything failed.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Sequence
from itertools import chain

import kgp_contract as kc

from kgp.docker import DOCKER, Docker, Mount, job_command, tail
from kgp.errors import HarnessError
from kgp.experiments import load_experiment
from kgp.paths import Repo
from kgp.registry import COMPONENTS, Component
from kgp.report import FAILED, OK, StageRecord
from kgp.stage import StageOptions, StageRunner

FIXTURE_SENTENCES = "contract/tests/fixtures/standin_00.sentences.json"
FIXTURE_SCHEMA = "contract/tests/fixtures/schema_min.json"

#: Runs as root inside the image: hands a cache volume to the host user. Runs
#: on Python 3.8 too (``kgp/dygiepp``). Symlinks are left alone.
OWNERSHIP = """import os, stat, sys
uid, gid, target = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
changed = 0
for root, dirs, files in os.walk(target):
    for path in [root] + [os.path.join(root, name) for name in files]:
        if os.path.islink(path):
            continue
        info = os.lstat(path)
        want = stat.S_IRUSR | stat.S_IWUSR | (stat.S_IXUSR if stat.S_ISDIR(info.st_mode) else 0)
        if (info.st_uid, info.st_gid) != (uid, gid) or info.st_mode & want != want:
            os.chown(path, uid, gid)
            os.chmod(path, info.st_mode | want)
            changed += 1
print(changed)
"""


def volume_name(volume: str) -> tuple[str, str]:
    """A named volume as the registry spells it, ``name:/path``, as
    ``(name, path)``."""
    name, _, path = volume.partition(":")
    if not name or name.startswith("/") or not path.startswith("/"):
        raise HarnessError(f"{volume!r} is not a named volume spelled name:/path")
    return name, path


def prepare_volume(
    docker: Docker, image: str, volume: str, user: str, timeout: float | None = None
) -> StageRecord:
    """Root, once: make everything in a cache volume belong to ``user`` and
    writable by it.

    A volume filled by a root warm-up holds root-owned directories that the
    host user cannot write into, and ``huggingface_hub`` writes its tree
    listings with mode 0600. The handover adopts all of it. An empty or fresh
    volume is fine too. Returns the record; ``rows`` is the number of entries
    changed.
    """
    name, path = volume_name(volume)
    uid, _, gid = user.partition(":")
    argv = [
        DOCKER,
        "run",
        "--rm",
        "--user",
        "0:0",
        "--network",
        "none",
        "--entrypoint",
        "python",
        "-v",
        f"{name}:{path}",
        image,
        "-c",
        OWNERSHIP,
        uid,
        gid,
        path,
    ]
    record = StageRecord(stage=f"volume {name}", paper_id=None, kind="job")
    record.command = argv
    started = time.perf_counter()
    done, timed_out = docker.run(argv, timeout)
    record.seconds = time.perf_counter() - started
    if timed_out or done is None:  # pragma: no cover - Docker.run returns one or the other
        record.outcome, record.error = "timeout", "the handover did not finish"
    else:
        record.exit_code, record.stderr_tail, record.stdout_tail = (
            done.returncode,
            tail(done.stderr),
            tail(done.stdout),
        )
        if done.returncode == 0:
            record.status = OK
            record.rows = int(done.stdout.strip().split()[-1]) if done.stdout.strip() else 0
        else:
            record.outcome, record.error = "crash", f"exit code {done.returncode}"
    return record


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


def _log_record(record: StageRecord, what: str, log: Callable[[str], None], unit="rows") -> bool:
    """Report one warm-up run. Returns whether it failed."""
    if not record.failed:
        log(
            f"  PASS {what}: {record.seconds:.1f} s"
            + (f", {record.rows} {unit}" if record.rows else "")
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
            for volume in warmer.volumes:
                record = prepare_volume(
                    docker, image, volume, options.user, options.job_timeout or None
                )
                what = f"volume {volume_name(volume)[0]} handed to {options.user}"
                failed += _log_record(record, what, log, unit="entries")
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
    """Run an image's warm-up script, as the host user, with a network and
    every model id the experiment files name. Returns 1 when it failed."""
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
        user=options.user,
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
