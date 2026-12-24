"""Running one stage of an experiment for one paper, through the cache.

The order is the cache rule of contract/README.md, section 8: compute the key,
return a stored output when its key matches, else run the stage and store
what it produced. A failure is recorded and nothing is stored, so the next
run tries again.

A job stage launches one container (section 6). A service stage runs host
code that calls a long-lived container (section 7). Both are timed, and both
get their GPU memory sampled while they run.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import kgp_contract as kc

from kgp.cache import (
    ASSERTIONS_FILE,
    META_FILE,
    CacheKey,
    config_digest,
    digest_bytes,
    harness_code_hash,
    hash_code,
    input_digest,
    now_iso,
    sha256_file,
    version_of,
    write_json,
)
from kgp.docker import Docker, Mount, container_command, host_user, job_command, tail
from kgp.errors import HarnessError, ServiceError
from kgp.experiments import StagePlan
from kgp.gpu import GpuReading, GpuSampler
from kgp.openie import Row
from kgp.openie import extract as openie_extract
from kgp.paths import Repo
from kgp.registry import COMPONENTS, Component
from kgp.report import CACHED, FAILED, OK, StageRecord
from kgp.services import CoreNlpClient, corenlp_base_url

Runner = Callable[..., "tuple[list[Row], dict[str, Any]]"]

UPSTREAM_SUFFIX = ".assertions.jsonl"


@dataclass
class StageOptions:
    """How stages run."""

    gpus: bool = False
    no_cache: bool = False
    #: Wall-clock limit for one job container; 0 means no limit.
    job_timeout: float = 3600.0
    #: Limit for one request to a service.
    request_timeout: float = 300.0
    #: The ``--user`` a job container runs as.
    user: str = field(default_factory=host_user)


def run_openie(
    repo: Repo,
    doc: dict[str, Any],
    upstream: Mapping[str, list[Row]],
    params: dict[str, Any],
    schema: kc.Schema,
    options: StageOptions,
) -> tuple[list[Row], dict[str, Any]]:
    """The ``openie`` service stage: CoreNLP over HTTP."""
    client = CoreNlpClient(timeout=options.request_timeout)
    if not client.ready():
        raise ServiceError(
            f"CoreNLP at {client.base_url} is not ready; start it with: make services-up"
        )
    return openie_extract(repo, doc, upstream, params, schema, client)


#: What runs a service component on the host.
SERVICE_RUNNERS: dict[str, Runner] = {"openie": run_openie}


def store_stage(
    cache_dir: Path, meta: dict[str, Any], rows: list[Row] | None, source: Path | None = None
) -> None:
    """Put ``assertions.jsonl`` and ``meta.json`` in ``cache_dir`` in one
    step, so a half-written entry is never visible under its final name.
    ``source`` is a file to copy; without it, ``rows`` are written."""
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = cache_dir.parent / f".staging-{uuid.uuid4().hex}"
    staging.mkdir()
    try:
        if source is not None:
            shutil.copyfile(source, staging / ASSERTIONS_FILE)
        else:
            kc.write_assertions(rows or [], str(staging / ASSERTIONS_FILE))
        write_json(staging / META_FILE, meta)
        if cache_dir.exists():
            shutil.rmtree(cache_dir)
        os.replace(staging, cache_dir)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


class StageRunner:
    """Runs stages for one experiment. One per ``kgp run``: it remembers the
    image ids and the code hashes it has looked up."""

    def __init__(
        self,
        repo: Repo,
        schema_path: Path,
        experiment: str,
        docker: Docker | None = None,
        options: StageOptions | None = None,
        log: Callable[[str], None] = lambda message: None,
    ) -> None:
        self.repo = repo
        self.schema_path = schema_path
        self.schema = kc.load_schema(str(schema_path))
        self.experiment = experiment
        self.docker = docker or Docker()
        self.options = options or StageOptions()
        self._log = log
        self._image_ids: dict[str, str | None] = {}
        self._code_hashes: dict[tuple[str, ...], str] = {}

    # -- lookups ------------------------------------------------------------

    def image_id(self, image: str) -> str | None:
        if image not in self._image_ids:
            self._image_ids[image] = self.docker.image_id(image)
        return self._image_ids[image]

    def code_hash(self, spec: Component) -> str:
        """A hash of the component's code. A service runs host code, so the
        harness's own modules count as its code too."""
        if spec.code not in self._code_hashes:
            code = hash_code(self.repo, spec.code)
            if not spec.is_job:
                code = digest_bytes(
                    [code.encode("ascii"), harness_code_hash(self.repo).encode("ascii")]
                )
            self._code_hashes[spec.code] = code
        return self._code_hashes[spec.code]

    # -- one stage ------------------------------------------------------------

    def run(
        self,
        paper_id: str,
        doc: dict[str, Any],
        stage: StagePlan,
        upstream: Mapping[str, Path | None],
    ) -> tuple[StageRecord, Path | None]:
        """Run ``stage`` for one paper. ``upstream`` maps each role the
        component reads to the file that stands for it, or to ``None``.

        Returns the record and the stored ``assertions.jsonl``, which is
        ``None`` when the stage failed.
        """
        spec = COMPONENTS[stage.component]
        record = StageRecord(stage=spec.name, paper_id=paper_id, kind=spec.kind)
        sentences_path = self.repo.sentences_path(paper_id)
        image_id = self.image_id(spec.image)
        if spec.is_job and image_id is None:
            return self._failed(
                record, "image_missing", f"image {spec.image} is not installed (make images)"
            )

        inputs = [("sentences", sha256_file(sentences_path))]
        for role in spec.reads:
            path = upstream.get(role)
            inputs.append((f"upstream:{role}", sha256_file(path) if path is not None else None))
        key = CacheKey(
            component=spec.name,
            version=version_of(image_id, self.code_hash(spec)),
            config_hash=config_digest(
                self.repo,
                stage.params,
                self.schema_path,
                {} if spec.is_job else {"contract": kc.__version__},
            ),
            input_hash=input_digest(inputs),
        )
        cache_dir = key.dir(self.repo.cache_root())
        record.version, record.config_hash, record.input_hash = (
            key.version,
            key.config_hash,
            key.input_hash,
        )
        record.cache_dir = self.repo.rel(cache_dir)

        if not self.options.no_cache and (stored := self._stored(cache_dir, doc)) is not None:
            record.status, record.cached, record.seconds, record.exit_code = CACHED, True, 0.0, 0
            record.rows, record.rows_by_type = len(stored), kc.summarize(stored)
            record.gpu_mib = GpuReading(None, None, 0).as_json()  # nothing ran, nothing was read
            return record, cache_dir / ASSERTIONS_FILE

        if spec.is_job:
            return self._run_job(spec, stage, doc, sentences_path, upstream, record, cache_dir)
        return self._run_service(spec, stage, doc, upstream, record, cache_dir)

    # -- the cache --------------------------------------------------------------

    def _stored(self, cache_dir: Path, doc: dict[str, Any]) -> list[Row] | None:
        """The rows of a cached output, or ``None`` when there is none or it
        no longer validates."""
        path = cache_dir / ASSERTIONS_FILE
        if not path.is_file():
            return None
        try:
            return kc.read_assertions(
                str(path), sentences=kc.sentence_index(doc), schema=self.schema
            )
        except (kc.ContractError, OSError, ValueError) as error:
            self._log(
                f"{self.repo.rel(path)} is cached but unreadable; the stage runs again: {error}"
            )
            return None

    def _store(
        self,
        cache_dir: Path,
        record: StageRecord,
        rows: list[Row],
        meta: dict[str, Any],
        source: Path | None,
    ) -> tuple[StageRecord, Path]:
        store_stage(cache_dir, meta, rows, source)
        record.status, record.exit_code, record.rows = OK, 0, len(rows)
        record.rows_by_type = kc.summarize(rows)
        return record, cache_dir / ASSERTIONS_FILE

    def _failed(self, record: StageRecord, outcome: str, error: str) -> tuple[StageRecord, None]:
        record.status, record.outcome, record.error = FAILED, outcome, error[:1000]
        return record, None

    def _meta(
        self, spec: Component, stage: StagePlan, record: StageRecord, paper_id: str
    ) -> dict[str, Any]:
        return {
            "component": spec.name,
            "kind": spec.kind,
            "image": spec.image,
            "experiment": self.experiment,
            "paper_id": paper_id,
            "params": stage.params,
            "command": record.command,
            "exit_code": record.exit_code,
            "seconds": round(record.seconds, 3),
            "stderr_tail": record.stderr_tail,
            "stdout_tail": record.stdout_tail,
            "gpu_mib": record.gpu_mib,
            "stats": record.details,
            "version": record.version,
            "config_hash": record.config_hash,
            "input_hash": record.input_hash,
            "created": now_iso(),
        }

    # -- jobs -----------------------------------------------------------------

    def _run_job(
        self,
        spec: Component,
        stage: StagePlan,
        doc: dict[str, Any],
        sentences_path: Path,
        upstream: Mapping[str, Path | None],
        record: StageRecord,
        cache_dir: Path,
    ) -> tuple[StageRecord, Path | None]:
        return self.launch_job(
            record,
            spec,
            stage.params,
            doc,
            sentences_path,
            upstream,
            collect=lambda produced: self._collect(spec, stage, doc, record, cache_dir, produced),
        )

    def launch_job(
        self,
        record: StageRecord,
        spec: Component,
        params: dict[str, Any],
        doc: dict[str, Any],
        sentences_path: Path,
        upstream: Mapping[str, Path | None],
        collect: Callable[[Path], tuple[StageRecord, Path | None]] | None = None,
        network: bool = False,
    ) -> tuple[StageRecord, Path | None]:
        """Run one job container for one paper and fill ``record``.

        The container gets the layout of contract/README.md, section 6. It
        runs with ``--network none`` unless ``network`` is set, which only
        warm-up does. ``collect`` sees the file the container wrote, before
        the temporary directory goes; by default the file is validated and
        returned. A failed container is never collected.
        """
        paper_id = doc["paper_id"]
        name = f"kgp-{spec.name}-{paper_id}-{uuid.uuid4().hex[:6]}"
        code_dir = self.repo.resolve(spec.mounted_code)
        if not code_dir.is_dir():
            return self._failed(
                record, "crash", f"code directory {self.repo.rel(code_dir)} is missing"
            )
        with tempfile.TemporaryDirectory(prefix="kgp-job-", ignore_cleanup_errors=True) as tmp:
            upstream_dir, output_dir = Path(tmp) / "upstream", Path(tmp) / "out"
            upstream_dir.mkdir()
            output_dir.mkdir()
            for role in spec.reads:
                path = upstream.get(role)
                if path is not None:
                    shutil.copyfile(path, upstream_dir / f"{role}{UPSTREAM_SUFFIX}")
            mounts = [
                Mount(str(sentences_path), "/input/sentences.json"),
                Mount(str(self.schema_path), "/input/schema.json"),
                Mount(str(upstream_dir), "/input/upstream"),
                Mount(str(output_dir), "/output", "rw"),
                Mount(str(code_dir), "/work"),
            ]
            argv = job_command(
                spec.image,
                container_command(spec.script or "", params),
                mounts,
                volumes=spec.volumes,
                name=name,
                gpus=self.options.gpus,
                network=network,
                user=self.options.user,
            )
            record.command = argv
            with GpuSampler() as sampler:
                started = time.perf_counter()
                done, timed_out = self.docker.run(argv, self.options.job_timeout or None)
                record.seconds = time.perf_counter() - started
            record.gpu_mib = sampler.reading().as_json()
            if timed_out:
                self.docker.remove(name)
                limit = self.options.job_timeout
                return self._failed(
                    record,
                    "timeout",
                    f"the container hit the limit of {limit:.0f} s and was removed",
                )
            if done is None:  # pragma: no cover - Docker.run returns one or the other
                return self._failed(record, "crash", "docker run did not finish")
            record.exit_code = done.returncode
            record.stdout_tail, record.stderr_tail = tail(done.stdout), tail(done.stderr)
            if done.returncode != 0:
                outcome = "contract_error" if done.returncode == 2 else "crash"
                return self._failed(record, outcome, f"exit code {done.returncode}")
            produced = output_dir / ASSERTIONS_FILE
            if not produced.is_file():
                return self._failed(
                    record, "crash", "the container exited 0 but wrote no /output/assertions.jsonl"
                )
            if collect is not None:
                return collect(produced)
            rows = self._read_rows(produced, doc)
            if isinstance(rows, str):
                return self._failed(record, "contract_error", rows)
            record.status, record.exit_code, record.rows = OK, 0, len(rows)
            record.rows_by_type = kc.summarize(rows)
            return record, produced

    def _read_rows(self, produced: Path, doc: dict[str, Any]) -> list[Row] | str:
        """The rows of a file a container wrote: validated, or the problem."""
        try:
            return kc.read_assertions(
                str(produced), sentences=kc.sentence_index(doc), schema=self.schema
            )
        except PermissionError as error:
            return f"cannot read what the container wrote: {error}"
        except (kc.ContractError, OSError, ValueError) as error:
            return str(error)

    def _collect(
        self,
        spec: Component,
        stage: StagePlan,
        doc: dict[str, Any],
        record: StageRecord,
        cache_dir: Path,
        produced: Path,
    ) -> tuple[StageRecord, Path | None]:
        """Validate what the container wrote, then store it in the cache."""
        rows = self._read_rows(produced, doc)
        if isinstance(rows, str):
            return self._failed(record, "contract_error", rows)
        try:
            return self._store(
                cache_dir, record, rows, self._meta(spec, stage, record, doc["paper_id"]), produced
            )
        except OSError as error:
            return self._failed(record, "crash", f"cannot store the output: {error}")

    # -- services ---------------------------------------------------------------

    def _run_service(
        self,
        spec: Component,
        stage: StagePlan,
        doc: dict[str, Any],
        upstream: Mapping[str, Path | None],
        record: StageRecord,
        cache_dir: Path,
    ) -> tuple[StageRecord, Path | None]:
        runner = SERVICE_RUNNERS.get(spec.name)
        if runner is None:
            return self._failed(
                record, "service_error", f"no host code runs the service '{spec.name}'"
            )
        upstream_rows: dict[str, list[Row]] = {}
        for role in spec.reads:
            path = upstream.get(role)
            if path is None:
                continue
            try:
                upstream_rows[role] = kc.read_assertions(str(path))
            except (kc.ContractError, OSError, ValueError) as error:
                return self._failed(
                    record, "contract_error", f"upstream '{role}' cannot be read: {error}"
                )
        record.command = [spec.name, "POST", corenlp_base_url()]
        with GpuSampler() as sampler:
            started = time.perf_counter()
            try:
                rows, stats = runner(
                    self.repo, doc, upstream_rows, stage.params, self.schema, self.options
                )
            except (ServiceError, HarnessError, kc.ContractError, OSError, ValueError) as error:
                record.seconds = time.perf_counter() - started
                record.gpu_mib = sampler.reading().as_json()
                return self._failed(record, "service_error", str(error))
            record.seconds = time.perf_counter() - started
        record.gpu_mib = sampler.reading().as_json()
        record.details = dict(stats)
        try:
            return self._store(
                cache_dir, record, rows, self._meta(spec, stage, record, doc["paper_id"]), None
            )
        except (kc.ContractError, OSError) as error:
            return self._failed(record, "contract_error", f"the rows broke the contract: {error}")
