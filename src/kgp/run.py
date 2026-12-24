"""``kgp run``: every stage of an experiment for every parsed paper
(contract/README.md, sections 6, 7 and 8), then the stored forms.

For each paper the stages run in order (``coref``, ``ner``, ``rel``), and
each one gets the outputs of the roles it reads. A failed stage is recorded
and the run goes on: the stages after it run with whatever upstream files
exist. Nothing is stored for a failure, so the next run tries it again.

At the end the run writes ``out/<exp>/assertions.parquet`` with ``stack``
filled on every row, ``out/<exp>/sentences.parquet`` with what
``kgp_contract.scope_ids`` keeps per sentence, and ``out/<exp>/run_report.json``.
The exit code is 1 when anything failed.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import kgp_contract as kc

from kgp.cache import now_iso, write_json
from kgp.docker import Docker
from kgp.errors import HarnessError
from kgp.experiments import Experiment, load_experiment
from kgp.paths import Repo
from kgp.registry import COMPONENTS
from kgp.report import StageRecord
from kgp.stage import StageOptions, StageRunner
from kgp.tables import (
    ASSERTION_SCHEMA,
    ASSERTIONS,
    RUN_REPORT,
    SENTENCE_SCHEMA,
    SENTENCES,
    write_table,
)

Row = dict[str, Any]
MAX_MISMATCH_EXAMPLES = 20


def resolve_papers(repo: Repo, papers: Sequence[str] | None) -> list[str]:
    """The papers to run: those named, or every parsed paper."""
    if papers:
        missing = [paper_id for paper_id in papers if not repo.sentences_path(paper_id).is_file()]
        if missing:
            raise HarnessError(
                f"no parsed paper for: {', '.join(missing)}; parse it with: kgp parse"
            )
        return list(papers)
    paper_ids = repo.parsed_paper_ids()
    if not paper_ids:
        raise HarnessError(f"no parsed papers in {repo.rel(repo.path('text'))}; run: kgp parse")
    return paper_ids


def load_docs(repo: Repo, paper_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
    """The parsed papers of the run. One that breaks the contract stops the
    run before any container starts."""
    docs: dict[str, dict[str, Any]] = {}
    for paper_id in paper_ids:
        path = repo.sentences_path(paper_id)
        try:
            docs[paper_id] = kc.load_sentences(str(path))
        except (kc.ContractError, OSError, ValueError) as error:
            raise HarnessError(f"{repo.rel(path)} is not a usable paper: {error}") from error
    return docs


def type_mismatches(rows: Sequence[Row], schema: kc.Schema) -> dict[str, Any]:
    """Relation rows whose endpoint types break what the schema expects of
    their label (contract/README.md, section 3). They are counted, not
    dropped."""
    by_relation: Counter[str] = Counter()
    examples: list[dict[str, str]] = []
    for row in rows:
        if row["record_type"] != "relation" or not row["predicate"]:
            continue
        definition = schema.relations.get(row["predicate"])
        if definition is None:
            continue
        broken = [
            f"{side}_type {row[f'{side}_type']!r}, expected one of {', '.join(definition[side])}"
            for side in ("subject", "object")
            if definition.get(side)
            and row[f"{side}_type"]
            and row[f"{side}_type"] not in definition[side]
        ]
        if not broken:
            continue
        by_relation[row["predicate"]] += 1
        if len(examples) < MAX_MISMATCH_EXAMPLES:
            examples.append(
                {
                    "sent_id": row["sent_id"],
                    "triple": f"{row['subject']} | {row['predicate']} | {row['object']}",
                    "problem": "; ".join(broken),
                }
            )
    return {
        "total": sum(by_relation.values()),
        "by_relation": dict(sorted(by_relation.items())),
        "examples": examples,
    }


def sentence_table(docs: dict[str, dict[str, Any]], rows: Sequence[Row]) -> list[dict[str, Any]]:
    """One row per sentence of every paper: its section, whether
    ``kgp_contract.scope_ids`` keeps it, and how many rows it got."""
    counts = Counter((row["sent_id"], row["record_type"]) for row in rows)
    table: list[dict[str, Any]] = []
    for paper_id, doc in docs.items():
        scope = set(kc.scope_ids(doc))
        sections = {section["section_id"]: section.get("name") for section in doc["sections"]}
        for sentence in doc["sentences"]:
            sent_id = sentence["sent_id"]
            table.append(
                {
                    "paper_id": paper_id,
                    "sent_id": sent_id,
                    "section_id": sentence["section_id"],
                    "section_name": sections.get(sentence["section_id"]),
                    "kind": sentence["kind"],
                    "in_scope": sent_id in scope,
                    "n_entity": counts[(sent_id, "entity")],
                    "n_relation": counts[(sent_id, "relation")],
                    "n_coref": counts[(sent_id, "coref")],
                }
            )
    return table


def stamped_rows(
    docs: dict[str, dict[str, Any]],
    schema: kc.Schema,
    stack: str,
    outputs: dict[tuple[str, str], Path | None],
    stages: Sequence[str],
) -> list[Row]:
    """Every stored row of the run, ``stack`` filled and validated again."""
    rows: list[Row] = []
    for paper_id, doc in docs.items():
        index = kc.sentence_index(doc)
        for component in stages:
            path = outputs.get((component, paper_id))
            if path is None:
                continue
            for row in kc.read_assertions(str(path), sentences=index, schema=schema):
                row["stack"] = stack
                rows.append(row)
    problems = kc.validate_rows(rows, schema=schema, require_stack=True)
    if problems:
        raise HarnessError(f"stored rows do not pass the contract: {'; '.join(problems[:5])}")
    return rows


def run_report(
    experiment: Experiment,
    paper_ids: Sequence[str],
    options: StageOptions,
    started: str,
    seconds: float,
    records: Sequence[StageRecord],
    rows: Sequence[Row],
    schema: kc.Schema,
) -> dict[str, Any]:
    """``run_report.json``. Its top level holds no key that the evaluation's
    reader takes for a record (``kgp.report.RESERVED_KEYS``); the records are
    the list under ``records``."""
    return {
        "experiment": experiment.name,
        "title": experiment.title,
        "schema": str(experiment.schema),
        "aliases": str(experiment.aliases) if experiment.aliases else None,
        "stages": [stage.component for stage in experiment.stages()],
        "gpus": options.gpus,
        "no_cache": options.no_cache,
        "started": started,
        "finished": now_iso(),
        "duration_s": round(seconds, 3),
        "paper_ids": list(paper_ids),
        "n_records": len(records),
        "n_cached": sum(1 for record in records if record.cached),
        "n_failed": sum(1 for record in records if record.failed),
        "rows": len(rows),
        "rows_by_stage": dict(sorted(Counter(row["component"] for row in rows).items())),
        "type_mismatches": type_mismatches(rows, schema),
        "records": [record.to_json() for record in records],
    }


def run_experiment(
    repo: Repo,
    name: str,
    papers: Sequence[str] | None,
    options: StageOptions | None = None,
    docker: Docker | None = None,
    log: Callable[[str], None] = print,
) -> int:
    """Run one experiment. Returns the exit code: 0 when every stage of
    every paper succeeded or was cached, 1 otherwise."""
    repo.require()
    experiment = load_experiment(repo, name)
    if experiment.unknown_keys:
        log(
            f"warning: {repo.rel(experiment.source)} has keys the harness ignores: "
            + ", ".join(experiment.unknown_keys)
        )
    stages = experiment.stages()
    paper_ids = resolve_papers(repo, papers)
    docs = load_docs(repo, paper_ids)
    options = options or StageOptions()
    runner = StageRunner(repo, experiment.schema, name, docker, options, log)
    components = [stage.component for stage in stages]

    log(
        f"{name}: {len(stages)} stage(s) on {len(paper_ids)} paper(s); "
        f"GPU {'on' if options.gpus else 'off'}; cache {'ignored' if options.no_cache else 'on'}"
    )
    started, clock = now_iso(), time.perf_counter()
    records: list[StageRecord] = []
    outputs: dict[tuple[str, str], Path | None] = {}
    for paper_id in paper_ids:
        for stage in stages:
            upstream: dict[str, Path | None] = {}
            for role in COMPONENTS[stage.component].reads:
                filling = experiment.stage_filling(role)
                upstream[role] = (
                    outputs.get((filling.component, paper_id)) if filling is not None else None
                )
            record, path = runner.run(paper_id, docs[paper_id], stage, upstream)
            outputs[(stage.component, paper_id)] = path
            records.append(record)
            log("  " + record.one_line())

    rows = stamped_rows(docs, runner.schema, name, outputs, components)
    sentences = sentence_table(docs, rows)
    out = repo.out_dir(name)
    written = write_table(out / ASSERTIONS, rows, ASSERTION_SCHEMA)
    write_table(out / SENTENCES, sentences, SENTENCE_SCHEMA)
    report = run_report(
        experiment,
        paper_ids,
        options,
        started,
        time.perf_counter() - clock,
        records,
        rows,
        runner.schema,
    )
    write_json(out / RUN_REPORT, report)

    scope = sum(1 for sentence in sentences if sentence["in_scope"])
    log(
        f"  {written} rows in {repo.rel(out / ASSERTIONS)}; "
        f"{scope} in-scope sentence(s) of {len(sentences)} in {repo.rel(out / SENTENCES)}"
    )
    log(f"  report: {repo.rel(out / RUN_REPORT)}")
    mismatches = report["type_mismatches"]
    if mismatches["total"]:
        log(
            f"  {mismatches['total']} relation row(s) break a label's expected types: "
            + ", ".join(f"{label} {count}" for label, count in mismatches["by_relation"].items())
        )
    failed = [record for record in records if record.failed]
    for record in failed:
        log(f"FAIL {record.stage} {record.paper_id}: {record.outcome}: {record.error}")
        if record.stderr_tail:
            log("  stderr tail:\n    " + record.stderr_tail.replace("\n", "\n    "))
    log(
        f"{name}: {len(records) - len(failed)} of {len(records)} stage run(s) ok "
        f"({sum(1 for record in records if record.cached)} cached), {len(failed)} failed"
    )
    return 1 if failed else 0
