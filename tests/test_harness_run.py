"""``kgp run``: every stage of an experiment, cached, timed, with failures
recorded and the run going on (contract/README.md, sections 6 to 9)."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import kgp_contract as kc
import pytest
import responses
from conftest import (
    add_paper,
    crash,
    exit_zero_without_output,
    fixture_rows_for,
    write_rows,
)

from kgp.cli import main
from kgp.docker import Docker
from kgp.errors import HarnessError
from kgp.paths import Repo
from kgp.run import resolve_papers, run_experiment, sentence_table, type_mismatches
from kgp.stage import StageOptions
from kgp.tables import (
    ASSERTION_SCHEMA,
    ASSERTIONS,
    RUN_REPORT,
    SENTENCE_SCHEMA,
    SENTENCES,
    read_rows,
)

READY = "http://localhost:9000/ready"
ASK = "http://localhost:9000/"


def run(repo: Repo, name: str, docker: Docker, lines: list[str], papers=None, **options):
    return run_experiment(repo, name, papers, StageOptions(**options), docker, lines.append)


def report_of(repo: Repo, name: str = "s1") -> dict:
    return json.loads((repo.out_dir(name) / RUN_REPORT).read_text(encoding="utf-8"))


def records_of(repo: Repo, name: str = "s1") -> list[tuple[str, str, str]]:
    return [(r["stage"], r["status"], r["outcome"]) for r in report_of(repo, name)["records"]]


def test_a_clean_run_writes_the_stored_forms(fake_docker, docker, repo, lines):
    assert run(repo, "s1", docker, lines) == 0
    assert len(fake_docker.run_calls()) == 3
    out = repo.out_dir("s1")
    assert sorted(path.name for path in out.iterdir()) == [ASSERTIONS, RUN_REPORT, SENTENCES]

    rows = read_rows(out / ASSERTIONS)
    assert len(rows) == 7  # one coref, three entity and three relation rows
    assert {row["stack"] for row in rows} == {"s1"}
    assert {row["component"] for row in rows} == {"coreferee", "gliner-ner", "gliner-relex"}
    assert {row["paper_id"] for row in rows} == {"standin_00"}
    assert kc.validate_rows(rows, None, None, require_stack=True) == []
    assert (
        kc.validate_rows(rows, None, kc.load_schema(str(repo.path("schema", "scierc.json")))) == []
    )
    relation = next(
        row for row in rows if row["record_type"] == "relation" and row["score"] is not None
    )
    assert isinstance(relation["score"], float) and relation["subject_start"] == 52
    link = next(row for row in rows if row["record_type"] == "coref")
    assert link["score"] is None and link["object_sent_id"] == "standin_00-S0005"
    unlocated = next(
        row for row in rows if row["record_type"] == "relation" and row["predicate"] == ""
    )
    assert unlocated["subject_start"] is None and unlocated["object_start"] is None

    import pyarrow.parquet as pq

    fields = pq.read_schema(out / ASSERTIONS)
    assert list(fields.names) == list(kc.ROW_KEYS) == ASSERTION_SCHEMA.names
    assert (
        str(fields.field("score").type) == "double"
        and str(fields.field("subject_end").type) == "int64"
    )
    assert all(field.nullable for field in fields)
    assert lines[0].startswith("s1:")
    assert any("3 of 3 stage run(s) ok" in line for line in lines)


def test_the_sentence_table_says_what_is_in_scope(fake_docker, docker, repo, lines):
    run(repo, "s1", docker, lines)
    table = read_rows(repo.out_dir("s1") / SENTENCES)
    doc = kc.load_sentences(str(repo.sentences_path("standin_00")))
    assert [sentence["sent_id"] for sentence in table] == [s["sent_id"] for s in doc["sentences"]]
    assert [sentence["in_scope"] for sentence in table] == [
        s["sent_id"] in kc.scope_ids(doc) for s in doc["sentences"]
    ]
    assert sum(sentence["in_scope"] for sentence in table) == 6
    assert table[4] == {
        "paper_id": "standin_00",
        "sent_id": "standin_00-S0005",
        "section_id": "SEC1",
        "section_name": "Introduction",
        "kind": "prose",
        "in_scope": True,
        "n_entity": 3,
        "n_relation": 1,
        "n_coref": 0,
    }
    assert table[0]["n_entity"] == 0 and table[0]["kind"] == "title"
    assert list(SENTENCE_SCHEMA.names) == list(table[0])


def test_the_report_lists_each_stage_with_its_time_and_gpu(fake_docker, docker, repo, lines):
    run(repo, "s1", docker, lines)
    report = report_of(repo)
    assert report["experiment"] == "s1" and report["stages"] == [
        "coreferee",
        "gliner-ner",
        "gliner-relex",
    ]
    assert report["paper_ids"] == ["standin_00"]
    assert (report["n_records"], report["n_cached"], report["n_failed"], report["rows"]) == (
        3,
        0,
        0,
        7,
    )
    assert report["rows_by_stage"] == {"coreferee": 1, "gliner-ner": 3, "gliner-relex": 3}
    assert report["type_mismatches"]["total"] == 0
    assert report["gpus"] is False and report["no_cache"] is False
    coref = report["records"][0]
    assert coref["status"] == "ok" and coref["outcome"] is None and coref["cached"] is False
    assert coref["exit_code"] == 0 and coref["seconds"] >= 0 and coref["rows"] == 1
    assert coref["rows_by_type"] == {"entity": 0, "relation": 0, "coref": 1}
    assert set(coref["gpu_mib"]) == {"baseline_mib", "peak_mib", "delta_mib", "samples"}
    assert coref["command"][:3] == ["docker", "run", "--rm"]
    assert coref["cache_dir"].startswith("cache/coreferee/")
    assert coref["version"].startswith("aaaaaaaaaaaa-") and len(coref["config_hash"]) == 64


def test_the_evaluation_can_read_the_report(fake_docker, docker, repo, lines):
    decision = pytest.importorskip("kgp.evaluation.decision")
    reader = getattr(decision, "read_run_report", None)
    if reader is None:  # pragma: no cover - the evaluation moved on
        pytest.skip("kgp.evaluation.decision.read_run_report is gone")
    run(repo, "s1", docker, lines)
    seen = reader(repo.out_dir("s1") / RUN_REPORT)
    assert [(record.stage, record.paper_id) for record in seen.records] == [
        ("coreferee", "standin_00"),
        ("gliner-ner", "standin_00"),
        ("gliner-relex", "standin_00"),
    ]
    assert seen.passed and seen.reasons() == []
    fake_docker.behaviour["/work/rel.py"] = crash(2, "CONTRACT ERROR: row 3: subject_type 'Gadget'")
    assert run(repo, "s1", docker, lines, no_cache=True) == 1
    seen = reader(repo.out_dir("s1") / RUN_REPORT)
    assert not seen.passed
    assert len(seen.records) == 3  # the failure is the record itself, not a second one
    assert any("failed" in reason for reason in seen.reasons())


def test_no_nested_key_is_mistaken_for_a_record(fake_docker, docker, repo, lines):
    from kgp.report import RESERVED_KEYS, skeleton, uses_reserved_keys

    run(repo, "s1", docker, lines)
    report = report_of(repo)
    assert not [key for key in report if skeleton(key) in RESERVED_KEYS]
    for record in report["records"]:
        assert uses_reserved_keys(record["details"]) == []
        assert uses_reserved_keys(record["gpu_mib"]) == []
        assert uses_reserved_keys(record["rows_by_type"]) == []


@pytest.mark.parametrize(
    ("exit_code", "outcome"),
    [(1, "crash"), (139, "crash"), (125, "crash"), (2, "contract_error")],
)
def test_a_failing_container_is_recorded_and_the_run_goes_on(
    fake_docker, docker, repo, lines, exit_code, outcome
):
    add_paper(repo, "standin_01")
    fake_docker.behaviour["/work/rel.py"] = crash(exit_code)
    assert run(repo, "s1", docker, lines) == 1
    assert records_of(repo) == [
        ("coreferee", "ok", None),
        ("gliner-ner", "ok", None),
        ("gliner-relex", "failed", outcome),
        ("coreferee", "ok", None),
        ("gliner-ner", "ok", None),
        ("gliner-relex", "failed", outcome),
    ]
    failed = [record for record in report_of(repo)["records"] if record["status"] == "failed"]
    assert all(record["exit_code"] == exit_code for record in failed)
    assert all(record["error"] == f"exit code {exit_code}" for record in failed)
    assert all("torch exploded" in record["stderr_tail"] for record in failed)
    assert all(record["seconds"] >= 0 for record in failed)
    assert not list(repo.cache_root().glob("gliner-relex/*"))
    assert len(read_rows(repo.out_dir("s1") / ASSERTIONS)) == 8  # coref and ner rows of both papers
    assert any(line.startswith("FAIL gliner-relex standin_00: ") for line in lines)
    assert any("torch exploded" in line for line in lines)  # the stderr tail is printed


def test_a_missing_image_is_a_recorded_failure_not_a_crash(fake_docker, docker, repo, lines):
    fake_docker.images.pop("kgp/dygiepp:0.1.0")
    assert run(repo, "s3", docker, lines) == 1
    assert records_of(repo, "s3") == [("dygiepp", "failed", "image_missing")]
    assert fake_docker.run_calls() == []
    assert "not installed" in report_of(repo, "s3")["records"][0]["error"]
    assert read_rows(repo.out_dir("s3") / ASSERTIONS) == []


def test_a_container_that_writes_nothing_is_a_crash(fake_docker, docker, repo, lines):
    fake_docker.behaviour["/work/coref.py"] = exit_zero_without_output
    assert run(repo, "s1", docker, lines) == 1
    assert records_of(repo)[0] == ("coreferee", "failed", "crash")
    assert "wrote no /output/assertions.jsonl" in report_of(repo)["records"][0]["error"]


def test_rows_that_break_the_contract_are_a_contract_error(fake_docker, docker, repo, lines):
    bad = fixture_rows_for("standin_00", ("entity",), "gliner-ner")
    bad[0]["subject_type"] = "Gadget"
    fake_docker.behaviour["/work/ner.py"] = lambda mounts, out: (
        write_rows(out / "assertions.jsonl", bad) or subprocess.CompletedProcess(["docker"], 0)
    )
    assert run(repo, "s1", docker, lines) == 1
    record = report_of(repo)["records"][1]
    assert (record["status"], record["outcome"]) == ("failed", "contract_error")
    assert "Gadget" in record["error"] and record["exit_code"] == 0
    assert not list(repo.cache_root().glob("gliner-ner/*"))


def test_a_hanging_container_is_stopped_and_recorded(fake_docker, docker, repo, lines):
    def hang(mounts, output_dir):
        raise subprocess.TimeoutExpired(["docker", "run"], 1.0)

    fake_docker.behaviour["/work/coref.py"] = hang
    assert run(repo, "s1", docker, lines, job_timeout=1.0) == 1
    record = report_of(repo)["records"][0]
    assert (record["status"], record["outcome"]) == ("failed", "timeout")
    assert "limit of 1 s" in record["error"]
    assert len(fake_docker.removed) == 1 and fake_docker.removed[0].startswith(
        "kgp-coreferee-standin_00-"
    )


def test_one_component_filling_two_roles_runs_once_per_paper(fake_docker, docker, repo, lines):
    seen = {}

    def note_upstream(mounts, output_dir):
        seen["upstream"] = sorted(os.listdir(mounts["/input/upstream"]))
        return fake_docker.default("/work/extract.py", mounts, output_dir)

    fake_docker.behaviour["/work/extract.py"] = note_upstream
    assert run(repo, "s3", docker, lines) == 0
    assert len(fake_docker.run_calls()) == 1
    argv = fake_docker.run_calls()[0]
    assert argv[argv.index("python") + 1] == "/work/extract.py"
    assert seen["upstream"] == []  # it reads no role, so nothing is mounted for it
    rows = read_rows(repo.out_dir("s3") / ASSERTIONS)
    assert {row["component"] for row in rows} == {"dygiepp"}
    assert sorted(row["record_type"] for row in rows) == ["entity"] * 3 + ["relation"] * 3


def test_each_stage_gets_the_files_of_the_roles_it_reads(fake_docker, docker, repo, lines):
    seen = {}

    def note_upstream(mounts, output_dir):
        seen["rel"] = sorted(os.listdir(mounts["/input/upstream"]))
        seen["schema"] = Path(mounts["/input/schema.json"]).read_text(encoding="utf-8")[:20]
        return fake_docker.default("/work/rel.py", mounts, output_dir)

    def note_coref(mounts, output_dir):
        seen["coref"] = sorted(os.listdir(mounts["/input/upstream"]))
        return fake_docker.default("/work/coref.py", mounts, output_dir)

    fake_docker.behaviour["/work/rel.py"] = note_upstream
    fake_docker.behaviour["/work/coref.py"] = note_coref
    assert run(repo, "s1", docker, lines) == 0
    assert seen["coref"] == [] and seen["rel"] == ["coref.assertions.jsonl", "ner.assertions.jsonl"]
    assert '"schema_id"' in seen["schema"]


def test_a_service_stage_runs_on_the_host(fake_docker, docker, repo, lines):
    def callback(request):
        # one bare copula per sentence: dropped, so no row comes out of it
        triple = {
            "subject": "x",
            "subjectSpan": [0, 1],
            "relation": "is",
            "relationSpan": [0, 1],
            "object": "x",
            "objectSpan": [0, 1],
        }
        return 200, {}, json.dumps({"sentences": [{"index": 0, "tokens": [], "openie": [triple]}]})

    with responses.RequestsMock(assert_all_requests_are_fired=False) as mock:
        mock.get(READY, body="ready")
        mock.add_callback(responses.POST, ASK, callback=callback)
        assert run(repo, "s2", docker, lines) == 0
    assert records_of(repo, "s2") == [("gliner-ner", "ok", None), ("openie", "ok", None)]
    service = report_of(repo, "s2")["records"][1]
    assert service["kind"] == "service" and service["exit_code"] == 0 and service["rows"] == 0
    details = service["details"]
    assert details["sentences"] == 6 and details["rules"] == "stacks/openie/relation_rules.csv"
    assert (details["triples"], details["mapped"], details["unmapped"], details["dropped"]) == (
        6,
        0,
        0,
        6,
    )
    assert details["unmapped_phrases"] == []
    assert service["cache_dir"].startswith("cache/openie/") and service["version"].startswith(
        "cccccccccccc-"
    )
    assert len(fake_docker.run_calls()) == 1  # only the ner job went through Docker
    assert (repo.cache_root() / "openie").is_dir()
    assert kc.read_assertions(str(repo.path(service["cache_dir"], "assertions.jsonl"))) == []
    line = next(line for line in lines if line.startswith("  openie"))
    assert line.endswith("0 rows  (0 mapped, 0 unmapped, 6 dropped)")


def test_a_down_service_is_a_recorded_failure(fake_docker, docker, repo, lines, monkeypatch):
    from kgp import openie

    monkeypatch.setattr(openie, "RETRY_PAUSE", 0)
    with responses.RequestsMock(assert_all_requests_are_fired=False) as mock:
        mock.get(READY, body="loading", status=503)
        assert run(repo, "s2", docker, lines) == 1
    assert records_of(repo, "s2") == [
        ("gliner-ner", "ok", None),
        ("openie", "failed", "service_error"),
    ]
    assert "not ready" in report_of(repo, "s2")["records"][1]["error"]
    assert not list(repo.cache_root().glob("openie/*"))


def test_type_expectation_breaks_are_counted_not_dropped(fake_docker, docker, repo, lines):
    rows = fixture_rows_for("standin_00", ("relation",), "gliner-relex")
    evaluated = next(row for row in rows if row["predicate"] == "evaluate-for")
    evaluated["subject_type"] = (
        "Material"  # evaluate-for wants a Method or an OtherScientificTerm as subject
    )
    fake_docker.behaviour["/work/rel.py"] = lambda mounts, out: (
        write_rows(out / "assertions.jsonl", rows) or subprocess.CompletedProcess(["docker"], 0)
    )
    assert run(repo, "s1", docker, lines) == 0
    mismatches = report_of(repo)["type_mismatches"]
    assert mismatches["total"] == 1 and mismatches["by_relation"] == {"evaluate-for": 1}
    assert mismatches["examples"][0]["sent_id"] == "standin_00-S0007"
    assert len(read_rows(repo.out_dir("s1") / ASSERTIONS)) == 7
    assert any("break a label's expected types" in line for line in lines)


def test_type_mismatches_on_plain_rows():
    schema = kc.load_schema(str(Path(__file__).resolve().parents[1] / "schema" / "scierc.json"))
    rows = [
        kc.relation("p", "p-S0001", "t", "PE", "data", predicate="evaluate-for", raw_predicate="x"),
        kc.relation(
            "p",
            "p-S0002",
            "t",
            "PE",
            "data",
            predicate="evaluate-for",
            raw_predicate="x",
            subject_type="Material",
        ),
        kc.relation(
            "p",
            "p-S0003",
            "t",
            "m",
            "PE",
            predicate="feature-of",
            raw_predicate="x",
            subject_type="OtherScientificTerm",
        ),
        kc.relation(
            "p",
            "p-S0004",
            "t",
            "PE",
            "m",
            predicate="feature-of",
            raw_predicate="x",
            subject_type="Method",
        ),
        kc.relation("p", "p-S0005", "t", "PE", "m", predicate="", raw_predicate="has"),
        kc.entity("p", "p-S0006", "t", "PE", "Material"),
    ]
    found = type_mismatches(rows, schema)
    assert found["total"] == 2 and found["by_relation"] == {"evaluate-for": 1, "feature-of": 1}
    assert [example["sent_id"] for example in found["examples"]] == ["p-S0002", "p-S0004"]
    assert "subject_type 'Material'" in found["examples"][0]["problem"]


def test_papers_runs_a_subset(fake_docker, docker, repo, lines):
    add_paper(repo, "standin_01")
    assert run(repo, "s1", docker, lines, papers=["standin_01"]) == 0
    assert report_of(repo)["paper_ids"] == ["standin_01"]
    assert {row["paper_id"] for row in read_rows(repo.out_dir("s1") / ASSERTIONS)} == {"standin_01"}
    assert [record["paper_id"] for record in report_of(repo)["records"]] == ["standin_01"] * 3
    assert (
        run(repo, "s1", docker, lines) == 0
    )  # everyone again; the first paper is new to the cache
    assert len(fake_docker.run_calls()) == 6  # the first paper's stages ran now


def test_a_broken_paper_stops_the_run_before_any_container_starts(fake_docker, docker, repo, lines):
    repo.sentences_path("standin_00").write_text('{"paper_id": "standin_00"}', encoding="utf-8")
    with pytest.raises(HarnessError, match="not a usable paper"):
        run(repo, "s1", docker, lines)
    assert fake_docker.calls == []


def test_papers_that_are_not_parsed_are_refused(repo):
    with pytest.raises(HarnessError, match="no parsed paper for: nope"):
        resolve_papers(repo, ["nope"])
    repo.sentences_path("standin_00").unlink()
    with pytest.raises(HarnessError, match="no parsed papers"):
        resolve_papers(repo, None)


def test_sentence_table_counts_rows_per_sentence():
    doc = kc.new_document("p", "T", "p.pdf", "hand", "0")
    kc.add_section(doc, "A", "Abstract")
    first = kc.add_sentence(doc, "A", "abstract", "One abstract sentence is kept for the test.")
    second = kc.add_sentence(doc, "A", "heading", "Head")
    kc.add_sentence(doc, None, "prose", "A prose sentence with enough words sits right here.")
    rows = [
        kc.entity("p", first, "t", "One"),
        kc.relation("p", second, "t", "Head", "x", raw_predicate="is"),
    ]
    table = sentence_table({"p": doc}, rows)
    assert [(s["sent_id"], s["in_scope"], s["n_entity"], s["n_relation"]) for s in table] == [
        (first, True, 1, 0),
        (second, False, 0, 1),
        ("p-S0003", True, 0, 0),
    ]


def test_the_cli_exit_codes(fake_docker, docker, repo, capsys):
    assert main(["run", "--exp", "s9", "--root", str(repo.root)], docker=docker) == 2
    assert "no experiment file" in capsys.readouterr().err
    assert (
        main(["run", "--exp", "s1", "--root", str(repo.root), "--papers", "nope"], docker=docker)
        == 2
    )
    assert main(["run", "--exp", "s1", "--root", str(repo.root)], docker=docker) == 0
    assert main(["run", "--exp", "s1", "--root", str(repo.root), "--no-cache"], docker=docker) == 0
    assert main(["run", "--exp", "s1", "--root", str(repo.root), "--gpus"], docker=docker) == 0
    assert len(fake_docker.run_calls()) == 6  # --gpus is not part of the cache key: all cached
    assert (
        main(
            ["run", "--exp", "s1", "--root", str(repo.root), "--gpus", "--no-cache"], docker=docker
        )
        == 0
    )
    assert all("--gpus" in argv for argv in fake_docker.run_calls()[-3:])
    fake_docker.behaviour["/work/ner.py"] = crash(1)
    assert main(["run", "--exp", "s1", "--root", str(repo.root)], docker=docker) == 0  # cached
    failing = ["run", "--exp", "s1", "--root", str(repo.root), "--no-cache"]
    assert main(failing, docker=docker) == 1
    with pytest.raises(SystemExit) as stopped:  # argparse: --exp is required
        main(["run"], docker=docker)
    assert stopped.value.code == 2
