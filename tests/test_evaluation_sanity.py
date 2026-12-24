"""``kgp-eval sanity``: three questions asked of the RDF and of the table.

One scenario is written as ``triples.parquet`` and in several RDF shapes.
Every shape must give the same answers as the table. The answers were
counted by hand first: (a) 3 edges, (b) 2 pairs, (c) 3 paper-metric rows.
"""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import quote

import eval_fixtures as fx
import pytest

from kgp.evaluation import sanity
from kgp.evaluation.paths import Repo, load_experiment

NS = "https://kgp.local/e1/"
RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"

#: key, type
ENTITIES = [
    ("permutation entropy", "Concept"),
    ("sample entropy", "Concept"),
    ("svm", "Method"),
    ("lstm", "Method"),
    ("arima", "Method"),
    ("sunspot dataset", "Dataset"),
    ("lorenz dataset", "Dataset"),
    ("rmse", "Metric"),
    ("mase", "Metric"),
    ("forecasting", "Task"),
]
#: subject, predicate, object, papers, sentences
TRIPLES = [
    ("permutation entropy", "evaluated-on", "sunspot dataset", ["p1"], ["p1-S0002"]),
    ("permutation entropy", "applied-to", "lorenz dataset", ["p2"], ["p2-S0003"]),
    ("svm", "compared-with", "lstm", ["p1"], ["p1-S0004"]),
    ("lstm", "compared-with", "arima", ["p2"], ["p2-S0004"]),
    ("svm", "evaluated-on", "sunspot dataset", ["p2"], ["p2-S0005"]),
    ("svm", "measured-by", "rmse", ["p1"], ["p1-S0005"]),
    ("lstm", "measured-by", "mase", ["p2"], ["p2-S0006"]),
    ("permutation entropy", "compared-with", "sample entropy", ["p1"], ["p1-S0006"]),  # a Concept
    ("svm", "evaluated-on", "rmse", ["p2"], ["p2-S0007"]),  # to a Metric
    ("arima", "used-for", "forecasting", ["p3"], ["p3-S0001"]),  # not asked about
]
EXPECTED = {
    "a": {
        ("permutation entropy", "evaluated-on", "sunspot dataset"),
        ("permutation entropy", "applied-to", "lorenz dataset"),
        ("svm", "evaluated-on", "sunspot dataset"),
    },
    "b": {("svm", "lstm", "p1"), ("lstm", "arima", "p2")},
    "c": {("p1", "rmse"), ("p2", "mase"), ("p2", "rmse")},
}
EXCLUDED = {"a": 1, "b": 1}


def entity(key: str) -> str:
    return f"<{NS}e/{quote(key)}>"


def relation(label: str) -> str:
    return f"<{NS}r/{label}>"


SHAPES = ("reified", "sentence-literal", "sentence-iri", "nary", "paper-links")


def build(
    root: Path, shape: str = "reified", dataset: str = "Dataset", drop: str | None = None
) -> Path:
    """The scenario as a table and as a graph in the given RDF ``shape``:

    ``reified``          direct edges, ``rdf:type``, and an ``rdf:Statement``
                         per (edge, paper) with a paper IRI
    ``sentence-literal`` the same, with the sentence id as a literal
    ``sentence-iri``     no direct edges: ``rdf:Statement`` nodes with a
                         sentence IRI carry every edge
    ``nary``             no direct edges: edge nodes with ``ns:subject``,
                         ``ns:predicate`` and ``ns:object``; types as literals
    ``paper-links``      direct edges and types, but only papers proposing
                         entities: nothing says which paper an edge is from
    """
    root = Path(root)
    assert shape in SHAPES
    schema = json.loads(json.dumps(fx.SCHEMA))
    if dataset != "Dataset":
        schema["entities"][dataset] = schema["entities"].pop("Dataset")
        for definition in schema["relations"].values():
            definition["object"] = [
                dataset if x == "Dataset" else x for x in definition.get("object", [])
            ]
    fx.make_repo(root, ("e1",), schema=schema)
    kinds = {key: (dataset if kind == "Dataset" else kind) for key, kind in ENTITIES}
    fx.write_entities(root, "e1", list(kinds.items()))
    fx.write_triples(
        root,
        "e1",
        [
            {
                "subject_key": subject,
                "predicate": predicate,
                "object_key": obj,
                "subject_type": kinds[subject],
                "object_type": kinds[obj],
                "paper_ids": papers,
                "sent_ids": sentences,
            }
            for subject, predicate, obj, papers, sentences in TRIPLES
        ],
    )

    lines = [
        "@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .",
        f"@prefix ns: <{NS}> .",
    ]
    for key, kind in kinds.items():  # the graph says "Corpus" too when the label was renamed
        if shape == "nary":
            lines.append(f'{entity(key)} ns:entityType "{kind}" .')
        else:
            lines.append(f"{entity(key)} rdf:type <{NS}class/{kind}> .")
    direct = shape in ("reified", "sentence-literal", "paper-links")
    for index, (subject, predicate, obj, papers, sentences) in enumerate(TRIPLES):
        if drop == predicate:
            continue  # the export lost this edge
        if direct:
            lines.append(f"{entity(subject)} {relation(predicate)} {entity(obj)} .")
        for number, paper in enumerate(papers):
            if shape == "paper-links":
                lines.append(f"<{NS}paper/{paper}> {relation('proposes')} {entity(subject)} .")
                continue
            node = f"_:e{index}_{number}"
            if shape == "nary":
                lines.append(
                    f"{node} ns:subject {entity(subject)} ; ns:predicate {relation(predicate)} ; "
                    f"ns:object {entity(obj)} ; ns:paper <{NS}paper/{paper}> ."
                )
                continue
            provenance = {
                "reified": f"<{NS}paper/{paper}>",
                "sentence-literal": f'"{sentences[number]}"',
                "sentence-iri": f"<{NS}sent/{sentences[number]}>",
            }[shape]
            lines.append(
                f"{node} a rdf:Statement ; rdf:subject {entity(subject)} ; "
                f"rdf:predicate {relation(predicate)} ; rdf:object {entity(obj)} ; "
                f"ns:paper {provenance} ."
            )
    (root / "out" / "e1").mkdir(parents=True, exist_ok=True)
    (root / "out" / "e1" / "graph.ttl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root


def run_sanity(root: Path, capsys, *extra: str):
    done = fx.run_cli(["sanity", "--exp", "e1", *extra], root, capsys)
    return done


@pytest.mark.parametrize("shape", SHAPES[:4])
def test_sparql_and_pandas_agree_whatever_the_rdf_shape(tmp_path, capsys, shape):
    root = build(tmp_path, shape)
    repo = Repo(root)
    experiment = load_experiment(repo, "e1")
    result = sanity.run(repo, experiment, {})
    assert result["agree"] == {"a": True, "b": True, "c": True}
    for question, expected in EXPECTED.items():
        assert result["answers"][question]["sparql"] == expected
        assert result["answers"][question]["pandas"] == expected
    assert result["counts"] == {"a": (3, 3), "b": (2, 2), "c": (3, 3)}
    assert result["excluded"] == EXCLUDED
    done = run_sanity(root, capsys)
    assert done.code == 0, done.err
    text = (root / "out" / "e1" / "sanity.md").read_text()
    assert "agree on all three questions" in text
    assert (
        "The plan asks which datasets permutation entropy is applied to: "
        "lorenz dataset, sunspot dataset." in text
    )
    assert "| p2 | mase, rmse |" in text  # metrics reported, per paper
    assert "| sunspot dataset | permutation entropy (evaluated-on), svm (evaluated-on) |" in text
    assert "[" not in text.split("## (b)")[0].split("## (a)")[1]  # no Python list in a cell
    assert "| svm | lstm | p1 |" in text  # methods compared, with the paper
    assert "Left out, because one endpoint does not fit: 1 edge(s)" in text


def test_a_graph_that_lost_an_edge_disagrees_and_exits_1(tmp_path, capsys):
    root = build(tmp_path, "reified", drop="applied-to")
    done = run_sanity(root, capsys)
    assert done.code == 1
    assert "sanity check failed" in done.err and "(a) SPARQL 2 vs pandas 3" in done.err
    text = (root / "out" / "e1" / "sanity.md").read_text()
    assert "DISAGREE on question(s) (a)" in text
    assert "only pandas has 1, only SPARQL has 0" in text
    assert "Only pandas: (permutation entropy, applied-to, lorenz dataset)" in text


def test_paper_to_entity_links_alone_cannot_answer_the_provenance_questions(tmp_path, capsys):
    root = build(tmp_path, "paper-links")
    done = run_sanity(root, capsys)
    assert done.code == 1
    assert "(b) SPARQL 0 vs pandas 2" in done.err and "(c) SPARQL 0 vs pandas 3" in done.err
    text = (root / "out" / "e1" / "sanity.md").read_text()
    assert "The RDF side found no paper on any edge" in text
    # a graph is a set: the ten "proposes" lines collapse into six statements
    assert "3 paper node(s), 6 statement(s) touching a paper node, 0 reified statement(s)" in text


def test_a_renamed_label_stops_the_command_and_names_the_labels(tmp_path, capsys):
    root = build(tmp_path, "reified", dataset="Corpus")
    done = run_sanity(root, capsys)
    assert done.code == 4
    assert (
        "question role 'dataset' needs an entity label and 'Dataset' is not in this schema"
        in done.err
    )
    assert "Rename with --label dataset=<label>" in done.err
    assert "Corpus" in done.err  # the schema's labels are listed
    assert not (root / "out" / "e1" / "sanity.md").exists()  # nothing written


def test_a_renamed_label_is_a_flag_not_a_code_change(tmp_path, capsys):
    root = build(tmp_path, "reified", dataset="Corpus")
    done = run_sanity(root, capsys, "--label", "dataset=Corpus")
    assert done.code == 0, done.err
    text = (root / "out" / "e1" / "sanity.md").read_text()
    assert "dataset = Corpus (--label)" in text


def test_a_schema_may_carry_the_roles_itself(tmp_path, capsys):
    root = build(tmp_path, "nary", dataset="Corpus")
    path = root / "schema" / "schema_v1.json"
    schema = json.loads(path.read_text())
    schema["sanity"] = {"dataset": "Corpus"}
    fx.write_json(path, schema)
    done = run_sanity(root, capsys)
    assert done.code == 0, done.err
    assert "dataset = Corpus (schema)" in (root / "out" / "e1" / "sanity.md").read_text()


def test_bad_label_flags(tmp_path, capsys):
    root = build(tmp_path)
    done = run_sanity(root, capsys, "--label", "dataset")
    assert done.code == 4 and "role=label" in done.err
    done = run_sanity(root, capsys, "--label", "colour=Red")
    assert done.code == 4 and "unknown role" in done.err
    done = run_sanity(root, capsys, "--label", "method=Wizard")
    assert done.code == 4 and "'Wizard' is not in this schema" in done.err


def test_the_table_must_say_which_paper_a_triple_comes_from(tmp_path, capsys):
    root = build(tmp_path)
    fx.write_triples(
        root,
        "e1",
        [{"subject": s, "relation": p, "object": o} for s, p, o, _, _ in TRIPLES],
    )
    done = run_sanity(root, capsys)
    assert done.code == 4
    assert "no column says which paper a triple comes from" in done.err
    assert "looked for paper_ids, paper_id, papers, paper, sent_ids" in done.err
    assert "columns are subject, relation, object" in done.err


def test_sentence_ids_alone_give_the_paper(tmp_path, capsys):
    root = build(tmp_path, "sentence-iri")
    fx.write_triples(
        root,
        "e1",
        [
            {"subject_key": s, "predicate": p, "object_key": o, "sent_ids": sents}
            for s, p, o, _, sents in TRIPLES
        ],
    )
    done = run_sanity(root, capsys)
    assert done.code == 0, done.err  # the paper is read off the sentence ids


def test_the_questions_are_written_from_the_labels(tmp_path):
    labels = sanity.Labels(
        "Method", "Concept", "Dataset", "Metric", "evaluated-on", "applied-to", "compared-with", {}
    )
    queries = sanity.sparql_queries(labels)
    assert "'evaluated-on', 'applied-to'" in queries["a"]
    assert "'Method', 'Concept'" in queries["a"] and "'Dataset'" in queries["a"]
    assert "?pname = 'compared-with'" in queries["b"]
    assert "'Metric'" in queries["c"]
    assert "rdf:subject" in queries["b"] and "/paper/" in queries["b"]


def test_paper_from_a_provenance_value():
    out = sanity.paper_from_provenance
    assert out(f"{NS}paper/p1") == "p1"
    assert out(f"{NS}paper/2312.00964v3") == "2312.00964v3"
    assert out("p1-S0007") == "p1"
    assert out(f"{NS}sent/p1-S0007") == "p1"
    assert out(f"{RDF_TYPE}Statement") is None
    assert out(f"{NS}e/permutation%20entropy") is None
    assert sanity.local_name(f"{NS}e/permutation%20entropy") == "permutation entropy"
