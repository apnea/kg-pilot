"""``kgp-eval sanity``: three questions asked of the RDF and of the table.

One scenario is written as ``triples.parquet`` and in several RDF shapes.
Every shape the reader supports must give the same answers as the table. The
answers were counted by hand first: (a) 3 edges, (b) 2 pairs, (c) 3 paper and
metric rows.

Two tests guard the query plan, because a plan that worked on ten triples
took 105 seconds on the real graph of 8,043. One reads the plan back: a
branch exists only for an edge label or a class the graph really has, and
each branch starts from a bound predicate. The other is a time bound on a
synthetic graph of about 8,000 triples in the harness's shape.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from urllib.parse import quote

import eval_fixtures as fx
import pytest

from kgp.evaluation import sanity
from kgp.evaluation.paths import Repo, load_experiment

NS = "https://kgp.local/e1/"
#: A namespace nothing else in the test uses, for edges and classes that
#: are recognised by name alone.
OTHER = "https://example.org/vocab/"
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
LABELS = sanity.Labels(
    "Method", "Concept", "Dataset", "Metric", "evaluated-on", "applied-to", "compared-with", {}
)

SHAPES = ("reified", "sentence-literal", "sentence-iri", "flat", "paper-links", "untyped")
#: The shapes the reader supports; each must agree with the table.
AGREEING = ("reified", "sentence-literal", "sentence-iri", "flat")


def entity(key: str) -> str:
    return f"<{NS}e/{quote(key)}>"


def build(
    root: Path, shape: str = "reified", dataset: str = "Dataset", drop: str | None = None
) -> Path:
    """The scenario as a table and as a graph in the given RDF ``shape``:

    ``reified``          direct edges, ``rdf:type``, and an ``rdf:Statement``
                         per (edge, paper) with a paper IRI
    ``sentence-literal`` the same, with the sentence id as a literal
    ``sentence-iri``     no direct edges: ``rdf:Statement`` nodes with a
                         sentence IRI carry every edge
    ``flat``             edges and classes under another namespace, with no
                         ``r/`` or ``class/`` path: found by name alone
    ``paper-links``      direct edges and types, but only papers proposing
                         entities: nothing says which paper an edge is from
    ``untyped``          direct edges and statements, but no ``rdf:type``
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

    flat = shape == "flat"
    klass = (lambda kind: f"<{OTHER}{kind}>") if flat else (lambda kind: f"<{NS}class/{kind}>")
    verb = (lambda label: f"<{OTHER}{label}>") if flat else (lambda label: f"<{NS}r/{label}>")

    lines = [
        "@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .",
        f"@prefix ns: <{NS}> .",
    ]
    if shape != "untyped":
        # the graph says "Corpus" too when the label was renamed
        lines.extend(f"{entity(key)} rdf:type {klass(kind)} ." for key, kind in kinds.items())
    for index, (subject, predicate, obj, papers, sentences) in enumerate(TRIPLES):
        if drop == predicate:
            continue  # the export lost this edge
        if shape != "sentence-iri":
            lines.append(f"{entity(subject)} {verb(predicate)} {entity(obj)} .")
        for number, paper in enumerate(papers):
            if shape == "paper-links":
                lines.append(f"<{NS}paper/{paper}> {verb('proposes')} {entity(subject)} .")
                continue
            node = f"_:e{index}_{number}"
            provenance = {
                "reified": f"<{NS}paper/{paper}>",
                "sentence-literal": f'"{sentences[number]}"',
                "sentence-iri": f"<{NS}sent/{sentences[number]}>",
                "flat": f"<{NS}paper/{paper}>",
                "untyped": f"<{NS}paper/{paper}>",
            }[shape]
            lines.append(
                f"{node} a rdf:Statement ; rdf:subject {entity(subject)} ; "
                f"rdf:predicate {verb(predicate)} ; rdf:object {entity(obj)} ; "
                f"ns:paper {provenance} ."
            )
    (root / "out" / "e1").mkdir(parents=True, exist_ok=True)
    (root / "out" / "e1" / "graph.ttl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root


def run_sanity(root: Path, capsys, *extra: str):
    return fx.run_cli(["sanity", "--exp", "e1", *extra], root, capsys)


def the_plan(root: Path) -> sanity.Plan:
    """What the reader would ask of the graph under ``root``."""
    return sanity.plan(sanity.load_graph(root / "out" / "e1" / "graph.ttl"), LABELS)


#: A branch starts with a subject variable and a predicate that is not one.
BRANCH_START = re.compile(r"\{ \?\w+ (?!\?)\S+ ")


def branches(query: str) -> list[str]:
    """The UNION branches of a planned query, without header or brackets."""
    body = query.split("WHERE { ", 1)[1].rsplit(" }", 1)[0]
    return body.split(" UNION ")


@pytest.mark.parametrize("shape", AGREEING)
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
    hint = (
        "The RDF graph has no rdf:Statement node, so nothing says which paper an edge comes from."
    )
    assert text.count(hint) == 2  # once under (b), once under (c)
    # a graph is a set: the ten "proposes" lines collapse into six statements
    assert "3 paper node(s), 6 statement(s) touching a paper node, 0 reified statement(s)" in text


def test_an_untyped_graph_fails_loudly(tmp_path, capsys):
    """Without ``rdf:type`` the reader can type nothing, so all three answers
    are empty on the RDF side and the command says why, with exit 1."""
    root = build(tmp_path, "untyped")
    done = run_sanity(root, capsys)
    assert done.code == 1
    for question in "abc":
        assert f"({question}) SPARQL 0 vs pandas {len(EXPECTED[question])}" in done.err
    text = (root / "out" / "e1" / "sanity.md").read_text()
    assert text.count("The plan wrote no SPARQL branch for this question") == 3
    made = the_plan(root)
    assert made.queries == {"a": None, "b": None, "c": None}
    assert [note.split(":")[0] for note in made.notes] == [
        "(a) has no SPARQL branch",
        "(b) has no SPARQL branch",
        "(c) has no SPARQL branch",
    ]


def test_the_plan_has_a_branch_only_for_what_the_graph_holds(tmp_path):
    """Read back: no UNION over an optional shape. Each branch stands for an
    edge label or a class the graph really has, and starts from a bound
    predicate, so rdflib evaluates the rest of it by index."""
    made = the_plan(build(tmp_path))  # every edge and class is there
    assert (made.branches("a"), made.branches("b"), made.branches("c")) == (2, 1, 2)
    for query in made.queries.values():
        assert query is not None
        assert "REPLACE(" not in query and "LCASE(" not in query  # no test on a name
        assert all(BRANCH_START.match(branch) for branch in branches(query)), query
    # (a): the evaluated-on and the applied-to edges, stated directly
    assert {part for part in re.findall(r"<[^>]*r/([a-z-]+)>", made.queries["a"])} == {
        "evaluated-on",
        "applied-to",
    }
    assert "?a <" in made.queries["a"] and "rdf:predicate" not in made.queries["a"]
    # (b): the statements of compared-with edges; (c): a metric at either end of an edge
    assert made.queries["b"].startswith(
        sanity._PREFIX + "SELECT DISTINCT ?a ?b ?prov WHERE { { ?st rdf:predicate <"
    )
    assert "<https://kgp.local/e1/r/compared-with>" in made.queries["b"]
    assert made.queries["c"].count("?m rdf:type <https://kgp.local/e1/class/Metric> .") == 2
    assert made.notes == ()


def test_the_plan_drops_what_the_graph_lacks(tmp_path):
    # no applied-to edge at all: one branch, and no UNION
    made = the_plan(build(tmp_path, drop="applied-to"))
    assert made.branches("a") == 1 and "applied-to" not in made.queries["a"]
    # edges only as statements: (a) reads them there
    made = the_plan(build(tmp_path, "sentence-iri"))
    assert made.branches("a") == 2 and "?a <" not in made.queries["a"]
    assert made.queries["a"].count("rdf:predicate") == 2
    # no statements: (b) and (c) have nothing to ask
    made = the_plan(build(tmp_path, "paper-links"))
    assert made.queries["b"] is None and made.queries["c"] is None
    assert made.notes == (
        "The graph has no rdf:Statement node, so nothing says which paper an edge "
        "comes from: (b) and (c) have no SPARQL branch.",
    )
    # a renamed class the graph does not use
    root = build(tmp_path)
    path = root / "out" / "e1" / "graph.ttl"
    path.write_text(path.read_text().replace("class/Dataset", "class/Corpus"), encoding="utf-8")
    made = sanity.plan(sanity.load_graph(path), LABELS)
    assert made.queries["a"] is None and "(a) has no SPARQL branch" in made.notes[0]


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
    root = build(tmp_path, "sentence-iri", dataset="Corpus")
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


def test_paper_from_a_provenance_value():
    out = sanity.paper_from_provenance
    assert out(f"{NS}paper/p1") == "p1"
    assert out(f"{NS}paper/2312.00964v3") == "2312.00964v3"
    assert out("p1-S0007") == "p1"
    assert out(f"{NS}sent/p1-S0007") == "p1"
    assert out(f"{RDF_TYPE}Statement") is None
    assert out(f"{NS}e/permutation%20entropy") is None
    assert sanity.local_name(f"{NS}e/permutation%20entropy") == "permutation entropy"


# ------------------------------------------------------- the size of the real graph

#: Seconds allowed for the three questions on a graph of about 8,000 triples,
#: everything included: reading the two tables, parsing the Turtle, planning,
#: the queries and the comparison. Measured on this very graph: the reader
#: takes 0.3 seconds; the plan it replaces took 111 seconds (105 on the real
#: graph of 8,043 triples, where one optional branch cost 31 seconds per
#: question). So the bound fails that plan five times over and leaves this one
#: a factor of sixty, the margin a machine shared with other work needs.
TIME_BOUND_SECONDS = 20.0

BIG_ENTITIES, BIG_EDGES, BIG_SENTENCES = 500, 350, 630
#: Entities that are only the object of a filler edge, so that every one of the
#: 350 edges is a distinct triple (a graph is a set).
BIG_FILLERS = BIG_EDGES - 45


def big(
    root: Path, entities: int = BIG_ENTITIES, edges: int = BIG_EDGES, sentences: int = BIG_SENTENCES
) -> Path:
    """The harness's shape at the size of the real s3 export (8,043 triples):
    ``entities`` with a type, a display form and a row count; ``sentences``
    with a type, a paper, a text and a section; ``edges`` stated directly and
    each reified with eight triples (type, subject, predicate, object, paper,
    sentence, component, score). As in that export, a few of the edges are
    what the questions ask about and most are not."""
    root = Path(root)
    fx.make_repo(root, ("e1",))
    kinds = ["Method", "Concept", "Dataset", "Metric", "Task", "Parameter", "Software", "Domain"]
    keys = [f"entity {index:04d}" for index in range(entities)]
    types = {key: kinds[index % len(kinds)] for index, key in enumerate(keys)}
    by_type = {kind: [key for key in keys if types[key] == kind] for kind in kinds}
    methods, concepts, datasets, metrics = (
        by_type["Method"],
        by_type["Concept"],
        by_type["Dataset"],
        by_type["Metric"],
    )
    triples: list[tuple[str, str, str]] = []
    for index in range(edges):
        subject, predicate, obj = methods[index % len(methods)], "used-for", f"filler {index:04d}"
        if index < 9:  # evaluated-on, from a method or a concept to a dataset
            subject = (methods + concepts)[index % len(methods + concepts)]
            predicate, obj = "evaluated-on", datasets[index % len(datasets)]
        elif index < 33:  # compared-with, between methods
            predicate, obj = "compared-with", methods[(index * 7) % len(methods)]
        elif index < 45:  # measured-by
            predicate, obj = "measured-by", metrics[index % len(metrics)]
        triples.append((subject, predicate, obj))
    types.update({f"filler {index:04d}": "Task" for index in range(45, edges)})
    keys = list(types)

    def iri(*parts: str) -> str:
        return "<" + NS + "/".join(quote(part, safe="") for part in parts) + ">"

    def paper_of(index: int) -> str:
        return f"p{1 + index % 2}"

    fx.write_entities(root, "e1", list(types.items()))
    fx.write_triples(
        root,
        "e1",
        [
            {
                "subject_key": subject,
                "predicate": predicate,
                "object_key": obj,
                "subject_type": types[subject],
                "object_type": types[obj],
                "paper_ids": [paper_of(index)],
                "sent_ids": [f"{paper_of(index)}-S{index:04d}"],
            }
            for index, (subject, predicate, obj) in enumerate(triples)
        ],
    )
    lines = [
        "@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .",
        f"@prefix ns: <{NS}> .",
    ]
    for key in keys:
        lines.append(
            f'{iri("e", key)} rdf:type {iri("class", types[key])} ; {iri("attr/display")} "{key}" .'
        )
        lines.append(f"{iri('e', key)} {iri('attr/rows')} 3 .")
    for paper in ("p1", "p2"):
        lines.append(
            f"{iri('paper', paper)} rdf:type {iri('class', 'Paper')} ; "
            f'{iri("attr/title")} "{paper}" .'
        )
    for index in range(sentences):
        lines.append(
            f"{iri('s', f'{paper_of(index)}-S{index:04d}')} rdf:type {iri('class', 'Sentence')} ; "
            f"{iri('source/paper')} {iri('paper', paper_of(index))} ; "
            f'{iri("attr/text")} "sentence {index}" ; {iri("attr/section")} "Introduction" .'
        )
    for index, (subject, predicate, obj) in enumerate(triples):
        paper = paper_of(index)
        lines.append(f"{iri('e', subject)} {iri('r', predicate)} {iri('e', obj)} .")
        lines.append(
            f"{iri('st', f'{index:08x}')} rdf:type rdf:Statement ; "
            f"rdf:subject {iri('e', subject)} ; rdf:predicate {iri('r', predicate)} ; "
            f"rdf:object {iri('e', obj)} ; {iri('source/paper')} {iri('paper', paper)} ; "
            f"{iri('source/sentence')} {iri('s', f'{paper}-S{index:04d}')} ; "
            f'{iri("source/component")} "rel" ; {iri("source/score")} 0.8 .'
        )
    (root / "out" / "e1").mkdir(parents=True, exist_ok=True)
    (root / "out" / "e1" / "graph.ttl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root


def test_the_synthetic_graph_has_the_size_of_the_real_one(tmp_path):
    """The time bound below is meant for about 8,000 triples; check the count
    so the bound cannot drift away from what it guards."""
    graph = sanity.load_graph(big(tmp_path) / "out" / "e1" / "graph.ttl")
    assert 7_900 <= len(graph) <= 8_200
    assert len(set(graph.subjects(sanity.RDF.type, sanity.RDF.Statement))) == BIG_EDGES


def test_three_questions_on_eight_thousand_triples_run_inside_the_bound(tmp_path):
    root = big(tmp_path)
    repo = Repo(root)
    experiment = load_experiment(repo, "e1")
    started = time.perf_counter()
    result = sanity.run(repo, experiment, {})
    elapsed = time.perf_counter() - started
    assert result["agree"] == {"a": True, "b": True, "c": True}  # still the right answers
    assert (
        result["counts"]["a"][0] > 0
        and result["counts"]["b"][0] > 0
        and result["counts"]["c"][0] > 0
    )
    assert elapsed < TIME_BOUND_SECONDS, f"{elapsed:.1f} s on {result['rdf']['triples']} triples"
