"""The cleanup and the graph files (contract/README.md, section 9): canonical
entities, canonical triples, GraphML and RDF."""

from __future__ import annotations

import hashlib
from pathlib import Path

import kgp_contract as kc
import networkx as nx
import pytest
import rdflib
from conftest import FIXTURES, fixture_rows

from kgp.canonical import (
    build_entities,
    build_triples,
    edge_label,
    group_relations,
    raw_slug,
    sentence_texts,
)
from kgp.cli import main
from kgp.errors import HarnessError
from kgp.graph import build_graph, build_multigraph, build_rdf, iri, rdf_namespace
from kgp.paths import Repo
from kgp.tables import (
    ASSERTION_SCHEMA,
    ASSERTIONS,
    ENTITIES,
    GRAPHML,
    TRIPLES,
    TURTLE,
    read_rows,
    write_table,
)

PAPER = "standin_00"
OTHER = "standin_01"
#: ``pe`` and ``perm entropy`` map to ``permutation entropy``, ``logistic map``
#: to ``logistic maps`` (the contract's own fixture).
ALIASES = kc.AliasTable.from_csv(str(FIXTURES / "aliases.csv"))


def paper_rows(paper_id: str = PAPER) -> list[dict]:
    rows = []
    for row in fixture_rows():
        row = dict(row, stack="s1", paper_id=paper_id)
        row["sent_id"] = row["sent_id"].replace(PAPER, paper_id)
        row["object_sent_id"] = row["object_sent_id"].replace(PAPER, paper_id)
        rows.append(row)
    return rows


def relation(subject, obj, predicate, raw, number: int = 6, **fields):
    sent_id = f"{PAPER}-S{number:04d}"
    return kc.relation(PAPER, sent_id, "t", subject, obj, predicate, raw, **fields)


def docs() -> dict[str, dict]:
    doc = kc.load_sentences(str(FIXTURES / "standin_00.sentences.json"))
    second = dict(doc, paper_id=OTHER)
    second["sentences"] = [
        dict(sentence, sent_id=sentence["sent_id"].replace(PAPER, OTHER))
        for sentence in doc["sentences"]
    ]
    return {PAPER: doc, OTHER: second}


def test_entity_keys_follow_the_alias_table():
    rows = [*paper_rows(), kc.entity(PAPER, f"{PAPER}-S0003", "gliner-ner", "PE", "Method")]
    table, by_key, keyless = build_entities(rows, ALIASES)
    assert keyless == 0
    entity = by_key["permutation entropy"]  # "PE" and "permutation entropy" are one entity
    assert entity["type"] == "OtherScientificTerm"  # two typed rows say OST, one says Method
    assert entity["display"] == "permutation entropy"  # what the alias table lists
    assert entity["n_rows"] == 4 and entity["paper_ids"] == [PAPER]
    assert entity["components"] == ["example", "gliner-ner"]
    assert set(entity["surfaces"]) == {"permutation entropy", "PE"}
    assert (
        by_key["logistic maps"]["display"] == "logistic maps"
    )  # alias: logistic map -> logistic maps
    assert by_key["embedding dimension"]["type"] == "OtherScientificTerm"
    assert table[0]["n_rows"] >= table[-1]["n_rows"]  # sorted by support
    assert "it" not in by_key  # "It" was resolved to "permutation entropy"


def test_display_falls_back_to_the_most_frequent_surface_and_ties_go_to_the_first():
    rows = [
        kc.entity("p", "p-S1", "t", "Forecast Error", "Metric"),
        kc.entity("p", "p-S2", "t", "forecast error", "Metric"),
        kc.entity("p", "p-S3", "t", "forecast error", "Metric"),
        kc.entity("p", "p-S4", "t", "Sunspots", "Dataset"),
        kc.entity("p", "p-S5", "t", "SUNSPOTS", "Task"),  # a tie: the first type seen wins
    ]
    _, by_key, _ = build_entities(rows, kc.AliasTable())
    assert by_key["forecast error"]["display"] == "forecast error"
    assert by_key["sunspots"]["type"] == "Dataset" and by_key["sunspots"]["display"] == "Sunspots"
    assert by_key["forecast error"]["surfaces"][0] == "forecast error"


def test_generic_mentions_are_dropped_and_counted():
    rows = [
        kc.entity("p", "p-S1", "t", "they", "OtherScientificTerm"),
        kc.entity("p", "p-S1", "t", "n", "OtherScientificTerm"),
        kc.entity("p", "p-S1", "t", "3", "Metric"),
        kc.entity("p", "p-S1", "t", "permutation entropy", "OtherScientificTerm"),
    ]
    table, _by_key, keyless = build_entities(rows, kc.AliasTable())
    assert [entity["key"] for entity in table] == ["permutation entropy"]
    assert keyless == 3  # pronoun, single character and bare number: dropped


def test_coref_rows_add_no_entity_and_keyless_mentions_are_counted():
    rows = [
        kc.coref("p", "p-S1", "t", "It", "a peculiar antecedent", "p-S0"),
        kc.relation("p", "p-S2", "t", "xa", "=", "", "equals"),
        kc.relation("p", "p-S3", "t", "=", "yb", "", "equals"),
    ]
    table, _by_key, keyless = build_entities(rows, kc.AliasTable())
    assert {entity["key"] for entity in table} == {"xa", "yb"}  # "=" has no key
    assert keyless == 2
    groups, keyless_rows = group_relations(rows, kc.AliasTable())
    assert groups == {} and keyless_rows == 2  # a side without a key drops the row


def test_edge_labels():
    assert edge_label({"predicate": "used-for", "raw_predicate": "anything"}) == "used-for"
    assert (
        edge_label({"predicate": "", "raw_predicate": "was evaluated on"}) == "raw/was-evaluated-on"
    )
    assert edge_label({"predicate": "", "raw_predicate": "dropped by"}) == "raw/dropped-by"
    assert raw_slug("was evaluated on") == "was-evaluated-on"
    nothing = raw_slug("–")  # nothing to slug: a digest stands in
    assert len(nothing) == 9 and nothing.startswith("x")
    assert edge_label({"predicate": "", "raw_predicate": "–"}) == "raw/" + nothing
    whole = kc.slugify(" ".join(["word"] * 40))
    long = raw_slug(" ".join(["word"] * 40))
    digest = hashlib.sha1(whole.encode(), usedforsecurity=False).hexdigest()[:6]
    assert len(long) == 72 + 1 + 6 and long == whole[:72] + "-" + digest


def test_triples_are_distinct_and_carry_their_provenance():
    rows = [*paper_rows(), *paper_rows(OTHER)]
    rows.append(
        relation(
            "PE",
            "sunspot counts",
            "used-for",
            "was applied to",
            7,
            object_type="Material",
            score=0.7,
        )
    )
    rows.append(
        kc.coref(PAPER, f"{PAPER}-S0008", "coreferee", "the delay", "delay", f"{PAPER}-S0005")
    )
    texts = sentence_texts(docs())
    _, by_key, _ = build_entities(rows, ALIASES)
    groups, keyless = group_relations(rows, ALIASES)
    assert keyless == 0
    triples = build_triples(groups, by_key, texts)
    keyed = {(t["subject_key"], t["predicate"], t["object_key"]): t for t in triples}
    assert set(keyed) == {
        ("embedding dimension", "feature-of", "permutation entropy"),
        ("permutation entropy", "evaluate-for", "logistic maps"),
        ("permutation entropy", "used-for", "sunspot counts"),
        ("forecast error", "raw/dropped-by", "eight percent"),
    }
    evaluated = keyed[("permutation entropy", "evaluate-for", "logistic maps")]
    assert evaluated["n_rows"] == 2 and evaluated["paper_ids"] == sorted([PAPER, OTHER])
    assert evaluated["sent_ids"] == [f"{PAPER}-S0007", f"{OTHER}-S0007"]
    assert evaluated["raw_predicates"] == ["was evaluated on"]
    assert evaluated["first_sent_id"] == f"{PAPER}-S0007"
    assert (
        evaluated["sentence_text"]
        == "It was evaluated on logistic maps, on noisy sinusoids and on sunspot counts."
    )
    assert evaluated["mean_score"] == pytest.approx(0.84) and evaluated["components"] == ["example"]
    assert (
        evaluated["subject_type"] == "OtherScientificTerm"
        and evaluated["subject_display"] == "permutation entropy"
    )
    assert evaluated["object_type"] == "Material" and evaluated["object_display"] == "logistic maps"
    applied = keyed[("permutation entropy", "used-for", "sunspot counts")]
    assert applied["subject_type"] == "OtherScientificTerm" and applied["object_type"] == "Material"
    assert applied["mean_score"] == pytest.approx(0.7) and applied["paper_ids"] == [PAPER]
    raw = keyed[("forecast error", "raw/dropped-by", "eight percent")]
    assert raw["subject_type"] == "Metric" and raw["mean_score"] == pytest.approx(0.4)
    assert triples[0]["n_rows"] == 2  # the best-supported first


def test_a_triple_without_scores_has_no_mean_and_an_unknown_sentence_no_text():
    rows = [kc.relation("p", "p-S1", "t", "x", "y", "used-for", "use")]
    groups, _ = group_relations(rows, kc.AliasTable())
    triples = build_triples(groups, {}, {})
    assert triples[0]["mean_score"] is None and triples[0]["sentence_text"] == ""


def test_graphml_round_trips_as_a_multigraph(tmp_path):
    rows = paper_rows()
    entities, by_key, _ = build_entities(rows, ALIASES)
    groups, _ = group_relations(rows, ALIASES)
    triples = build_triples(groups, by_key, {})
    graph = build_multigraph("s1", entities, triples)
    assert graph.is_multigraph() and graph.is_directed()
    assert graph.number_of_nodes() == len(entities) and graph.number_of_edges() == len(triples)
    assert {data["key"] for _, data in graph.nodes(data=True)} == set(by_key)
    path = tmp_path / "g.graphml"
    nx.write_graphml(graph, path, prettyprint=True)
    back = nx.read_graphml(path, node_type=str, edge_key_type=str, force_multigraph=True)
    assert sorted(graph.edges(keys=True)) == sorted(back.edges(keys=True))
    assert {node: data["key"] for node, data in back.nodes(data=True)} == {
        node: data["key"] for node, data in graph.nodes(data=True)
    }
    assert all(back.edges[edge]["label"] == edge[2].split("|")[1] for edge in back.edges(keys=True))
    assert '<node id="n0">' in path.read_text(encoding="utf-8")  # XML ids cannot hold spaces


def test_rdf_states_each_triple_and_reifies_its_support():
    rows = [*paper_rows(), *paper_rows(OTHER)]
    entities, _, _ = build_entities(rows, ALIASES)
    groups, _ = group_relations(rows, ALIASES)
    graph = build_rdf("s1", entities, groups, docs())
    ns = rdf_namespace("s1")
    pe, maps = iri(ns, "e/", "permutation entropy"), iri(ns, "e/", "logistic maps")
    assert str(pe) == "https://kgp.local/s1/e/permutation%20entropy"
    assert (pe, ns["r/evaluate-for"], maps) in graph
    assert (pe, rdflib.RDF.type, ns["class/OtherScientificTerm"]) in graph
    assert (pe, ns["attr/display"], rdflib.Literal("permutation entropy")) in graph
    statements = set(graph.subjects(rdflib.RDF.type, rdflib.RDF.Statement))
    assert len(statements) == len(groups) * 2  # one per triple and paper
    support = [
        s
        for s in statements
        if (s, rdflib.RDF.subject, pe) in graph and (s, rdflib.RDF.object, maps) in graph
    ]
    assert len(support) == 2
    assert {str(graph.value(s, ns["source/paper"])) for s in support} == {
        f"https://kgp.local/s1/paper/{PAPER}",
        f"https://kgp.local/s1/paper/{OTHER}",
    }
    sentence = graph.value(next(iter(support)), ns["source/sentence"])
    assert str(sentence).rsplit("/", 1)[1].endswith("-S0007")
    assert str(graph.value(sentence, ns["attr/text"])).startswith("It was evaluated on")
    title = rdflib.Literal("Ordinal patterns in short noise series: a worked example")
    assert (ns[f"paper/{PAPER}"], ns["attr/title"], title) in graph
    assert len(list(graph.triples((None, rdflib.RDF.type, ns["class/Sentence"])))) == 20
    turtle = graph.serialize(format="turtle")
    back = rdflib.Graph().parse(data=turtle, format="turtle")
    assert len(back) == len(graph)
    assert "@prefix e: <https://kgp.local/s1/e/> ." in turtle
    assert "@prefix r: <https://kgp.local/s1/r/> ." in turtle
    assert "r:evaluate-for" in turtle


def sanity_labels():
    sanity = pytest.importorskip("kgp.evaluation.sanity")
    try:
        return sanity, sanity.Labels(
            method="Method",
            concept="OtherScientificTerm",
            dataset="Material",
            metric="Metric",
            evaluated_on="evaluate-for",
            applied_to="used-for",
            compared_with="compare",
            origin={},
        )
    except TypeError:  # pragma: no cover - the evaluation changed its shape
        pytest.skip("kgp.evaluation.sanity.Labels changed")


def test_the_sanity_queries_agree_between_rdf_and_the_table():
    sanity, labels = sanity_labels()
    tables = pytest.importorskip("kgp.evaluation.tables")
    rows = paper_rows()
    rows.append(
        relation(
            "The method",
            "these parameters",
            "compare",
            "is compared with",
            6,
            subject_type="Method",
            object_type="Method",
        )
    )
    rows.append(
        relation(
            "Forecast error",
            "eight percent",
            "used-for",
            "is measured by",
            8,
            subject_type="Metric",
            object_type="Metric",
        )
    )
    entities, by_key, _ = build_entities(rows, ALIASES)
    groups, _ = group_relations(rows, ALIASES)
    graph = build_rdf("s1", entities, groups, docs())
    triples = build_triples(groups, by_key, sentence_texts(docs()))
    as_objects = [
        tables.Triple(
            t["subject_key"],
            t["predicate"],
            t["object_key"],
            t["subject_type"],
            t["object_type"],
            tuple(t["paper_ids"]),
            tuple(t["sent_ids"]),
        )
        for t in triples
    ]
    made = sanity.plan(graph, labels)  # the evaluation reads the shape before it asks
    assert made.notes == ()  # my RDF offers a branch for each of the three questions
    from_rdf = sanity.sparql_answers(graph, made)
    from_table, _ = sanity.pandas_answers(as_objects, labels)
    assert from_rdf == from_table
    assert from_rdf["a"] == {("permutation entropy", "evaluate-for", "logistic maps")}
    assert from_rdf["b"] == {("the method", "these parameters", PAPER)}
    assert from_rdf["c"] == {(PAPER, "forecast error"), (PAPER, "eight percent")}


# -- the command ------------------------------------------------------------------------


def assertions_file(repo: Repo, rows: list[dict], name: str = "s1") -> Path:
    path = repo.out_dir(name) / ASSERTIONS
    write_table(path, rows, ASSERTION_SCHEMA)
    return path


def test_graph_writes_four_files_from_the_assertions(repo, lines):
    assertions_file(repo, [*paper_rows(), *paper_rows(OTHER)])
    assert build_graph(repo, "s1", None, lines.append) == 0
    out = repo.out_dir("s1")
    written = sorted(path.name for path in out.iterdir())
    assert written == sorted([ENTITIES, TRIPLES, GRAPHML, TURTLE, ASSERTIONS])
    entities = read_rows(out / ENTITIES)
    assert len(entities) == 6 and entities[0]["key"] == "permutation entropy"
    assert list(entities[0]) == [
        "key",
        "type",
        "display",
        "n_rows",
        "paper_ids",
        "components",
        "surfaces",
    ]
    triples = read_rows(out / TRIPLES)
    assert [(t["subject_key"], t["predicate"], t["object_key"]) for t in triples] == [
        (
            "embedding dimension",
            "feature-of",
            "permutation entropy",
        ),  # twice: same support, by key
        ("forecast error", "raw/dropped-by", "eight percent"),
        ("permutation entropy", "evaluate-for", "logistic maps"),
    ]
    assert all(t["n_rows"] == 2 for t in triples)  # one supporting row per paper
    assert triples[2]["sent_ids"] == [f"{PAPER}-S0007", f"{OTHER}-S0007"]
    graph = nx.read_graphml(out / GRAPHML, force_multigraph=True)
    assert graph.number_of_nodes() == 6 and graph.number_of_edges() == 3
    rdf = rdflib.Graph().parse(str(out / TURTLE), format="turtle")
    assert len(set(rdf.subjects(rdflib.RDF.type, rdflib.RDF.Statement))) == 6  # 3 triples, 2 papers
    assert any("6 entities" in line and "3 triples (1 raw)" in line for line in lines)


def test_graph_for_a_subset_of_papers(repo, lines):
    assertions_file(repo, [*paper_rows(), *paper_rows(OTHER)])
    assert build_graph(repo, "s1", [OTHER], lines.append) == 0
    triples = read_rows(repo.out_dir("s1") / TRIPLES)
    assert {paper for t in triples for paper in t["paper_ids"]} == {OTHER}
    with pytest.raises(HarnessError, match=r"no rows .* for: nobody"):
        build_graph(repo, "s1", ["nobody"], lines.append)


def test_graph_needs_a_run_first(repo, lines):
    with pytest.raises(HarnessError, match="kgp run --exp s1"):
        build_graph(repo, "s1", None, lines.append)


def test_graph_through_the_cli(docker, repo, capsys):
    assert main(["graph", "--exp", "s1", "--root", str(repo.root)], docker=docker) == 2
    assert "kgp run" in capsys.readouterr().err
    assertions_file(repo, paper_rows())
    assert main(["graph", "--exp", "s1", "--root", str(repo.root)], docker=docker) == 0
    assert (repo.out_dir("s1") / TURTLE).is_file()
