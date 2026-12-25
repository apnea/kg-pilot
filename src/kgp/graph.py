"""The graph files of an experiment (contract/README.md, section 9).

``kgp graph`` reads ``out/<exp>/assertions.parquet``, cleans the rows up
(``kgp.canonical``) and writes:

- ``entities.parquet``: the distinct canonical entities;
- ``triples.parquet``: the distinct canonical relations, with their provenance;
- ``graph.graphml``: entities and relations as a NetworkX multigraph;
- ``graph.ttl``: the same graph in RDF.

## The RDF shape

The namespace is ``https://kgp.local/<exp>/``. Under it, entities are
``e/<key>``, relation types ``r/<label>``, papers ``paper/<paper_id>``,
sentences ``s/<sent_id>``, reified statements ``st/<digest>`` and entity
classes ``class/<Label>``. A key or label with characters an IRI cannot hold
is percent-encoded, so ``e/permutation%20entropy``. The attributes live under
``attr/`` and the provenance of a statement under ``source/``.

Every triple is stated directly (``<e/a> <r/label> <e/b>``). Every supporting
sentence is also a reified statement (``rdf:Statement`` with ``rdf:subject``,
``rdf:predicate`` and ``rdf:object``) that names its paper, its sentence and
the component that found it. So the graph can say which paper an edge comes
from, which a direct edge cannot.

GraphML node ids are ``n0``, ``n1`` and so on, because XML ids cannot hold
spaces; the key is a node attribute.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import quote

import kgp_contract as kc
import networkx as nx
from rdflib import RDF, XSD, Graph, Literal, Namespace, URIRef

from kgp.canonical import TripleKey, build_entities, build_triples, group_relations, sentence_texts
from kgp.errors import HarnessError
from kgp.experiments import load_experiment
from kgp.paths import Repo
from kgp.tables import (
    ASSERTIONS,
    ENTITIES,
    ENTITY_SCHEMA,
    GRAPHML,
    TRIPLE_SCHEMA,
    TRIPLES,
    TURTLE,
    read_rows,
    write_table,
)

RDF_BASE = "https://kgp.local/"
#: The prefixes of the Turtle file, one per path under the namespace, so the
#: file reads ``e:permutation%20entropy r:evaluated-on e:logistic%20maps``.
RDF_PREFIXES = (
    ("kgp", ""),
    ("e", "e/"),
    ("r", "r/"),
    ("paper", "paper/"),
    ("s", "s/"),
    ("st", "st/"),
    ("class", "class/"),
    ("attr", "attr/"),
    ("source", "source/"),
)
Row = dict[str, Any]


def rdf_namespace(experiment: str) -> Namespace:
    return Namespace(f"{RDF_BASE}{experiment}/")


def iri(namespace: Namespace, prefix: str, name: str) -> URIRef:
    """An IRI under ``prefix``; the name is percent-encoded where needed."""
    return URIRef(str(namespace) + prefix + quote(name, safe=""))


def build_multigraph(
    experiment: str, entities: Sequence[Row], triples: Sequence[Row]
) -> nx.MultiDiGraph:
    """Entities as nodes, canonical triples as edges keyed by their distinct
    subject, label and object. GraphML holds only strings and numbers, so lists
    are joined with ``|``. The key must be unique per edge: networkx writes it as
    the GraphML edge id, and viewers such as Gephi drop duplicate ids."""
    graph = nx.MultiDiGraph(name=experiment)
    ids = {entity["key"]: f"n{index}" for index, entity in enumerate(entities)}
    for entity in entities:
        graph.add_node(
            ids[entity["key"]],
            key=entity["key"],
            display=entity["display"],
            type=entity["type"],
            n_rows=int(entity["n_rows"]),
            paper_ids="|".join(entity["paper_ids"]),
        )
    for triple in triples:
        subject, obj = ids.get(triple["subject_key"]), ids.get(triple["object_key"])
        if subject is None or obj is None:
            continue
        graph.add_edge(
            subject,
            obj,
            key=f"{triple['subject_key']}|{triple['predicate']}|{triple['object_key']}",
            label=triple["predicate"],
            n_rows=int(triple["n_rows"]),
            raw_predicates="|".join(triple["raw_predicates"]),
            paper_ids="|".join(triple["paper_ids"]),
            components="|".join(triple["components"]),
            first_sent_id=triple["first_sent_id"],
        )
    return graph


def build_rdf(
    experiment: str,
    entities: Sequence[Row],
    groups: Mapping[TripleKey, Sequence[Row]],
    docs: Mapping[str, dict[str, Any]],
) -> Graph:
    """The RDF graph: typed entities, direct edges, one reified statement per
    supporting sentence and component, and the papers with their sentences."""
    namespace = rdf_namespace(experiment)
    graph = Graph()
    for prefix, path in RDF_PREFIXES:
        graph.bind(prefix, Namespace(str(namespace) + path))

    for entity in entities:
        node = iri(namespace, "e/", entity["key"])
        if entity["type"]:
            graph.add((node, RDF.type, iri(namespace, "class/", entity["type"])))
        graph.add((node, namespace["attr/display"], Literal(entity["display"])))
        graph.add((node, namespace["attr/rows"], Literal(int(entity["n_rows"]))))

    for (subject, label, obj), support in groups.items():
        source, predicate, target = (
            iri(namespace, "e/", subject),
            iri(namespace, "r/", label),
            iri(namespace, "e/", obj),
        )
        graph.add((source, predicate, target))
        statements: dict[tuple[str, str, str], list[Row]] = defaultdict(list)
        for row in support:
            statements[(row["paper_id"], row["sent_id"], row["component"])].append(row)
        for (paper_id, sent_id, component), rows in statements.items():
            digest = hashlib.sha1(
                "|".join((subject, label, obj, sent_id, component)).encode("utf-8"),
                usedforsecurity=False,
            ).hexdigest()[:16]
            statement = namespace[f"st/{digest}"]
            graph.add((statement, RDF.type, RDF.Statement))
            graph.add((statement, RDF.subject, source))
            graph.add((statement, RDF.predicate, predicate))
            graph.add((statement, RDF.object, target))
            graph.add((statement, namespace["source/paper"], iri(namespace, "paper/", paper_id)))
            graph.add((statement, namespace["source/sentence"], iri(namespace, "s/", sent_id)))
            graph.add((statement, namespace["source/component"], Literal(component)))
            scores = [float(row["score"]) for row in rows if isinstance(row["score"], (int, float))]
            if scores:
                graph.add(
                    (
                        statement,
                        namespace["source/score"],
                        Literal(max(scores), datatype=XSD.double),
                    )
                )

    for paper_id, doc in docs.items():
        paper = iri(namespace, "paper/", paper_id)
        graph.add((paper, RDF.type, namespace["class/Paper"]))
        graph.add((paper, namespace["attr/title"], Literal(doc["title"])))
        sections = {section["section_id"]: section.get("name") for section in doc["sections"]}
        for sentence in doc["sentences"]:
            node = iri(namespace, "s/", sentence["sent_id"])
            graph.add((node, RDF.type, namespace["class/Sentence"]))
            graph.add((node, namespace["source/paper"], paper))
            graph.add((node, namespace["attr/text"], Literal(sentence["text"])))
            name = sections.get(sentence["section_id"])
            if name:
                graph.add((node, namespace["attr/section"], Literal(name)))
    return graph


def write_turtle(graph: Graph, path: Path) -> None:
    """Write RDF as Turtle. rdflib returns text or bytes by version; both go."""
    data = graph.serialize(format="turtle")
    path.write_bytes(data.encode("utf-8") if isinstance(data, str) else data)


def load_alias_table(path: Path | None) -> kc.AliasTable:
    """The experiment's alias table, or an empty one when it names none."""
    if path is None:
        return kc.AliasTable()
    try:
        return kc.AliasTable.from_csv(str(path))
    except (kc.ContractError, OSError) as error:
        raise HarnessError(f"{path}: not a usable alias table: {error}") from error


def load_docs(
    repo: Repo, paper_ids: Sequence[str], log: Callable[[str], None]
) -> dict[str, dict[str, Any]]:
    """The parsed papers behind the rows, for sentence text and titles. A
    paper whose file is gone is skipped with a message."""
    docs: dict[str, dict[str, Any]] = {}
    for paper_id in paper_ids:
        path = repo.sentences_path(paper_id)
        if not path.is_file():
            log(f"warning: no parsed paper for '{paper_id}': its sentences carry no text")
            continue
        docs[paper_id] = kc.load_sentences(str(path))
    return docs


def build_graph(
    repo: Repo, name: str, papers: Sequence[str] | None, log: Callable[[str], None]
) -> int:
    """``kgp graph``: the canonical entities and triples of one experiment,
    and its two graph files."""
    repo.require()
    experiment = load_experiment(repo, name)
    out = repo.out_dir(name)
    assertions = out / ASSERTIONS
    if not assertions.is_file():
        raise HarnessError(f"no {repo.rel(assertions)}; it is written by: kgp run --exp {name}")
    rows = read_rows(assertions)
    if papers:
        wanted = set(papers)
        unknown = sorted(wanted - {row["paper_id"] for row in rows})
        if unknown:
            raise HarnessError(
                f"no rows in {repo.rel(assertions)} for: {', '.join(unknown)}; "
                f"it holds {', '.join(sorted({row['paper_id'] for row in rows}))}"
            )
        rows = [row for row in rows if row["paper_id"] in wanted]

    alias = load_alias_table(experiment.aliases)
    entities, by_key, keyless_mentions = build_entities(rows, alias)
    groups, keyless_rows = group_relations(rows, alias)
    docs = load_docs(repo, sorted({row["paper_id"] for row in rows}), log)
    triples = build_triples(groups, by_key, sentence_texts(docs))

    write_table(out / ENTITIES, entities, ENTITY_SCHEMA)
    write_table(out / TRIPLES, triples, TRIPLE_SCHEMA)
    graph = build_multigraph(name, entities, triples)
    out.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(graph, out / GRAPHML, prettyprint=True)
    write_turtle(build_rdf(name, entities, groups, docs), out / TURTLE)

    raw = sum(1 for triple in triples if triple["predicate"].startswith("raw/"))
    log(
        f"{name}: {len(rows)} rows, {len(entities)} entities, {len(triples)} triples "
        f"({raw} raw) from {len(docs)} paper(s)"
    )
    log(
        f"  wrote {repo.rel(out / ENTITIES)}, {repo.rel(out / TRIPLES)}, "
        f"{repo.rel(out / GRAPHML)}, {repo.rel(out / TURTLE)}"
    )
    if keyless_mentions or keyless_rows:
        log(
            f"  left out {keyless_mentions} mention(s) and {keyless_rows} relation row(s) "
            "whose text has no key"
        )
    return 0
