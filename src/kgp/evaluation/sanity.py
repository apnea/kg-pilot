"""``sanity``: three questions asked twice, of the RDF and of the table.

The plan's three sanity queries (C4), on ``out/<exp>/graph.ttl`` with SPARQL
through rdflib, and again with pandas on ``out/<exp>/triples.parquet``. The
two answers must agree. When they do not, ``sanity.md`` shows both and the
command exits 1.

    (a) which datasets any method or concept is evaluated on or applied to
    (b) which methods are compared with which, as pairs with the paper
    (c) which metrics are reported, per paper

In graph terms, the same on both sides:

    (a) edges labelled evaluated-on or applied-to, from a Method or a Concept
        to a Dataset
    (b) edges labelled compared-with between two Methods, each with the paper
        the edge comes from
    (c) for each paper, the Metric entities that sit on an edge that comes
        from that paper

Labels come from the experiment's schema file, by role, so a renamed label
is a flag, not a code change: ``--label dataset=Corpus``. The defaults are
schema v1's names, and a schema may carry a ``sanity`` block that maps roles
to labels. A role whose label is not in the schema stops the command and
lists the labels the schema has.

RDF shape that the SPARQL side reads: the contract's (section 9), as the
harness's ``kgp.graph`` writes it. Entities are typed with ``rdf:type``; the
label is the local name of the class, whatever its namespace, or a literal.
An edge is stated directly, ``<e/a> <r/label> <e/b>``, and also as an
``rdf:Statement`` node with ``rdf:subject``, ``rdf:predicate`` and
``rdf:object``. The paper of an edge comes from a paper or a sentence
attached to its statement by any predicate: a paper IRI (``.../paper/<id>``),
or a sentence IRI or literal whose last part is a sentence id
(``<paper_id>-S0001``). The installed rdflib cannot parse RDF-star, so that
shape is not read.

The plan is decided from the graph before any query runs, and deciding is
cheap: one pass over the predicates, plus the indexed objects of ``rdf:type``
and ``rdf:predicate``. A question's UNION has one self-contained branch per
edge label and class that the graph really holds; a label it lacks gets no
branch. rdflib evaluates the right side of every join unbound and then loops
over both sides, so each branch is one basic graph pattern in an order where
every pattern after the first has its subject or object already bound: the
store's indexes are used and no join is a cross product. String functions are
kept out of the queries; the paper of a provenance value is decoded in Python
from the few rows that come back.

There is no branch for n-ary edge nodes (nodes whose predicates are merely
named like subject, predicate and object). Nothing in this project writes
that shape: the only writer, ``kgp.graph.build_rdf``, states edges directly
and reifies them as ``rdf:Statement``. An earlier version kept such a branch
just in case, as an unconditional UNION with name filters. On a graph of
8,043 triples it cost 31 seconds per question and returned exactly the rows
the ``rdf:Statement`` branch had already found, because ``rdf:subject``
passes the name test too. A graph of a shape this module does not read makes
SPARQL and pandas disagree, and the command exits 1: an unknown shape fails
loudly, never silently.

``triples.parquet`` must say which paper each triple comes from (``papers``
or ``sentences`` in ``tables.TRIPLE_FIELDS``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import kgp_contract as contract
from rdflib import Graph, URIRef
from rdflib.namespace import RDF
from rdflib.term import Identifier

from . import paths, report, tables
from .errors import InvalidInput
from .paths import Experiment, Repo, load_alias_table
from .tables import Triple

RDF_NS = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
QUESTIONS: tuple[tuple[str, str], ...] = (
    ("a", "Datasets that a method or concept is evaluated on or applied to"),
    ("b", "Methods compared with methods, with the paper"),
    ("c", "Metrics reported, per paper"),
)

#: Role -> (kind, label in schema v1).
ROLES: dict[str, tuple[str, str]] = {
    "method": ("entity", "Method"),
    "concept": ("entity", "Concept"),
    "dataset": ("entity", "Dataset"),
    "metric": ("entity", "Metric"),
    "evaluated_on": ("relation", "evaluated-on"),
    "applied_to": ("relation", "applied-to"),
    "compared_with": ("relation", "compared-with"),
}

#: The measure the plan names in its first sanity question.
PLAN_SUBJECT = "permutation entropy"

DIFFERENCE_EXAMPLES = 20


@dataclass(frozen=True)
class Labels:
    """The labels the three questions are built from, and where each came from."""

    method: str
    concept: str
    dataset: str
    metric: str
    evaluated_on: str
    applied_to: str
    compared_with: str
    origin: dict[str, str]

    @property
    def sources(self) -> tuple[str, str]:
        return (self.method, self.concept)

    @property
    def evaluated(self) -> tuple[str, str]:
        return (self.evaluated_on, self.applied_to)

    def describe(self) -> str:
        return ", ".join(f"{role} = {getattr(self, role)} ({self.origin[role]})" for role in ROLES)


def parse_overrides(values: list[str]) -> dict[str, str]:
    """``--label role=label`` as a dictionary."""
    overrides: dict[str, str] = {}
    for value in values:
        role, separator, label = value.partition("=")
        role, label = role.strip(), label.strip()
        if not separator or not role or not label:
            raise InvalidInput(
                value, "a label override reads role=label, for example dataset=Corpus"
            )
        if role not in ROLES:
            raise InvalidInput(value, f"unknown role; the roles are {', '.join(ROLES)}")
        overrides[role] = label
    return overrides


def resolve_labels(
    schema_path: Path, document: dict[str, Any], overrides: dict[str, str]
) -> Labels:
    """The labels of the three questions. ``--label`` beats a ``sanity`` block
    in the schema, which beats the v1 default. Every label must be in the
    schema, or the command stops and says what the schema has."""
    entities = set(document.get("entities") or {})
    relations = set(document.get("relations") or {})
    block = document.get("sanity") if isinstance(document.get("sanity"), dict) else {}

    values: dict[str, str] = {}
    origin: dict[str, str] = {}
    for role, (kind, default) in ROLES.items():
        if role in overrides:
            values[role], origin[role] = overrides[role], "--label"
        elif role in block:
            values[role], origin[role] = str(block[role]), "schema"
        else:
            values[role], origin[role] = default, "default"
        known = entities if kind == "entity" else relations
        if values[role] not in known:
            article = "an" if kind == "entity" else "a"
            raise InvalidInput(
                schema_path,
                f"question role '{role}' needs {article} {kind} label and '{values[role]}' is not "
                f"in this schema. Its {kind} labels: {', '.join(sorted(known))}. "
                f"Rename with --label {role}=<label>",
            )
    return Labels(
        values["method"],
        values["concept"],
        values["dataset"],
        values["metric"],
        values["evaluated_on"],
        values["applied_to"],
        values["compared_with"],
        origin,
    )


# ------------------------------------------------------------------- SPARQL

_PREFIX = f"PREFIX rdf: <{RDF_NS}>\n"
_REIFICATION = (RDF.subject, RDF.predicate, RDF.object)


def local_name(term: Any) -> str:
    """The last path segment of an IRI or a literal, percent-decoded."""
    return unquote(str(term).replace("#", "/").rsplit("/", 1)[-1])


def _is_paper(term: Any) -> bool:
    return isinstance(term, URIRef) and "/paper/" in str(term)


def _string(value: str) -> str:
    """A SPARQL string literal."""
    return json.dumps(value)


@dataclass(frozen=True)
class Shape:
    """What the RDF export holds, from one pass and two indexed lookups."""

    triples: int
    #: Every predicate the graph uses.
    predicates: frozenset[Identifier]
    #: The objects of ``rdf:type``: the classes, and anything typed oddly.
    types: frozenset[Identifier]
    #: The objects of ``rdf:predicate``: the edges its statements state.
    stated: frozenset[Identifier]
    reified: int
    paper_nodes: int
    paper_statements: int

    @property
    def has_statements(self) -> bool:
        """The graph reifies edges: all three reification predicates are used."""
        return all(predicate in self.predicates for predicate in _REIFICATION)

    def edges(self, label: str) -> list[URIRef]:
        """The edges named ``label``: used as a predicate, or stated by a
        statement. An rdf: verb is never an edge."""
        found = {
            term
            for term in self.predicates | self.stated
            if isinstance(term, URIRef)
            and local_name(term) == label
            and not str(term).startswith(RDF_NS)
        }
        return sorted(found, key=str)

    def states(self, term: URIRef) -> bool:
        """``term`` is used as a predicate: the edge is stated directly."""
        return term in self.predicates

    def classes(self, *labels: str) -> str:
        """An SPARQL ``IN`` list of the type terms carrying one of ``labels``."""
        found = sorted((term for term in self.types if local_name(term) in labels), key=str)
        return ", ".join(term.n3() for term in found)

    def terms(self, *labels: str) -> list[str]:
        """The type terms carrying one of ``labels``, one SPARQL term each."""
        return [
            term.n3()
            for term in sorted((t for t in self.types if local_name(t) in labels), key=str)
        ]

    def report(self) -> dict[str, int]:
        """The four numbers ``sanity.md`` shows about the export."""
        return {
            "triples": self.triples,
            "paper_nodes": self.paper_nodes,
            "statements_touching_a_paper": self.paper_statements,
            "reified_statements": self.reified,
        }


def inspect(graph: Graph) -> Shape:
    """Look at the graph once, before planning."""
    predicates: set[Identifier] = set()
    papers: set[Identifier] = set()
    touching = 0
    for subject, predicate, obj in graph:
        predicates.add(predicate)
        from_paper, to_paper = _is_paper(subject), _is_paper(obj)
        if from_paper:
            papers.add(subject)
        if from_paper or to_paper:
            touching += 1
    return Shape(
        len(graph),
        frozenset(predicates),
        frozenset(graph.objects(None, RDF.type)),
        frozenset(graph.objects(None, RDF.predicate)),
        len(set(graph.subjects(RDF.type, RDF.Statement))),
        len(papers),
        touching,
    )


@dataclass(frozen=True)
class Plan:
    """One query per question, or ``None`` where the graph has nothing to ask."""

    shape: Shape
    queries: dict[str, str | None]
    notes: tuple[str, ...]

    def branches(self, question: str) -> int:
        """How many alternatives the question's UNION has."""
        query = self.queries[question]
        return 0 if query is None else query.count(" UNION ") + 1


def plan(graph: Graph, labels: Labels) -> Plan:
    """Decide, from the graph's shape, which branches can match, and write
    one basic graph pattern for each. See the module for the reasoning."""
    shape = inspect(graph)
    queries: dict[str, str | None] = {"a": None, "b": None, "c": None}
    notes: list[str] = []
    sources = shape.classes(labels.method, labels.concept)
    datasets = shape.classes(labels.dataset)
    methods = shape.classes(labels.method)
    metrics = shape.terms(labels.metric)

    branches = []
    if sources and datasets:
        for label in labels.evaluated:
            for term in shape.edges(label):
                typed = (
                    f" ?a rdf:type ?ta . ?b rdf:type ?tb ."
                    f" BIND({_string(label)} AS ?label)"
                    f" FILTER(?ta IN ({sources})) FILTER(?tb IN ({datasets}))"
                )
                if shape.states(term):
                    branches.append("{" + f" ?a {term.n3()} ?b ." + typed + " }")
                elif shape.has_statements:
                    stated = f" ?st rdf:predicate {term.n3()} ; rdf:subject ?a ; rdf:object ?b ."
                    branches.append("{" + stated + typed + " }")
    if branches:
        queries["a"] = (
            _PREFIX + "SELECT DISTINCT ?a ?label ?b WHERE { " + " UNION ".join(branches) + " }"
        )

    branches = []
    if methods and shape.has_statements:
        for term in shape.edges(labels.compared_with):
            branches.append(
                "{ ?st rdf:predicate " + term.n3() + " ; rdf:subject ?a ; rdf:object ?b ."
                " ?a rdf:type ?ta . ?b rdf:type ?tb . ?st ?q ?prov ."
                f" FILTER(?ta IN ({methods})) FILTER(?tb IN ({methods}))"
                " FILTER(?prov != ?st && ?prov != ?a && ?prov != ?b) }"
            )
    if branches:
        queries["b"] = (
            _PREFIX + "SELECT DISTINCT ?a ?b ?prov WHERE { " + " UNION ".join(branches) + " }"
        )

    branches = []
    if shape.has_statements:
        for term in metrics:
            for position in ("subject", "object"):
                branches.append(
                    "{ ?m rdf:type " + term + f" . ?st rdf:{position} ?m ; rdf:predicate ?any ."
                    " ?st ?q ?prov . FILTER(?prov != ?st && ?prov != ?m && ?prov != ?any) }"
                )
    if branches:
        queries["c"] = (
            _PREFIX + "SELECT DISTINCT ?m ?prov WHERE { " + " UNION ".join(branches) + " }"
        )

    if not shape.has_statements:
        notes.append(
            "The graph has no rdf:Statement node, so nothing says which paper an edge "
            "comes from: (b) and (c) have no SPARQL branch."
        )
    if queries["a"] is None:
        notes.append(
            f"(a) has no SPARQL branch: no edge labelled {' or '.join(labels.evaluated)} "
            f"between classes named {', '.join(labels.sources)} and {labels.dataset}."
        )
    if queries["b"] is None and shape.has_statements:
        notes.append(
            f"(b) has no SPARQL branch: no statement of an edge labelled {labels.compared_with}, "
            f"or no class named {labels.method}."
        )
    if queries["c"] is None and shape.has_statements:
        notes.append(f"(c) has no SPARQL branch: no class named {labels.metric}.")
    return Plan(shape, queries, tuple(notes))


def paper_from_provenance(value: Any) -> str | None:
    """The paper id in a provenance value, or ``None``."""
    raw = str(value)
    if "/paper/" in raw:
        return unquote(raw.rsplit("/paper/", 1)[1])
    return tables.paper_of(local_name(value))


def load_graph(path: Path) -> Graph:
    graph = Graph()
    try:
        graph.parse(str(path), format="turtle")
    except Exception as error:  # rdflib raises several unrelated parser types
        raise InvalidInput(path, f"cannot be parsed as Turtle: {error}") from error
    return graph


def sparql_answers(graph: Graph, made: Plan) -> dict[str, set[tuple[str, ...]]]:
    """Run the planned queries; the answers as normalised tuples."""
    norm = contract.normalize
    answers: dict[str, set[tuple[str, ...]]] = {"a": set(), "b": set(), "c": set()}
    if made.queries["a"] is not None:
        for row in graph.query(made.queries["a"]):
            answers["a"].add((norm(local_name(row.a)), str(row.label), norm(local_name(row.b))))
    if made.queries["b"] is not None:
        for row in graph.query(made.queries["b"]):
            paper = paper_from_provenance(row.prov)
            if paper:
                answers["b"].add((norm(local_name(row.a)), norm(local_name(row.b)), paper))
    if made.queries["c"] is not None:
        for row in graph.query(made.queries["c"]):
            paper = paper_from_provenance(row.prov)
            if paper:
                answers["c"].add((paper, norm(local_name(row.m))))
    return answers


# ------------------------------------------------------------------- pandas


def pandas_answers(
    triples: list[Triple], labels: Labels
) -> tuple[dict[str, set[tuple[str, ...]]], dict[str, int]]:
    """The three answers from the triple table, as the same normalised tuples.

    The second value counts the edges that carry one of the question's labels
    but do not fit its types. They are reported, not silently dropped."""
    answers: dict[str, set[tuple[str, ...]]] = {"a": set(), "b": set(), "c": set()}
    excluded = {"a": 0, "b": 0}
    norm = contract.normalize
    for triple in triples:
        subject_type, object_type = triple.subject_type, triple.object_type
        subject, obj = norm(triple.subject), norm(triple.object)
        if triple.predicate in labels.evaluated:
            subject_fits = subject_type in labels.sources
            object_fits = object_type == labels.dataset
            if subject_fits and object_fits:
                answers["a"].add((subject, triple.predicate, obj))
            elif subject_fits or object_fits:
                excluded["a"] += 1
        if triple.predicate == labels.compared_with:
            if subject_type == labels.method and object_type == labels.method:
                for paper in triple.papers:
                    answers["b"].add((subject, obj, paper))
            else:
                excluded["b"] += 1
        for paper in triple.papers:
            if subject_type == labels.metric:
                answers["c"].add((paper, subject))
            if object_type == labels.metric:
                answers["c"].add((paper, obj))
    return answers, excluded


def run(repo: Repo, experiment: Experiment, overrides: dict[str, str]) -> dict[str, Any]:
    """Ask both sides and compare. Returns what ``sanity.md`` says."""
    schema_path = experiment.schema_path
    document = paths.load_schema_document(schema_path, f"the schema of '{experiment.name}'")
    labels = resolve_labels(schema_path, document, overrides)
    aliases = load_alias_table(experiment.aliases_path, f"the alias table of '{experiment.name}'")

    entities = tables.read_entity_table(experiment.out("entities.parquet"), aliases)
    table = tables.read_triples(experiment.out("triples.parquet"), aliases, entities.types)
    if not table.has_papers and not table.has_sentences:
        raise InvalidInput(
            table.path,
            "no column says which paper a triple comes from; looked for "
            + ", ".join(tables.TRIPLE_FIELDS["papers"] + tables.TRIPLE_FIELDS["sentences"])
            + f"; columns are {', '.join(table.columns) or '(none)'}",
        )
    pandas, excluded = pandas_answers(table.triples, labels)

    graph_path = experiment.out("graph.ttl")
    paths.require_file(
        graph_path, "the RDF export of the experiment", "make graph EXP=" + experiment.name
    )
    graph = load_graph(graph_path)
    made = plan(graph, labels)
    sparql = sparql_answers(graph, made)

    return {
        "experiment": experiment.name,
        "schema": repo.rel(schema_path),
        "labels": {role: getattr(labels, role) for role in ROLES},
        "labels_described": labels.describe(),
        "triples_in_table": len(table.triples),
        "answers": {
            question: {"sparql": sparql[question], "pandas": pandas[question]}
            for question, _ in QUESTIONS
        },
        "counts": {
            question: (len(sparql[question]), len(pandas[question])) for question, _ in QUESTIONS
        },
        "agree": {question: sparql[question] == pandas[question] for question, _ in QUESTIONS},
        "excluded": excluded,
        "rdf": made.shape.report(),
        "plan": {
            "branches": {question: made.branches(question) for question, _ in QUESTIONS},
            "notes": list(made.notes),
        },
        "plan_subject": contract.normalize(aliases.key(PLAN_SUBJECT)),
    }


def _difference(only: set[tuple[str, ...]]) -> list[str]:
    return ["(" + ", ".join(part) + ")" for part in sorted(only)[:DIFFERENCE_EXAMPLES]]


def _hint(question: str, planned: dict[str, Any], shape: dict[str, int]) -> str:
    """Why the RDF side is empty where the table has rows. The plan says which
    it is: no branch at all, or a branch that found nothing."""
    if planned["branches"][question] == 0:
        if question != "a" and not shape["reified_statements"]:
            return (
                "The RDF graph has no rdf:Statement node, so nothing says which paper an edge "
                "comes from."
            )
        return (
            "The plan wrote no SPARQL branch for this question; the notes under The plan say "
            "what the graph lacks."
        )
    if question == "a":
        return (
            "The RDF side found no such edge. It reads an edge labelled as the schema labels "
            "it, between entities typed with rdf:type; see sanity.py."
        )
    return (
        "The RDF side found no paper on any edge. It reads a paper or a sentence attached to "
        "an rdf:Statement node; see sanity.py."
    )


def render_markdown(result: dict[str, Any]) -> str:
    """``sanity.md``: the answers, and whether the two sides agree."""
    agree, counts = result["agree"], result["counts"]
    bad = [question for question, _ in QUESTIONS if not agree[question]]
    lines = [
        f"# Sanity: {result['experiment']}",
        "",
        f"Schema: {result['schema']}. Labels: {result['labels_described']}.",
        "",
        (
            "SPARQL on graph.ttl and pandas on triples.parquet agree on all three questions."
            if not bad
            else "SPARQL on graph.ttl and pandas on triples.parquet DISAGREE on question(s) "
            + ", ".join(f"({question})" for question in bad)
            + "."
        ),
        "",
        "Counts, SPARQL then pandas: "
        + "; ".join(
            f"({question}) {counts[question][0]} and {counts[question][1]}"
            for question, _ in QUESTIONS
        )
        + ".",
    ]
    shape = result["rdf"]
    lines += [
        "",
        f"graph.ttl holds {shape['triples']} statement(s): {shape['paper_nodes']} paper node(s), "
        f"{shape['statements_touching_a_paper']} statement(s) touching a paper node, "
        f"{shape['reified_statements']} reified statement(s). "
        f"triples.parquet holds {result['triples_in_table']} triple(s).",
        "",
        "## The plan",
        "",
        "SPARQL branches, decided from the graph before any query ran: "
        + ", ".join(
            f"({question}) {branches}" for question, branches in result["plan"]["branches"].items()
        )
        + ". Each stands for an edge label or a class the graph holds; none is optional.",
    ]
    lines.extend(f"- {note}" for note in result["plan"]["notes"])

    for question, title in QUESTIONS:
        both = result["answers"][question]
        pandas, sparql = both["pandas"], both["sparql"]
        lines += ["", f"## ({question}) {title}", ""]
        if not agree[question]:
            only_pandas, only_sparql = pandas - sparql, sparql - pandas
            lines.append(
                f"The two sides disagree: only pandas has {len(only_pandas)}, "
                f"only SPARQL has {len(only_sparql)}."
            )
            if only_pandas:
                lines.append("Only pandas: " + "; ".join(_difference(only_pandas)))
            if only_sparql:
                lines.append("Only SPARQL: " + "; ".join(_difference(only_sparql)))
            if not sparql and pandas:
                lines.append(_hint(question, result["plan"], shape))
            lines.append("")
        shown = pandas or sparql
        if not shown:
            lines.append("Neither side has an answer.")
        elif question == "a":
            grouped: dict[str, list[str]] = {}
            for subject, label, dataset in sorted(shown):
                grouped.setdefault(dataset, []).append(f"{subject} ({label})")
            lines.append(
                report.table(
                    ["dataset", "methods and concepts"],
                    [(dataset, ", ".join(found)) for dataset, found in sorted(grouped.items())],
                )
            )
            subject = result["plan_subject"]
            applied = sorted({dataset for s, _, dataset in shown if s == subject})
            lines.append("")
            lines.append(
                f"The plan asks which datasets {PLAN_SUBJECT} is applied to: "
                + (", ".join(applied) if applied else "(none)")
                + "."
            )
        elif question == "b":
            papers: dict[tuple[str, str], set[str]] = {}
            for first, second, paper in shown:
                papers.setdefault((first, second), set()).add(paper)
            lines.append(
                report.table(
                    ["method", "compared with", "paper"],
                    [(a, b, ", ".join(sorted(p))) for (a, b), p in sorted(papers.items())],
                )
            )
        else:
            per_paper: dict[str, set[str]] = {}
            for paper, metric in shown:
                per_paper.setdefault(paper, set()).add(metric)
            lines.append(
                report.table(
                    ["paper", "metrics"],
                    [
                        (paper, ", ".join(sorted(metrics)))
                        for paper, metrics in sorted(per_paper.items())
                    ],
                )
            )
        if question in result["excluded"] and result["excluded"][question]:
            lines += [
                "",
                f"Left out, because one endpoint does not fit: "
                f"{result['excluded'][question]} edge(s) on pandas' side.",
            ]
    return "\n".join(lines) + "\n"


def write_outputs(experiment: Experiment, result: dict[str, Any]) -> None:
    experiment.out("").mkdir(parents=True, exist_ok=True)
    experiment.out("sanity.md").write_text(render_markdown(result), encoding="utf-8")
