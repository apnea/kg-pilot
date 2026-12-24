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

RDF shape that the SPARQL side reads. Entities are typed by ``rdf:type`` or
by a predicate whose local name reads as a type (``entityType``, ``kind``,
``class``, ...), with the label as the local name of the class IRI or as a
literal. Edges are direct (``<e/a> <r/label> <e/b>``), reified as
``rdf:Statement`` nodes, or n-ary nodes whose predicates are named like
subject, predicate and object. The paper of an edge comes from a paper or a
sentence attached to its reified or n-ary node by any predicate: a paper IRI
(``.../paper/<id>``), or a sentence IRI or literal whose last part is a
sentence id (``<paper_id>-S0001``). The installed rdflib cannot parse
RDF-star (``<< >>`` is a syntax error to it), so that shape is not read. A
graph that only links papers to entities cannot say which paper an edge comes
from: ``sanity.md`` reports what shape it saw.

``triples.parquet`` must say which paper each triple comes from (``papers``
or ``sentences`` in ``tables.TRIPLE_FIELDS``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import kgp_contract as contract
from rdflib import Graph, URIRef
from rdflib.namespace import RDF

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

_TYPE_PREDICATES = ("type", "entitytype", "hastype", "kind", "class", "isa")
_SUBJECTISH = ("subject", "subj", "s", "source", "from")
_PREDICATEISH = ("predicate", "pred", "relation", "rel", "p", "verb")
_OBJECTISH = ("object", "obj", "o", "target", "to")


def _quoted(values: tuple[str, ...] | list[str]) -> str:
    return ", ".join(repr(value) for value in values)


def _reads_as(variable: str, names: tuple[str, ...]) -> str:
    """A filter: ``variable``'s local name, lower case and stripped of
    punctuation, is one of ``names``."""
    stripped = f'LCASE(REPLACE(REPLACE(STR({variable}), "^.*[/#]", ""), "[^a-zA-Z0-9]", ""))'
    return f"FILTER( {stripped} IN ({_quoted(names)}) )"


_DIRECT = "?a ?p ?b ."
_REIFIED = "?st rdf:subject ?a ; rdf:predicate ?p ; rdf:object ?b ."
_NARY = (
    "?st ?ps ?a ; ?pp ?p ; ?po ?b .\n  "
    + _reads_as("?ps", _SUBJECTISH)
    + "\n  "
    + _reads_as("?pp", _PREDICATEISH)
    + "\n  "
    + _reads_as("?po", _OBJECTISH)
)

_EDGES_ANY = "{ " + _DIRECT + " } UNION { " + _REIFIED + " } UNION {\n  " + _NARY + "\n}"
_EDGES_SOURCED = "{ " + _REIFIED + " } UNION {\n  " + _NARY + "\n}"

_PROVENANCE = (
    "?st ?q ?prov .\n"
    "  FILTER( ?prov != ?a && ?prov != ?b && ?prov != ?p && ?prov != ?st )\n"
    "  BIND(STR(?prov) AS ?provstr)\n"
    '  FILTER( CONTAINS(?provstr, "/paper/") '
    '|| REGEX(REPLACE(?provstr, "^.*/", ""), "-S[0-9]{4,}$") )\n'
)
_LABEL_OF_EDGE = 'BIND(REPLACE(STR(?p), "^.*[/#]", "") AS ?pname)\n'


def _typed(var: str, label_var: str, labels: list[str]) -> str:
    """``var`` has a type statement whose label is one of ``labels``."""
    return (
        f"?{var} ?tp_{var} ?tv_{var} .\n"
        f'  BIND(REPLACE(STR(?tp_{var}), "^.*[/#]", "") AS ?tpl_{var})\n'
        f"  FILTER( ?tp_{var} = rdf:type || "
        f'LCASE(REPLACE(?tpl_{var}, "[^a-zA-Z0-9]", "")) IN ({_quoted(_TYPE_PREDICATES)}) )\n'
        f'  BIND(REPLACE(STR(?tv_{var}), "^.*[/#]", "") AS ?{label_var})\n'
        f"  FILTER(?{label_var} IN ({_quoted(labels)}))"
    )


def sparql_queries(labels: Labels) -> dict[str, str]:
    """The three queries, built from the schema's labels."""
    prefix = f"PREFIX rdf: <{RDF_NS}>\n"
    sourced = (
        "  { SELECT ?a ?p ?b ?prov WHERE {\n  " + _EDGES_SOURCED + "\n  " + _PROVENANCE + "  } }\n"
    )
    return {
        "a": prefix
        + "SELECT DISTINCT ?a ?pname ?b WHERE {\n"
        + "  { SELECT ?a ?p ?b WHERE { "
        + _EDGES_ANY
        + " } }\n  "
        + _LABEL_OF_EDGE
        + f"  FILTER(?pname IN ({_quoted(labels.evaluated)}))\n"
        + "  { "
        + _typed("a", "alabel", list(labels.sources))
        + " }\n"
        + "  { "
        + _typed("b", "blabel", [labels.dataset])
        + " }\n"
        + "}",
        "b": prefix
        + "SELECT DISTINCT ?a ?b ?prov WHERE {\n"
        + sourced
        + "  "
        + _LABEL_OF_EDGE
        + f"  FILTER(?pname = {labels.compared_with!r})\n"
        + "  { "
        + _typed("a", "alabel", [labels.method])
        + " }\n"
        + "  { "
        + _typed("b", "blabel", [labels.method])
        + " }\n"
        + "}",
        "c": prefix
        + "SELECT DISTINCT ?m ?prov WHERE {\n"
        + sourced
        + "  { "
        + _typed("m", "mlabel", [labels.metric])
        + " }\n"
        + "  FILTER( ?m = ?a || ?m = ?b )\n"
        + "}",
    }


def local_name(term: Any) -> str:
    """The last path segment of an IRI or a literal, percent-decoded."""
    return unquote(str(term).replace("#", "/").rsplit("/", 1)[-1])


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


def sparql_answers(graph: Graph, labels: Labels) -> dict[str, set[tuple[str, ...]]]:
    """Run the three queries; the answers as normalised tuples."""
    queries = sparql_queries(labels)
    norm = contract.normalize
    answers: dict[str, set[tuple[str, ...]]] = {"a": set(), "b": set(), "c": set()}
    for row in graph.query(queries["a"]):
        answers["a"].add((norm(local_name(row.a)), local_name(row.pname), norm(local_name(row.b))))
    for row in graph.query(queries["b"]):
        paper = paper_from_provenance(row.prov)
        if paper:
            answers["b"].add((norm(local_name(row.a)), norm(local_name(row.b)), paper))
    for row in graph.query(queries["c"]):
        paper = paper_from_provenance(row.prov)
        if paper:
            answers["c"].add((paper, norm(local_name(row.m))))
    return answers


def rdf_shape(graph: Graph) -> dict[str, Any]:
    """What the RDF export looks like, for the report."""

    def is_paper(term: Any) -> bool:
        return isinstance(term, URIRef) and "/paper/" in str(term)

    return {
        "triples": len(graph),
        "paper_nodes": sum(1 for subject in set(graph.subjects()) if is_paper(subject)),
        "statements_touching_a_paper": sum(
            1 for subject, _, obj in graph if is_paper(subject) or is_paper(obj)
        ),
        "reified_statements": len(set(graph.subjects(RDF.type, RDF.Statement))),
    }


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
    sparql = sparql_answers(graph, labels)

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
        "rdf": rdf_shape(graph),
        "plan_subject": contract.normalize(aliases.key(PLAN_SUBJECT)),
    }


def _difference(only: set[tuple[str, ...]]) -> list[str]:
    return ["(" + ", ".join(part) + ")" for part in sorted(only)[:DIFFERENCE_EXAMPLES]]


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
    ]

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
            if question in ("b", "c") and not sparql and pandas:
                lines.append(
                    "The RDF side found no paper on any edge. It reads a paper or a sentence "
                    "attached to a reified (rdf:Statement) or n-ary edge node; see sanity.py."
                )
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
