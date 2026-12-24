"""Synthetic inputs for the evaluation tests.

Nothing here comes from a real paper: both papers are written for the tests,
and everything is built under ``tmp_path``.

The scenario that ``score_case`` writes was worked out by hand before the
code ran on it (``EXPECTED_SCORE`` holds the numbers):

    gold:      13 entity mentions, 6 relations, in the 5 scope sentences
    system:    13 entity mentions and 7 relations inside the scope
    entity     strict TP 8 FP 5 FN 5; lenient TP 12 FP 1 FN 1
    relation   strict TP 4 FP 3 FN 2; lenient TP 6 FP 1 FN 0
    label      5 of 6 lenient relation matches carry the gold predicate

The fixture schema and alias table are the test twins of schema v1.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import kgp_contract as c
import pyarrow as pa
import pyarrow.parquet as pq

from kgp.evaluation.cli import run

HERE = Path(__file__).resolve().parent
#: The contract's own synthetic paper and schema.
CONTRACT_FIXTURES = HERE.parent / "contract" / "tests" / "fixtures"

#: The test twin of ``schema/schema_v1.json`` as it stood on 2026-12-24,
#: copied verbatim rather than read: the tests must not change when the draft
#: schema is vetoed or edited. It is valid by the contract's rules. The long
#: description lines are the schema's own (hence ``noqa``).
SCHEMA: dict[str, Any] = {
    "schema_id": "v1",
    "entities": {
        "Concept": "A scientific idea, quantity or measure that the paper defines or studies, such as permutation entropy or an ordinal pattern.",  # noqa: E501
        "Dataset": "A named collection of data that experiments run on, such as sunspot numbers or a financial series.",  # noqa: E501
        "Domain": "A field or kind of system or signal the work applies to, such as financial time series or biomedical signals.",  # noqa: E501
        "Method": "A named technique, algorithm, model or procedure that computes or processes something, such as an LSTM.",  # noqa: E501
        "Metric": "A named quantity that scores a result, such as RMSE or accuracy.",
        "Parameter": "A setting that a method or measure is defined by, such as the embedding dimension or the time delay.",  # noqa: E501
        "Software": "A named tool, library or package, such as Python or scikit-learn.",
        "Task": "A problem that a method is applied to, such as forecasting or anomaly detection.",
    },
    "relations": {
        "applied-to": {
            "description": "A method or measure is applied to a domain or a kind of data, without a quantitative result being reported on it.",  # noqa: E501
            "subject": ["Concept", "Method"],
            "object": ["Dataset", "Domain"],
        },
        "compared-with": {
            "description": "A method or measure is compared with another method or measure.",
            "subject": ["Concept", "Method"],
            "object": ["Concept", "Method"],
        },
        "evaluated-on": {
            "description": "A method or measure is tested on a dataset, with a result reported.",
            "subject": ["Concept", "Method"],
            "object": ["Dataset"],
        },
        "measured-by": {
            "description": "The performance of a method or measure is scored with a metric.",
            "subject": ["Concept", "Method"],
            "object": ["Metric"],
        },
        "parameter-of": {
            "description": "A parameter that a method or measure is defined by.",
            "subject": ["Parameter"],
            "object": ["Concept", "Method"],
        },
        "uses": {
            "description": "A method uses a concept, method, metric, dataset or software as an ingredient.",  # noqa: E501
            "subject": ["Method"],
            "object": ["Concept", "Dataset", "Method", "Metric", "Software"],
        },
        "used-for": {
            "description": "A method or measure is applied to a task.",
            "subject": ["Concept", "Method"],
            "object": ["Task"],
        },
        "variant-of": {
            "description": "A variant or extension of a method or measure.",
            "subject": ["Concept", "Method"],
            "object": ["Concept", "Method"],
        },
    },
}


#: ``alias,canonical`` rows: the test twin of ``schema/aliases.csv``.
ALIASES: tuple[tuple[str, str], ...] = (
    ("pe", "permutation entropy"),
    ("sampen", "sample entropy"),
)

#: Sections and sentences of the gold paper ``A``.
SECTIONS_A = [
    ("ABS", "Abstract", None),
    ("SEC1", "Introduction", "1"),
    ("SEC2", "Related Work", "2"),
    ("SEC3", "Conclusions", "3"),
]
SENTENCES_A = [
    ("ABS", "title", "Permutation entropy for forecasting: a synthetic paper"),
    (
        "ABS",
        "abstract",
        "We apply weighted permutation entropy and sample entropy (SampEn) "
        "to time series forecasting.",
    ),
    (
        "ABS",
        "abstract",
        "Permutation entropy and sample entropy are evaluated on the sunspot dataset "
        "and on the lorenz dataset.",
    ),
    ("SEC1", "heading", "Introduction"),
    ("SEC1", "prose", "Permutation entropy depends on the embedding dimension and on the delay."),
    ("SEC1", "prose", "Permutation entropy is compared with sample entropy on the lorenz dataset."),
    ("SEC1", "prose", "PE is fast, and weighted PE is robust."),
    ("SEC2", "prose", "Bandt and Pompe introduced permutation entropy."),
    ("SEC3", "prose", "We measured forecast error with the rmse."),
    ("SEC3", "caption", "Figure 1: entropy against length."),
    ("SEC3", "reference", "Bandt C, Pompe B. 2002. Permutation entropy."),
]
#: The text of each sentence of paper A, by sentence id.
TEXT_A = {f"a-S{index:04d}": text for index, (_, _, text) in enumerate(SENTENCES_A, start=1)}
#: The in-scope sentences of paper A, by the contract's rule.
SCOPE_A = ["a-S0002", "a-S0003", "a-S0005", "a-S0006", "a-S0007"]

SECTIONS_B = [("ABS", "Abstract", None), ("SEC1", "Experiments", "1")]
SENTENCES_B = [
    ("ABS", "title", "A second synthetic paper"),
    ("ABS", "abstract", "Support vector machines forecast the lorenz dataset."),
    ("SEC1", "prose", "The rmse is reported for support vector machines."),
]

#: Gold rows of paper A: sentence, subject, type, relation, object, type.
GOLD_A = [
    ("a-S0002", "weighted permutation entropy", "Concept", "", "", ""),
    ("a-S0002", "sample entropy", "Concept", "", "", ""),
    ("a-S0003", "Permutation entropy", "Concept", "evaluated-on", "sunspot dataset", "Dataset"),
    ("a-S0003", "sample entropy", "Concept", "evaluated-on", "lorenz dataset", "Dataset"),
    (
        "a-S0005",
        "embedding dimension",
        "Parameter",
        "parameter-of",
        "Permutation entropy",
        "Concept",
    ),
    ("a-S0005", "delay", "Parameter", "parameter-of", "Permutation entropy", "Concept"),
    ("a-S0006", "Permutation entropy", "Method", "compared-with", "sample entropy", "Method"),
    ("a-S0007", "PE", "Concept", "", "", ""),
    ("a-S0007", "weighted PE", "Concept", "variant-of", "PE", "Concept"),
]

#: System rows of experiment ``e1`` on paper A that sit inside the scope.
ENTITIES_A = [
    ("a-S0002", "permutation entropy", "Concept"),  # lenient only: weighted
    ("a-S0002", "SampEn", "Concept"),  # alias of sample entropy
    ("a-S0002", "time series forecasting", "Task"),  # not in the gold
    ("a-S0003", "Permutation entropy", "Dataset"),  # right key, wrong type
    ("a-S0003", "sunspot dataset", "Dataset"),
    ("a-S0003", "lorenz dataset", "Concept"),  # right key, wrong type
    ("a-S0005", "embedding dimension", "Parameter"),
    ("a-S0005", "delay", "Parameter"),
    ("a-S0005", "Permutation entropy", "Method"),  # right key, wrong type
    ("a-S0006", "Permutation entropy", "Method"),
    ("a-S0006", "sample entropy", "Method"),
    ("a-S0007", "PE", "Concept"),
    ("a-S0007", "weighted PE", "Concept"),
]
#: The second "PE" of sentence 7, as its own row: one mention after collapsing.
ENTITIES_A_TWICE = ("a-S0007", "PE", "Concept")
RELATIONS_A = [
    ("a-S0003", "Permutation entropy", "Concept", "evaluated-on", "sunspot dataset", "Dataset"),
    ("a-S0003", "sample entropy", "Concept", "", "lorenz dataset", "Dataset"),  # no label
    (
        "a-S0005",
        "embedding dimension",
        "Parameter",
        "parameter-of",
        "Permutation entropy",
        "Concept",
    ),
    ("a-S0005", "delay", "Parameter", "parameter-of", "Permutation entropy", "Method"),
    ("a-S0006", "Permutation entropy", "Method", "compared-with", "sample entropy", "Method"),
    ("a-S0006", "sample entropy", "Method", "variant-of", "Permutation entropy", "Method"),
    ("a-S0007", "weighted PE", "Concept", "variant-of", "PE", "Concept"),
]
#: Rows outside the scope: the Related Work and Conclusions sentences, and paper B.
ENTITIES_OUTSIDE = [
    ("a-S0008", "permutation entropy", "Concept"),
    ("a-S0009", "forecast error", "Metric"),
]
RELATIONS_OUTSIDE = [
    ("a-S0008", "permutation entropy", "Concept", "used-for", "Pompe", "Method"),
]
ENTITIES_B = [("b-S0002", "Support vector machines", "Method"), ("b-S0003", "rmse", "Metric")]
RELATIONS_B = [("b-S0003", "support vector machines", "Method", "measured-by", "rmse", "Metric")]

EXPECTED_SCORE: dict[str, Any] = {
    "gold_mentions": {"entity": 13, "relation": 6},
    "system_mentions_in_scope": {"entity": 13, "relation": 7},
    "system_rows": {"entity_and_relation": 27, "outside_scope": 6},
    "entity": {"strict": (8, 5, 5), "lenient": (12, 1, 1)},
    "relation": {"strict": (4, 3, 2), "lenient": (6, 1, 0)},
    "label": (5, 6),
    "ambiguous": 2,
}


# ------------------------------------------------------------------ writers


def write_json(path: Path, document: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    return path


def write_parquet(path: Path, rows: Sequence[dict[str, Any]]) -> Path:
    """A parquet file with exact types: ints stay ints, nulls stay null.

    ``pa.Table.from_pylist`` reads its schema from the first row alone and
    drops every key only later rows have, so the columns are collected from
    all rows first."""
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for row in rows:
        keys.extend(key for key in row if key not in keys)
    complete = [{key: row.get(key) for key in keys} for row in rows]
    table = pa.Table.from_pylist(complete) if complete else pa.table({})
    pq.write_table(table, path)
    return path


def write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def make_repo(
    root: Path,
    experiments: Sequence[str] = ("e1",),
    schema: dict[str, Any] | None = None,
    aliases: Sequence[tuple[str, str]] = ALIASES,
) -> Path:
    """A repository skeleton: schema, aliases, experiment files, stack health."""
    root = Path(root)
    write_json(root / "schema" / "schema_v1.json", SCHEMA if schema is None else schema)
    lines = ["alias,canonical"] + [f"{alias},{canonical}" for alias, canonical in aliases]
    write_text(root / "schema" / "aliases.csv", "\n".join(lines) + "\n")
    for name in experiments:
        write_text(
            root / "experiments" / f"{name}.yaml",
            f"experiment: {name}\n"
            f'title: "synthetic {name}"\n'
            "schema: schema/schema_v1.json\n"
            "cleanup:\n"
            "  aliases: schema/aliases.csv\n",
        )
    return root


def write_paper(
    root: Path,
    paper_id: str,
    sections: Sequence[tuple[str, str, str | None]],
    sentences: Sequence[tuple[str, str, str]],
) -> dict[str, Any]:
    """A valid ``sentences.json`` written through ``kgp_contract``."""
    doc = c.new_document(paper_id, f"Paper {paper_id}", f"{paper_id}.pdf", "hand-written", "0")
    for section_id, name, number in sections:
        c.add_section(doc, section_id, name, number)
    for section_id, kind, text in sentences:
        c.add_sentence(doc, section_id, kind, text)
    c.write_sentences(doc, str(Path(root) / "text" / f"{paper_id}.sentences.json"))
    return doc


def write_gold(root: Path, rows: Sequence[Sequence[str]], paper_id: str = "a") -> Path:
    """``gold/<paper_id>.gold.csv`` straight from rows (as gold-import would)."""
    path = Path(root) / "gold" / f"{paper_id}.gold.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            [
                "paper_id",
                "sent_id",
                "subject",
                "subject_type",
                "relation",
                "object",
                "object_type",
                "note",
            ]
        )
        writer.writerows([list(row) + [""] * (8 - len(row)) for row in rows])
    return path


def write_scope(root: Path, paper_id: str, sent_ids: Iterable[str]) -> Path:
    return write_text(
        Path(root) / "gold" / f"{paper_id}.scope.txt", "".join(f"{s}\n" for s in sent_ids)
    )


def assertion_rows(
    doc: dict[str, Any],
    schema: c.Schema,
    stack: str,
    entities: Sequence[tuple[str, str, str]],
    relations: Sequence[tuple[str, str, str, str, str, str]],
    corefs: Sequence[tuple[str, str, str, str]] = (),
) -> list[dict[str, Any]]:
    """Contract rows for one paper, validated, with ``stack`` filled.

    ``entities``: (sent_id, text, type). ``relations``: (sent_id, subject,
    subject_type, predicate, object, object_type); an empty predicate gets a
    raw phrase. ``corefs``: (sent_id, mention, antecedent, antecedent sent).
    """
    index = c.sentence_index(doc)
    paper_id = doc["paper_id"]
    rows: list[dict[str, Any]] = []
    for sent_id, text, kind in entities:
        rows.append(c.entity(paper_id, sent_id, "ner", text, kind))
    for sent_id, subject, subject_type, predicate, obj, object_type in relations:
        rows.append(
            c.relation(
                paper_id,
                sent_id,
                "rel",
                subject,
                obj,
                predicate,
                "raw phrase",
                subject_type,
                object_type,
            )
        )
    for sent_id, mention, antecedent, antecedent_sent in corefs:
        rows.append(c.coref(paper_id, sent_id, "coref", mention, antecedent, antecedent_sent))
    problems = c.validate_rows(rows, index, schema)
    if problems:
        raise AssertionError("synthetic rows break the contract: " + "; ".join(problems))
    for row in rows:
        row["stack"] = stack
    return rows


def write_assertions(root: Path, experiment: str, rows: Sequence[dict[str, Any]]) -> Path:
    """``assertions.parquet``. An empty run still has the contract's columns."""
    path = Path(root) / "out" / experiment / "assertions.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        pq.write_table(
            pa.Table.from_pydict({key: pa.array([], type=pa.string()) for key in c.ROW_KEYS}), path
        )
        return path
    return write_parquet(path, rows)


def write_entities(
    root: Path,
    experiment: str,
    items: Sequence[tuple[str, str]],
    columns: Sequence[str] = ("key", "type"),
) -> Path:
    """``entities.parquet`` from (key, type) pairs. ``columns`` renames them,
    to exercise the defensive reader."""
    return write_parquet(
        Path(root) / "out" / experiment / "entities.parquet",
        [{columns[0]: key, columns[1]: kind} for key, kind in items],
    )


def write_triples(
    root: Path,
    experiment: str,
    rows: Sequence[dict[str, Any]],
    rename: dict[str, str] | None = None,
) -> Path:
    """``triples.parquet`` from dictionaries with the primary column names
    (subject_key, predicate, object_key, subject_type, object_type, paper_ids,
    sent_ids). ``rename`` maps a primary name to another spelling."""
    rename = rename or {}
    table = []
    for row in rows:
        table.append({rename.get(key, key): value for key, value in row.items()})
    return write_parquet(Path(root) / "out" / experiment / "triples.parquet", table)


def write_run_report(root: Path, experiment: str, report: dict[str, Any]) -> Path:
    return write_json(Path(root) / "out" / experiment / "run_report.json", report)


@dataclass
class Completed:
    code: int
    out: str
    err: str


def run_cli(args: Sequence[str], root: Path, capsys: Any) -> Completed:
    """Run ``kgp-eval`` against ``root`` and capture what it printed."""
    code = run([*args, "--root", str(root)])
    captured = capsys.readouterr()
    return Completed(code, captured.out, captured.err)


def triples_of(rows: Sequence[dict[str, Any]]) -> list[tuple[str, str, str]]:
    return [(r["subject_key"], r["predicate"], r["object_key"]) for r in rows]


def score_case(
    root: Path,
    aliases: Sequence[tuple[str, str]] = ALIASES,
    outside: bool = True,
    gold_extra: Sequence[Sequence[str]] = (),
) -> Path:
    """The scoring scenario: two papers, gold for one, one experiment.

    ``outside`` adds the system rows that sit outside the scope (other
    sentences, and paper B, which has no gold file); ``gold_extra`` adds gold
    rows of paper A. What the experiment found is in the module constants;
    the numbers to expect are ``EXPECTED_SCORE``. Returns the root."""
    root = Path(root)
    make_repo(root, ("e1",), aliases=aliases)
    schema = c.load_schema(str(root / "schema" / "schema_v1.json"))
    doc_a = write_paper(root, "a", SECTIONS_A, SENTENCES_A)
    write_paper(root, "b", SECTIONS_B, SENTENCES_B)
    write_scope(root, "a", SCOPE_A)
    write_gold(root, [("a", *row) for row in GOLD_A] + [("a", *row) for row in gold_extra])

    entities = list(ENTITIES_A) + (list(ENTITIES_OUTSIDE) if outside else [])
    relations = list(RELATIONS_A) + (list(RELATIONS_OUTSIDE) if outside else [])
    rows = assertion_rows(doc_a, schema, "e1", entities, relations)
    text = doc_a["sentences"][6]["text"]
    second = text.index("PE", 1)
    rows.append(c.entity("a", "a-S0007", "ner", "PE", "Concept", second, second + 2))
    rows[-1]["stack"] = "e1"
    if outside:
        doc_b = c.load_sentences(str(root / "text" / "b.sentences.json"))
        rows.extend(assertion_rows(doc_b, schema, "e1", ENTITIES_B, RELATIONS_B))
    write_assertions(root, "e1", rows)
    return root
