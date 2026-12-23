"""The ``assertions.jsonl`` format: what every component writes.

Stdlib only, Python 3.8+. One JSON object per line, exactly the keys of
``ROW_KEYS``. Three kinds of row:

- ``entity``: one entity mention. ``subject`` is the surface text.
- ``relation``: one subject-predicate-object claim. ``predicate`` is a schema
  label or ``""`` when the component could not map its own label;
  ``raw_predicate`` is always the component's own output.
- ``coref``: one coreference link. ``subject`` is the mention, ``object`` the
  antecedent, which may sit in another sentence (``object_sent_id``).

Surface text means an exact substring of the sentence. Offsets are character
positions into that sentence and are optional; when they are present they are
checked against the sentence text.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Sequence

from .schema import Schema
from .sentences import ContractError

RECORD_TYPES = ("entity", "relation", "coref")

#: Every row has exactly these keys, in this order.
ROW_KEYS = (
    "record_type",
    "stack",
    "component",
    "paper_id",
    "sent_id",
    "subject",
    "subject_type",
    "subject_start",
    "subject_end",
    "subject_resolved",
    "predicate",
    "raw_predicate",
    "object",
    "object_type",
    "object_start",
    "object_end",
    "object_resolved",
    "object_sent_id",
    "score",
)

TEXT_KEYS = (
    "record_type",
    "stack",
    "component",
    "paper_id",
    "sent_id",
    "subject",
    "subject_type",
    "subject_resolved",
    "predicate",
    "raw_predicate",
    "object",
    "object_type",
    "object_resolved",
    "object_sent_id",
)
INT_KEYS = ("subject_start", "subject_end", "object_start", "object_end")
MAX_PROBLEMS_IN_MESSAGE = 20


def _blank_row(record_type: str) -> Dict[str, Any]:
    row: Dict[str, Any] = {key: "" for key in TEXT_KEYS}
    row["record_type"] = record_type
    for key in INT_KEYS:
        row[key] = None
    row["score"] = None
    return row


def _put_span(row: Dict[str, Any], prefix: str, start: Optional[int], end: Optional[int]) -> None:
    if (start is None) != (end is None):
        raise ValueError(f"{prefix}_start and {prefix}_end go together")
    if start is not None:
        row[f"{prefix}_start"] = int(start)
        row[f"{prefix}_end"] = int(end)


def entity(
    paper_id: str,
    sent_id: str,
    component: str,
    subject: str,
    subject_type: str = "",
    subject_start: Optional[int] = None,
    subject_end: Optional[int] = None,
) -> Dict[str, Any]:
    """One entity mention in one sentence."""
    row = _blank_row("entity")
    row["paper_id"] = paper_id
    row["sent_id"] = sent_id
    row["object_sent_id"] = sent_id
    row["component"] = component
    row["subject"] = subject
    row["subject_type"] = subject_type or ""
    _put_span(row, "subject", subject_start, subject_end)
    return row


def relation(
    paper_id: str,
    sent_id: str,
    component: str,
    subject: str,
    obj: str,
    predicate: str = "",
    raw_predicate: str = "",
    subject_type: str = "",
    object_type: str = "",
    score: Optional[float] = None,
    subject_resolved: str = "",
    object_resolved: str = "",
    subject_start: Optional[int] = None,
    subject_end: Optional[int] = None,
    object_start: Optional[int] = None,
    object_end: Optional[int] = None,
) -> Dict[str, Any]:
    """One subject-predicate-object claim in one sentence."""
    row = _blank_row("relation")
    row["paper_id"] = paper_id
    row["sent_id"] = sent_id
    row["object_sent_id"] = sent_id
    row["component"] = component
    row["subject"] = subject
    row["object"] = obj
    row["predicate"] = predicate or ""
    row["raw_predicate"] = raw_predicate or ""
    row["subject_type"] = subject_type or ""
    row["object_type"] = object_type or ""
    row["subject_resolved"] = subject_resolved or ""
    row["object_resolved"] = object_resolved or ""
    row["score"] = score
    _put_span(row, "subject", subject_start, subject_end)
    _put_span(row, "object", object_start, object_end)
    return row


def coref(
    paper_id: str,
    sent_id: str,
    component: str,
    mention: str,
    antecedent: str,
    object_sent_id: Optional[str] = None,
    subject_start: Optional[int] = None,
    subject_end: Optional[int] = None,
    object_start: Optional[int] = None,
    object_end: Optional[int] = None,
) -> Dict[str, Any]:
    """One coreference link: ``mention`` (this sentence) refers to
    ``antecedent`` (same sentence unless ``object_sent_id`` says otherwise)."""
    row = _blank_row("coref")
    row["paper_id"] = paper_id
    row["sent_id"] = sent_id
    row["object_sent_id"] = object_sent_id or sent_id
    row["component"] = component
    row["subject"] = mention
    row["object"] = antecedent
    _put_span(row, "subject", subject_start, subject_end)
    _put_span(row, "object", object_start, object_end)
    return row


def graph_subject(row: Dict[str, Any]) -> str:
    """The mention the graph uses: the coreference-resolved one if present."""
    return row.get("subject_resolved") or row["subject"]


def graph_object(row: Dict[str, Any]) -> str:
    """The mention the graph uses: the coreference-resolved one if present."""
    return row.get("object_resolved") or row["object"]


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_type(schema: Optional[Schema], label: str, field: str, problems: List[str]) -> None:
    if schema is not None and label and not schema.is_entity(label):
        problems.append(f"{field} {label!r} is not in the schema")


def _check_span(
    row: Dict[str, Any], prefix: str, sentence_text: Optional[str], problems: List[str]
) -> None:
    start = row[f"{prefix}_start"]
    end = row[f"{prefix}_end"]
    if start is None and end is None:
        return
    if start is None or end is None:
        problems.append(f"{prefix}_start and {prefix}_end go together")
        return
    if not 0 <= start < end:
        problems.append(f"{prefix} offsets must satisfy 0 <= start < end, got {start}:{end}")
        return
    if sentence_text is not None:
        if end > len(sentence_text):
            problems.append(f"{prefix} offsets run past the sentence")
        elif sentence_text[start:end] != row[prefix]:
            chosen = sentence_text[start:end]
            problems.append(f"{prefix} offsets select {chosen!r}, the row says {row[prefix]!r}")


def _check_surface(
    row: Dict[str, Any],
    field: str,
    prefix: str,
    sentence_text: Optional[str],
    problems: List[str],
) -> None:
    """Without offsets the surface text must be a substring of its sentence."""
    if (
        row[f"{prefix}_start"] is None
        and sentence_text is not None
        and row[field] not in sentence_text
    ):
        problems.append(
            f"{field} text {row[field]!r} is not in the sentence; "
            "give offsets or quote the sentence exactly"
        )


def validate_assertion(
    row: Any,
    sentences: Optional[Dict[str, str]] = None,
    schema: Optional[Schema] = None,
    require_stack: bool = False,
) -> List[str]:
    """Return every problem with one row. Empty list means valid.

    ``sentences`` is ``sent_id -> text``; pass it to check surface text and
    offsets. ``schema`` checks labels. ``require_stack`` is for rows the
    runner has stamped.
    """
    if not isinstance(row, dict):
        return ["row is not an object"]
    missing = [key for key in ROW_KEYS if key not in row]
    if missing:
        return [f"missing keys: {', '.join(missing)}"]
    problems: List[str] = []
    extra = sorted(set(row) - set(ROW_KEYS))
    if extra:
        problems.append(f"unknown keys: {', '.join(extra)}")
    for key in TEXT_KEYS:
        if not isinstance(row[key], str):
            problems.append(f"{key} must be a string")
    for key in INT_KEYS:
        if row[key] is not None and not _is_int(row[key]):
            problems.append(f"{key} must be an integer or null")
    score = row["score"]
    if score is not None and (
        isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= score <= 1
    ):
        problems.append(f"score must be null or a number from 0 to 1, got {score!r}")
    if problems:
        return problems

    record_type = row["record_type"]
    if record_type not in RECORD_TYPES:
        return [f"record_type {record_type!r} is not one of {', '.join(RECORD_TYPES)}"]
    for key in ("component", "paper_id", "sent_id"):
        if not row[key]:
            problems.append(f"{key} must not be empty")
    if require_stack and not row["stack"]:
        problems.append("stack must not be empty")
    if not row["object_sent_id"]:
        problems.append("object_sent_id must not be empty")
    _check_type(schema, row["subject_type"], "subject_type", problems)
    if not row["subject"]:
        problems.append("subject must not be empty")
    _check_type(schema, row["object_type"], "object_type", problems)

    text = None
    object_text = None
    if sentences is not None:
        text = sentences.get(row["sent_id"])
        if text is None:
            problems.append(f"unknown sent_id {row['sent_id']!r}")
        object_text = sentences.get(row["object_sent_id"])
        if object_text is None:
            problems.append(f"unknown object_sent_id {row['object_sent_id']!r}")

    _check_span(row, "subject", text, problems)
    _check_surface(row, "subject", "subject", text, problems)
    _check_span(row, "object", object_text, problems)

    if record_type in ("entity", "relation") and row["object_sent_id"] != row["sent_id"]:
        problems.append(f"object_sent_id must equal sent_id on {record_type} rows")
    if record_type == "entity":
        return problems
    if not row["object"]:
        problems.append("object must not be empty")

    if record_type == "coref":
        if row["predicate"] or row["raw_predicate"]:
            problems.append("predicate fields must be empty on coref rows")
        if row["score"] is not None:
            problems.append("score must be null on coref rows")
        _check_surface(row, "object", "object", object_text, problems)
        return problems

    if not row["raw_predicate"]:
        problems.append("raw_predicate must not be empty on relation rows")
    if row["predicate"] and schema is not None and not schema.is_relation(row["predicate"]):
        problems.append(f"predicate {row['predicate']!r} is not in the schema")
    _check_surface(row, "object", "object", text, problems)
    return problems


def validate_rows(
    rows: Sequence[Any],
    sentences: Optional[Dict[str, str]] = None,
    schema: Optional[Schema] = None,
    require_stack: bool = False,
) -> List[str]:
    """Validate many rows. Problems carry the row number, counting from 1."""
    problems: List[str] = []
    for number, row in enumerate(rows, start=1):
        for problem in validate_assertion(row, sentences, schema, require_stack):
            problems.append(f"row {number}: {problem}")
    return problems


def _fail(path: str, problems: List[str]) -> None:
    shown = problems[:MAX_PROBLEMS_IN_MESSAGE]
    message = f"{path}: {'; '.join(shown)}"
    more = len(problems) - len(shown)
    if more > 0:
        message += f"; and {more} more problems"
    raise ContractError(message)


def write_assertions(
    rows: Sequence[Dict[str, Any]],
    path: str,
    sentences: Optional[Dict[str, str]] = None,
    schema: Optional[Schema] = None,
    require_stack: bool = False,
) -> None:
    """Validate every row, then write ``assertions.jsonl``."""
    problems = validate_rows(rows, sentences, schema, require_stack)
    if problems:
        _fail(path, problems)
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            ordered = {key: row[key] for key in ROW_KEYS}
            handle.write(json.dumps(ordered, ensure_ascii=False))
            handle.write("\n")


def read_assertions(
    path: str,
    sentences: Optional[Dict[str, str]] = None,
    schema: Optional[Schema] = None,
    require_stack: bool = False,
) -> List[Dict[str, Any]]:
    """Read and validate ``assertions.jsonl``. Raises ``ContractError``."""
    rows: List[Any] = []
    problems: List[str] = []
    with open(path, encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except ValueError as error:
                problems.append(f"line {line_no} is not JSON: {error}")
    problems.extend(validate_rows(rows, sentences, schema, require_stack))
    if problems:
        _fail(path, problems)
    return rows  # type: ignore[return-value]


def summarize(rows: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    """Counts per record type, for logs."""
    counts = {record_type: 0 for record_type in RECORD_TYPES}
    for row in rows:
        if row.get("record_type") in counts:
            counts[row["record_type"]] += 1
    return counts
