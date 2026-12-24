"""Reading the parquet tables the harness writes, without assuming column names.

The harness that writes ``triples.parquet`` and ``entities.parquet`` is built
in parallel with this package, so each field is resolved from a list of
candidate column names. These are the columns the evaluation relies on.

``assertions.parquet``: the contract's row keys, by their exact names
(section 2 of ``contract/README.md``):
    record_type, paper_id, sent_id, subject, subject_type, subject_resolved,
    predicate, object, object_type, object_resolved

``entities.parquet`` (``ENTITY_FIELDS``):
    key      key | entity_key | entity | canonical_key | canonical | id | uri
             | subject_key | subject | mention_key | label_key
    type     type | entity_type | subject_type | label | type_label
    display  display | display_text | surface | canonical_display | mention
             | name | text | subject        (optional; a readable spelling)

``triples.parquet`` (``TRIPLE_FIELDS``):
    subject_key  subject_key | subject_canonical_key | subject_canonical
                 | canonical_subject | subject_uri | subject | subj | s
    object_key   object_key | object_canonical_key | object_canonical
                 | canonical_object | object_uri | object | obj | o
    predicate    predicate | relation | rel | label | edge | p
    subject_type subject_type | subject_entity_type | stype      (optional)
    object_type  object_type | object_entity_type | otype       (optional)
    papers       paper_ids | paper_id | papers | paper           (optional)
    sentences    sent_ids | sent_id | sentence_ids | sentence_id
                 | sentences | sentence | evidence | provenance | support
                                                                (optional)

Names match ignoring case, underscores and hyphens, so ``sentId`` and
``sent_id`` are one column. A list column may also hold one string with
separators (``a|b`` or ``a, b``). Whatever column carries a key, the value is
reduced once more with ``AliasTable.key`` by the caller, so a table that
stores canonical spellings instead of keys reads the same as one that stores
keys. When a triple has sentence ids but no paper column, its papers come
from the sentence ids (``<paper_id>-S0001``).

A missing required column is an ``InvalidInput`` naming the file, the columns
it has and the names that were looked for.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .errors import InvalidInput, MissingInput

_Split = re.compile(r"[,;|\s]+")
_SentId = re.compile(r"^(?P<paper>.+)-S\d{4,}$")


def _skeleton(name: str) -> str:
    """``sent_id``, ``sentId`` and ``Sent-ID`` all give ``sentid``."""
    return re.sub(r"[^a-z0-9]", "", name.casefold())


def _normalise(value: Any) -> Any:
    """Plain Python values: null as ``None``, lists as lists."""
    if value is None or value is pd.NA:
        return None
    if isinstance(value, float) and value != value:  # NaN
        return None
    if isinstance(value, np.ndarray):
        return [_normalise(item) for item in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [_normalise(item) for item in value]
    if isinstance(value, dict):
        return {key: _normalise(item) for key, item in value.items()}
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    if isinstance(value, np.generic):
        return _normalise(value.item())
    return value


def text(value: Any) -> str:
    """A cell as a string. Null is ``""``; a number prints without a trailing
    ``.0``; a list is joined with ``|``."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return str(int(value)) if value.is_integer() else repr(value)
    if isinstance(value, (list, tuple)):
        return "|".join(text(item) for item in value)
    if isinstance(value, dict):
        return "|".join(f"{key}={text(item)}" for key, item in value.items())
    return str(value)


def to_int(value: Any) -> int | None:
    """An integer cell, or ``None``. ``6.0`` from a nullable column is 6."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    try:
        return int(str(value).strip())
    except ValueError:
        return None


def strings(value: Any) -> list[str]:
    """A cell that holds ids: a list, a struct list, or a separated string."""
    if value is None:
        return []
    if isinstance(value, dict):
        for key in ("sent_id", "sentence_id", "paper_id", "id"):
            if value.get(key) is not None:
                return [text(value[key]).strip()]
        return []
    if isinstance(value, (list, tuple, np.ndarray)):
        found: list[str] = []
        for item in value:
            found.extend(strings(item))
        return found
    if isinstance(value, str):
        return [part for part in _Split.split(value.strip()) if part]
    return [str(value).strip()]


def clean(value: Any) -> str:
    """A cell as the evaluation compares it: stripped, null as ``""``."""
    return text(value).strip()


def paper_of(sent_id: str) -> str | None:
    """The paper a sentence id belongs to, or ``None`` if it is not one."""
    match = _SentId.match(sent_id)
    return match.group("paper") if match else None


ASSERTION_FIELDS: dict[str, tuple[str, ...]] = {
    "record_type": ("record_type",),
    "paper_id": ("paper_id",),
    "sent_id": ("sent_id",),
    "subject": ("subject",),
    "subject_type": ("subject_type",),
    "subject_resolved": ("subject_resolved",),
    "predicate": ("predicate",),
    "object": ("object",),
    "object_type": ("object_type",),
    "object_resolved": ("object_resolved",),
}

ENTITY_FIELDS: dict[str, tuple[str, ...]] = {
    "key": (
        "key",
        "entity_key",
        "entity",
        "canonical_key",
        "canonical",
        "id",
        "uri",
        "subject_key",
        "subject",
        "mention_key",
        "label_key",
    ),
    "type": ("type", "entity_type", "subject_type", "label", "type_label"),
    "display": (
        "display",
        "display_text",
        "surface",
        "canonical_display",
        "mention",
        "name",
        "text",
        "subject",
    ),
}

TRIPLE_FIELDS: dict[str, tuple[str, ...]] = {
    "subject_key": (
        "subject_key",
        "subject_canonical_key",
        "subject_canonical",
        "canonical_subject",
        "subject_uri",
        "subject",
        "subj",
        "s",
    ),
    "object_key": (
        "object_key",
        "object_canonical_key",
        "object_canonical",
        "canonical_object",
        "object_uri",
        "object",
        "obj",
        "o",
    ),
    "predicate": ("predicate", "relation", "rel", "label", "edge", "p"),
    "subject_type": ("subject_type", "subject_entity_type", "stype"),
    "object_type": ("object_type", "object_entity_type", "otype"),
    "papers": ("paper_ids", "paper_id", "papers", "paper"),
    "sentences": (
        "sent_ids",
        "sent_id",
        "sentence_ids",
        "sentence_id",
        "sentences",
        "sentence",
        "evidence",
        "provenance",
        "support",
    ),
}


@dataclass
class Table:
    """A parquet table as a list of row dictionaries, plus its columns."""

    path: Path
    columns: list[str]
    rows: list[dict[str, Any]]
    _by_skeleton: dict[str, str] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        for name in self.columns:
            self._by_skeleton.setdefault(_skeleton(name), name)

    def find(self, candidates: Sequence[str], exclude: Iterable[str] = ()) -> str | None:
        """The first candidate that is a column of this table."""
        taken = {_skeleton(name) for name in exclude}
        for candidate in candidates:
            skeleton = _skeleton(candidate)
            if skeleton in self._by_skeleton and skeleton not in taken:
                return self._by_skeleton[skeleton]
        return None

    def need(self, name: str, candidates: Sequence[str]) -> str:
        """Like ``find``; a missing column is an ``InvalidInput``."""
        column = self.find(candidates)
        if column is None:
            raise InvalidInput(
                self.path,
                f"no column for '{name}'; looked for {', '.join(candidates)}; "
                f"columns are {', '.join(self.columns) or '(none)'}",
            )
        return column


@dataclass
class EntityTable:
    """``entities.parquet``: type, a readable spelling and the row count of
    each canonical key."""

    path: Path
    types: dict[str, str]
    displays: dict[str, str]
    counts: dict[str, int]


@dataclass(frozen=True)
class Triple:
    """One row of ``triples.parquet``: a canonical relation and where it
    comes from."""

    subject: str
    predicate: str
    object: str
    subject_type: str
    object_type: str
    papers: tuple[str, ...]
    sentences: tuple[str, ...]

    @property
    def key(self) -> tuple[str, str, str]:
        """The identity used across experiments: keys and edge label."""
        return (self.subject, self.predicate, self.object)


@dataclass
class TripleTable:
    path: Path
    columns: list[str]
    triples: list[Triple]
    #: Rows without an edge label. They are not facts and are left out.
    unlabeled: int = 0
    #: Whether the table said which paper, and which sentence, a triple is from.
    has_papers: bool = False
    has_sentences: bool = False


def read_table(path: Path, what: str = "") -> Table:
    """Read a parquet file with pandas. A missing file is ``MissingInput``;
    one that cannot be read is ``InvalidInput``."""
    if not path.is_file():
        if path.exists():
            raise InvalidInput(path, "not a regular file")
        raise MissingInput(path, what)
    try:
        frame = pd.read_parquet(path, dtype_backend="pyarrow")
        records = frame.to_dict("records")
    except Exception as error:  # pyarrow raises several unrelated types
        raise InvalidInput(path, f"cannot be read as parquet: {error}") from error
    rows = [{key: _normalise(value) for key, value in record.items()} for record in records]
    return Table(path, [str(name) for name in frame.columns], rows)


def resolve(
    table: Table, fields: dict[str, tuple[str, ...]], required: Sequence[str]
) -> dict[str, str]:
    """Map each field to its column. A required field that is missing raises;
    an optional one is left out, so a caller writes ``columns.get("papers")``."""
    columns: dict[str, str] = {}
    for name, candidates in fields.items():
        column = table.find(candidates, exclude=columns.values())
        if column is None and name in required:
            table.need(name, candidates)
        if column is not None:
            columns[name] = column
    return columns


def read_assertions(
    path: Path, required: Sequence[str] | None = None
) -> tuple[Table, dict[str, str]]:
    """``assertions.parquet`` with the contract's row keys resolved. Every key
    is required unless ``required`` names the ones the caller reads."""
    table = read_table(path, "the assertion rows of the experiment")
    return table, resolve(table, ASSERTION_FIELDS, tuple(required or ASSERTION_FIELDS))


def read_entity_table(path: Path, aliases: Any) -> EntityTable:
    """Read ``entities.parquet``, keyed by ``aliases.key(<key column>)``.
    Rows that share a key keep the first type and add to the count."""
    table = read_table(path, "the entity table of the experiment")
    columns = resolve(table, ENTITY_FIELDS, ("key", "type"))
    key_col, type_col = columns["key"], columns["type"]
    display_col = columns.get("display")
    types: dict[str, str] = {}
    displays: dict[str, str] = {}
    counts: dict[str, int] = {}
    for row in table.rows:
        raw = clean(row.get(key_col))
        key = aliases.key(raw)
        if not key:
            continue
        counts[key] = counts.get(key, 0) + 1
        if key not in types:
            types[key] = clean(row.get(type_col))
            displays[key] = clean(row.get(display_col)) if display_col else raw
    return EntityTable(path, types, displays, counts)


def display_of(key: str, aliases: Any, displays: dict[str, str] | None = None) -> str:
    """A readable spelling for a key: what the alias table lists as canonical,
    else what ``entities.parquet`` shows, else the key itself."""
    return aliases.display(key) or (displays or {}).get(key) or key


def read_triples(
    path: Path, aliases: Any, entity_types: dict[str, str] | None = None
) -> TripleTable:
    """Read ``triples.parquet``.

    Endpoint types come from the row when the table has them, else from
    ``entity_types`` (``EntityTable.types``), else are ``""``.
    """
    table = read_table(path, "the triple table of the experiment")
    columns = resolve(table, TRIPLE_FIELDS, ("subject_key", "predicate", "object_key"))
    known = entity_types or {}
    triples: list[Triple] = []
    unlabeled = 0
    for row in table.rows:
        subject = aliases.key(clean(row.get(columns["subject_key"])))
        predicate = clean(row.get(columns["predicate"]))
        obj = aliases.key(clean(row.get(columns["object_key"])))
        if not subject or not predicate or not obj:
            unlabeled += 1
            continue
        sentences = tuple(
            sent for sent in strings(row.get(columns.get("sentences"))) if paper_of(sent)
        )
        papers = tuple(dict.fromkeys(strings(row.get(columns.get("papers")))))
        if not papers:
            papers = tuple(dict.fromkeys(p for p in map(paper_of, sentences) if p))
        subject_type = clean(row.get(columns.get("subject_type"))) or known.get(subject, "")
        object_type = clean(row.get(columns.get("object_type"))) or known.get(obj, "")
        triples.append(
            Triple(subject, predicate, obj, subject_type, object_type, papers, sentences)
        )
    return TripleTable(
        path,
        list(table.columns),
        triples,
        unlabeled,
        "papers" in columns,
        "sentences" in columns,
    )
