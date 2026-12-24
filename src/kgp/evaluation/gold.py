"""``scope`` and ``gold-import``: the marking sheet, and what comes back.

``kgp-eval scope --paper ID`` writes three files:

- ``gold/<ID>.scope.txt``: ``kgp_contract.scope_ids(doc)``, one per line
- ``gold/sheets/<ID>.xlsx``: one row per in-scope sentence, with the columns
  ``paper_id, sent_id, section, sentence, subject, subject_type, relation,
  object, object_type, note``. The first four are filled in and locked; the
  human fills the rest. Drop-downs on the two type columns and on the
  relation column hold the schema's labels. A second sheet, ``labels``, lists
  every label with its description.
- ``gold/sheets/<ID>.csv``: the same rows, for a text editor

A sheet that already exists is not replaced without ``--force``: it may hold
hours of marking. A scope file is replaced silently only when its content is
unchanged; it is never changed behind an existing gold file.

``kgp-eval gold-import --sheet PATH`` reads the filled sheet and writes
``gold/<ID>.gold.csv`` without the sentence text. Every row is checked, and
the first bad one stops nothing: all bad rows are reported with their line
number (the header is line 1) and nothing is written. A row is bad when:

- ``paper_id`` is not the sheet's paper (blank is filled in)
- ``sent_id`` is not in ``text/<ID>.sentences.json``, or outside the scope
- the ``sentence`` cell differs from the parsed paper
- ``subject`` is empty, or not an exact substring of its sentence
- ``subject_type`` or ``object_type`` is not a schema entity label (an entity
  row must be typed)
- ``relation`` is set but not a schema relation label, or has no ``object``,
  or the ``object`` is not in the sentence
- an entity cell with ``=`` is not a well-formed reference (below)

A reference is rule 3 of the marking guide: when a sentence says "it", "this
method" or "this dataset", the human writes the phrase as the sentence spells
it, an equals sign, then the entity as the paper names it elsewhere, as in
``this dataset=Panoradio data set``. The phrase before the first ``=`` must
be an exact substring of the sentence and the referent after it must not be
empty. The referent need not appear in the sentence. It is written to the
gold file as it is; the scorer matches on the referent.
- ``relation`` is empty but ``object`` or ``object_type`` is filled

A relation whose endpoint types break the schema's expectation (for example a
``Concept`` where ``used-for`` wants a ``Method``) is a warning, not an error:
the human, not the schema, is the authority on what the paper says.

Rows with all five marking cells empty are unmarked and skipped.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import kgp_contract as contract

from . import paths, xlsx
from .errors import InvalidInput
from .matching import locate, split_reference
from .paths import Repo, check_paper_id, load_scope_ids, load_sentences, require_file
from .xlsx import Column

SCOPE_COLUMNS: tuple[Column, ...] = (
    Column("paper_id", width=16, locked=True),
    Column("sent_id", width=24, locked=True),
    Column("section", width=16, locked=True),
    Column("sentence", width=90, locked=True, wrap=True),
    Column("subject", width=22),
    Column("subject_type", width=16),
    Column("relation", width=16),
    Column("object", width=22),
    Column("object_type", width=16),
    Column("note", width=24),
)
#: The columns the human fills.
MARKING = ("subject", "subject_type", "relation", "object", "object_type")
#: The gold file: the sheet without ``section`` and ``sentence``.
GOLD_COLUMNS = (
    "paper_id",
    "sent_id",
    "subject",
    "subject_type",
    "relation",
    "object",
    "object_type",
    "note",
)


@dataclass
class ScopeResult:
    scope_path: Path
    sheet_path: Path
    csv_path: Path
    scope: list[str]
    notes: list[str] = field(default_factory=list)


@dataclass
class ImportResult:
    gold_path: Path
    scope: int
    marked_sentences: int
    entity_rows: int
    relation_rows: int
    mentions: int
    per_type: dict[str, int]
    per_relation: dict[str, int]
    warnings: list[str] = field(default_factory=list)


class GoldProblems(InvalidInput):
    """Rows of a filled sheet that cannot go into gold. ``problems`` carries
    one line per bad row; nothing is written."""

    def __init__(self, path: Path, problems: list[str]) -> None:
        self.problems = problems
        shown = "\n".join(f"  line {line}" for line in problems)
        super().__init__(path, f"{len(problems)} bad row(s); nothing was written\n{shown}")


def labels_sheet(schema: contract.Schema) -> tuple[str, list[str], list[list[str]], list[float]]:
    """The ``labels`` sheet: every entity and relation label with its
    description, and what each relation expects of its endpoints."""
    rows = []
    for label, description in schema.entities.items():
        rows.append([label, "entity", description, "", ""])
    for label, definition in schema.relations.items():
        rows.append(
            [
                label,
                "relation",
                definition.get("description", ""),
                " or ".join(definition.get("subject") or []) or "any type",
                " or ".join(definition.get("object") or []) or "any type",
            ]
        )
    return (
        "labels",
        ["label", "kind", "description", "subject types", "object types"],
        rows,
        [
            18,
            12,
            70,
            24,
            24,
        ],
    )


def scope_columns(schema: contract.Schema) -> tuple[Column, ...]:
    """The sheet columns, with the schema's labels on the three drop-downs."""
    columns = []
    for column in SCOPE_COLUMNS:
        if column.name == "subject_type" or column.name == "object_type":
            columns.append(
                Column(
                    column.name,
                    width=column.width,
                    choices=tuple(schema.entity_labels),
                )
            )
        elif column.name == "relation":
            columns.append(
                Column(
                    column.name,
                    width=column.width,
                    choices=tuple(schema.relation_labels),
                )
            )
        else:
            columns.append(column)
    return tuple(columns)


def build_scope(
    repo: Repo,
    paper_id: str,
    schema: contract.Schema,
    out_dir: Path | None = None,
    force: bool = False,
) -> ScopeResult:
    """Write the scope file and the sheet of one paper (see the module)."""
    check_paper_id(paper_id)
    doc = load_sentences(repo, paper_id)
    scope = contract.scope_ids(doc)

    base = out_dir if out_dir is not None else repo.path("gold")
    scope_path = base / f"{paper_id}.scope.txt"
    sheet_path = base / "sheets" / f"{paper_id}.xlsx"
    csv_path = sheet_path.with_suffix(".csv")
    notes: list[str] = []

    if sheet_path.exists() and not force:
        raise InvalidInput(
            sheet_path,
            "already exists and may hold marking; pass --force to rebuild it",
        )

    if scope_path.is_file():
        old = load_scope_ids(scope_path)
        if old != scope:
            if repo.gold_path(paper_id).is_file():
                raise InvalidInput(
                    scope_path,
                    "would change, and gold/"
                    f"{paper_id}.gold.csv refers to the old sentence ids; "
                    "re-parse into a new paper id instead",
                )
            notes.append(
                f"{repo.rel(scope_path)} changed: {len(old)} ids before, "
                f"{len(scope)} now ({len(set(old) - set(scope))} gone, "
                f"{len(set(scope) - set(old))} new)"
            )

    names = {section["section_id"]: section.get("name") for section in doc["sections"]}
    sentences = {sentence["sent_id"]: sentence for sentence in doc["sentences"]}
    rows = []
    for sent_id in scope:
        sentence = sentences[sent_id]
        section_id = sentence.get("section_id")
        section = names.get(section_id) or section_id or ""
        rows.append([paper_id, sent_id, section, sentence["text"], "", "", "", "", "", ""])

    scope_path.parent.mkdir(parents=True, exist_ok=True)
    with open(scope_path, "w", encoding="utf-8") as handle:
        handle.write("".join(f"{sent_id}\n" for sent_id in scope))
    xlsx.write_sheet(
        sheet_path,
        scope_columns(schema),
        rows,
        title="gold",
        spare_rows=max(len(rows), 25),
        freeze="E2",
        extra_sheets=[labels_sheet(schema)],
    )
    return ScopeResult(scope_path, sheet_path, csv_path, scope, notes)


def check_entity_cell(
    cell: str, sentence: str | None, field: str, line: int
) -> tuple[list[str], list[str]]:
    """One entity cell against its sentence: the problems, and the warnings.

    A plain cell must be an exact substring of the sentence; one that occurs
    more than once is a warning, not a problem. A reference ``phrase=referent``
    (rule 3 of the marking guide) needs a phrase that is an exact substring
    of the sentence and a referent after the ``=``. The referent is the entity
    as the paper names it elsewhere, so it is not looked for here. The first
    ``=`` in a cell always starts a reference."""
    phrase, referent = split_reference(cell)
    if referent is None:
        if "=" in cell:
            return [f"{field} {cell!r} has an equals sign but names no referent after it"], []
        if sentence is None:
            return [], []
        span = locate(sentence, cell)
        if not span.occurrences:
            return [f"{field} {cell!r} is not in the sentence"], []
        if span.occurrences > 1:
            return [], [
                f"line {line}: {field} {cell!r} occurs {span.occurrences} times; the first is used"
            ]
        return [], []
    if not phrase:
        return [f"{field} {cell!r} has no phrase before '='"], []
    if sentence is not None and phrase not in sentence:
        return [f"{field} {phrase!r} (before '=') is not in the sentence"], []
    return [], []


def validate_rows(
    sheet: xlsx.Sheet,
    paper_id: str,
    doc: dict[str, Any],
    scope: list[str],
    schema: contract.Schema,
) -> tuple[list[dict[str, str]], list[str], list[str]]:
    """Check every row of a filled sheet.

    Returns the good rows (in ``GOLD_COLUMNS`` order), the problems, one per
    bad row, and the warnings.
    """
    sentence_text = {sentence["sent_id"]: sentence["text"] for sentence in doc["sentences"]}
    scope_set = set(scope)
    good: list[dict[str, str]] = []
    problems: list[str] = []
    warnings: list[str] = []
    note_only = 0

    for line, row in zip(sheet.lines, sheet.rows, strict=True):
        cells = {key: row.get(key, "") for key in GOLD_COLUMNS}
        sheet_sentence = row.get("sentence", "")

        if not any(cells[key] for key in MARKING):
            if cells["note"]:
                note_only += 1
            continue

        bad: list[str] = []
        if not cells["paper_id"]:
            cells["paper_id"] = paper_id
        elif cells["paper_id"] != paper_id:
            bad.append(f"paper_id is {cells['paper_id']!r}, the sheet is for {paper_id!r}")

        sent_id = cells["sent_id"]
        sentence = None
        if not sent_id:
            bad.append("sent_id is empty")
        elif sent_id not in sentence_text:
            bad.append(f"sent_id {sent_id!r} is not in text/{paper_id}.sentences.json")
        else:
            sentence = sentence_text[sent_id]
            if sent_id not in scope_set:
                bad.append(f"sent_id {sent_id!r} is outside the scope")
            if sheet_sentence and sheet_sentence != sentence:
                bad.append(f"the sentence text differs from the parsed paper for {sent_id!r}")

        subject = cells["subject"]
        subject_type = cells["subject_type"]
        relation = cells["relation"]
        obj = cells["object"]
        object_type = cells["object_type"]

        if not subject:
            bad.append("subject is empty; a relation row needs subject and object")
        else:
            cell_problems, warned = check_entity_cell(subject, sentence, "subject", line)
            bad.extend(cell_problems)
            warnings.extend(warned)

        if not subject_type:
            bad.append("subject_type is empty")
        elif not schema.is_entity(subject_type):
            bad.append(f"subject_type {subject_type!r} is not in the schema")

        if not relation:
            if obj or object_type:
                bad.append("relation is empty but object or object_type is filled")
        else:
            if not schema.is_relation(relation):
                bad.append(f"relation {relation!r} is not in the schema")
            if not obj:
                bad.append("a relation row needs an object")
            else:
                cell_problems, warned = check_entity_cell(obj, sentence, "object", line)
                bad.extend(cell_problems)
                warnings.extend(warned)
            if not object_type:
                bad.append("object_type is empty")
            elif not schema.is_entity(object_type):
                bad.append(f"object_type {object_type!r} is not in the schema")
            if schema.is_relation(relation):
                definition = schema.relations[relation]
                expected_subject = definition.get("subject") or []
                expected_object = definition.get("object") or []
                if (
                    subject_type in schema.entities
                    and expected_subject
                    and subject_type not in expected_subject
                ):
                    warnings.append(
                        f"line {line}: {relation} expects a "
                        f"{' or '.join(expected_subject)} as subject, got {subject_type}"
                    )
                if (
                    object_type in schema.entities
                    and expected_object
                    and object_type not in expected_object
                ):
                    warnings.append(
                        f"line {line}: {relation} expects a "
                        f"{' or '.join(expected_object)} as object, got {object_type}"
                    )

        if bad:
            problems.append(f"{line}: " + "; ".join(bad))
        else:
            good.append(cells)

    if note_only:
        warnings.append(f"{note_only} row(s) carry only a note; they are not in the gold file")
    return good, problems, warnings


def import_sheet(
    repo: Repo,
    sheet_path: Path,
    schema: contract.Schema,
    paper_id: str | None = None,
    force: bool = False,
) -> ImportResult:
    """Read a filled sheet, check every row, write ``gold/<ID>.gold.csv``.

    The paper is ``--paper``, else the one value of the sheet's ``paper_id``
    column, else the sheet's file name. A row that names another paper is a
    bad row like any other."""
    sheet = xlsx.read_sheet(sheet_path)
    xlsx.need_columns(sheet_path, sheet, GOLD_COLUMNS)

    if paper_id is None:
        named = {row.get("paper_id", "") for row in sheet.rows} - {""}
        if len(named) == 1:
            paper_id = next(iter(named))
        elif paths.PAPER_ID_RE.match(sheet_path.stem):
            paper_id = sheet_path.stem
        else:
            raise InvalidInput(
                sheet_path,
                "cannot tell which paper this is: the paper_id column holds "
                + (", ".join(sorted(named)) if named else "nothing")
                + " and the file name is not a paper id; pass --paper",
            )
    check_paper_id(paper_id)

    doc = load_sentences(repo, paper_id)
    scope, _ = paths.scope_for(repo, paper_id, doc)
    gold_path = repo.gold_path(paper_id)
    if gold_path.is_file() and not force:
        raise InvalidInput(gold_path, "already exists; pass --force to replace it")

    good, problems, warnings = validate_rows(sheet, paper_id, doc, scope, schema)
    if problems:
        raise GoldProblems(sheet_path, problems)

    gold_path.parent.mkdir(parents=True, exist_ok=True)
    with open(gold_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(GOLD_COLUMNS)
        for row in good:
            writer.writerow([row[column] for column in GOLD_COLUMNS])

    marked = {row["sent_id"] for row in good}
    entity_rows = sum(1 for row in good if not row["relation"])
    relation_rows = len(good) - entity_rows
    per_type: dict[str, int] = {}
    per_relation: dict[str, int] = {}
    mentions: set[tuple[str, str, str]] = set()
    for row in good:
        per_type[row["subject_type"]] = per_type.get(row["subject_type"], 0) + 1
        mentions.add((row["sent_id"], row["subject"], row["subject_type"]))
        if row["relation"]:
            per_relation[row["relation"]] = per_relation.get(row["relation"], 0) + 1
            per_type[row["object_type"]] = per_type.get(row["object_type"], 0) + 1
            mentions.add((row["sent_id"], row["object"], row["object_type"]))

    return ImportResult(
        gold_path,
        len(scope),
        len(marked),
        entity_rows,
        relation_rows,
        len(mentions),
        dict(sorted(per_type.items())),
        dict(sorted(per_relation.items())),
        warnings,
    )


def read_gold(path: Path) -> list[dict[str, str]]:
    """``gold/<ID>.gold.csv`` as dictionaries with the gold columns."""
    require_file(path, "the gold file of a paper")
    try:
        with open(path, encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise InvalidInput(path, "the file is empty")
            missing = [column for column in GOLD_COLUMNS if column not in reader.fieldnames]
            if missing:
                raise InvalidInput(path, f"lacks the columns {', '.join(missing)}")
            return [
                {column: (row.get(column) or "").strip() for column in GOLD_COLUMNS}
                for row in reader
            ]
    except (OSError, UnicodeDecodeError, csv.Error) as error:
        raise InvalidInput(path, f"cannot be read: {error}") from error
