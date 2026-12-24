"""``grading``: one sheet for the union of what the stacks found.

``kgp-eval grading --exp s1,s2,s3`` takes the distinct canonical triples of
each experiment (``out/<exp>/triples.parquet``), keyed by subject key, edge
label and object key after the experiment's own alias table, and writes one
row per distinct fact. A fact found by three stacks is graded once.

The sheet ``out/grading/grading_sheet.xlsx`` (and a ``.csv`` twin) has the
columns ``id, subject, predicate, object, sentence, paper_id, stacks,
verdict, note``:

- ``id``: a hash of the three parts, so it survives a rebuilt sheet
- ``subject``, ``object``: the canonical spelling the alias table lists for
  the key, else the key
- ``sentence``: the text of the first supporting sentence, at most two
  sentences joined by `` | ``; ``paper_id`` is that sentence's paper
- ``stacks``: the experiments that found the fact, joined by ``|``
- ``verdict``: empty, with a drop-down of accept, reject, unsure
- ``note``: empty

Rows are sorted by predicate, then subject, then object. Everything but
``verdict`` and ``note`` is locked. A sheet that already holds verdicts is
not replaced without ``--force``.

Two kinds of row need a word. The harness keeps a relation that a stack
could not map to the schema as ``raw/<phrase>``. Such a triple is still a
fact the stack put in the graph, so it is in the sheet, under its raw
predicate, and the count is printed: leaving it out would hide from the
graded precision exactly the rows a rule table failed on. A row with no
predicate at all is not a fact; it is left out and counted.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import paths, tables, xlsx
from .errors import InvalidInput
from .paths import Repo, load_experiment, load_sentences
from .xlsx import Column

VERDICTS = ("accept", "reject", "unsure")
GRADING_SHEET_NAME = "grading_sheet.xlsx"
MAX_SENTENCES = 2
GRADING_COLUMNS: tuple[Column, ...] = (
    Column("id", width=17, locked=True),
    Column("subject", width=28, locked=True),
    Column("predicate", width=16, locked=True),
    Column("object", width=28, locked=True),
    Column("sentence", width=90, locked=True, wrap=True),
    Column("paper_id", width=20, locked=True),
    Column("stacks", width=16, locked=True),
    Column("verdict", width=12, choices=VERDICTS),
    Column("note", width=30),
)
COLUMN_NAMES = tuple(column.name for column in GRADING_COLUMNS)

_SentNumber = re.compile(r"-S(\d{4,})$")


@dataclass
class GradingRow:
    id: str
    subject: str
    predicate: str
    object: str
    sentence: str
    paper_id: str
    stacks: tuple[str, ...]
    verdict: str = ""
    note: str = ""

    def cells(self) -> list[str]:
        return [
            self.id,
            self.subject,
            self.predicate,
            self.object,
            self.sentence,
            self.paper_id,
            "|".join(self.stacks),
            self.verdict,
            self.note,
        ]


#: How the harness labels a relation that its stack could not map to the
#: schema: ``raw/`` plus a slug of the raw phrase.
RAW_PREFIX = "raw/"


@dataclass
class GradingResult:
    path: Path
    csv_path: Path
    rows: list[GradingRow]
    per_experiment: dict[str, int]
    by_stacks: dict[int, int]
    unlabeled: dict[str, int]
    warnings: list[str] = field(default_factory=list)
    #: Union facts whose edge is a raw phrase, not a schema label.
    raw: int = 0


@dataclass(frozen=True)
class VerdictRow:
    id: str
    stacks: frozenset[str]
    verdict: str | None
    note: str


def normalise_verdict(value: str) -> str | None:
    """``accept``, ``reject`` or ``unsure`` whatever the case and the spaces;
    ``None`` for a blank cell; ``"invalid"`` for anything else."""
    value = (value or "").strip().casefold()
    if not value:
        return None
    for verdict in VERDICTS:
        if value == verdict:
            return verdict
    return "invalid"


def split_stacks(value: str) -> frozenset[str]:
    """``s1|s3`` as a set."""
    return frozenset(part for part in re.split(r"[,;|\s]+", value.strip()) if part)


def fact_id(subject: str, predicate: str, obj: str) -> str:
    """A stable id for a fact, from its three parts."""
    digest = hashlib.sha1(f"{subject}\x1f{predicate}\x1f{obj}".encode()).hexdigest()
    return f"t-{digest[:12]}"


def resolve_out(repo: Repo, out: str | None) -> Path:
    """``--out`` is the sheet itself when it ends in ``.xlsx`` or ``.csv``,
    else a directory for ``grading_sheet.xlsx``. The default is
    ``out/grading/grading_sheet.xlsx``."""
    if out is None:
        return repo.path("out", "grading", GRADING_SHEET_NAME)
    path = Path(out)
    if path.suffix.lower() in (".xlsx", ".xlsm", ".csv"):
        return path
    return path / GRADING_SHEET_NAME


def find_sheet(repo: Repo, explicit: str | None = None) -> Path | None:
    """The grading sheet with the verdicts: ``--grading`` when given (it must
    exist), else ``out/grading/grading_sheet.xlsx``, else its ``.csv`` twin,
    else nothing."""
    if explicit is not None:
        path = Path(explicit)
        return paths.require_file(path, "the grading sheet")
    for name in (GRADING_SHEET_NAME, "grading_sheet.csv"):
        path = repo.path("out", "grading", name)
        if path.is_file():
            return path
    return None


def read_verdicts(path: Path) -> list[VerdictRow]:
    """Read a grading sheet (filled or not)."""
    sheet = xlsx.read_sheet(path)
    xlsx.need_columns(path, sheet, COLUMN_NAMES)
    rows = []
    for row in sheet.rows:
        rows.append(
            VerdictRow(
                row.get("id", "").strip(),
                split_stacks(row.get("stacks", "")),
                normalise_verdict(row.get("verdict", "")),
                row.get("note", ""),
            )
        )
    return rows


def count_verdicts(path: Path) -> int:
    return sum(1 for row in read_verdicts(path) if row.verdict is not None)


def build(
    repo: Repo, names: list[str], out: str | None = None, force: bool = False
) -> GradingResult:
    """Build the sheet for the union of the named experiments."""
    if not names:
        raise InvalidInput("--exp", "name at least one experiment")
    target = resolve_out(repo, out)
    twin = target.with_suffix(".csv")
    for existing in (target, twin):
        if existing.is_file() and not force:
            filled = count_verdicts(existing)
            if filled:
                raise InvalidInput(
                    existing,
                    f"already holds {filled} verdict(s); pass --force to replace it",
                )

    experiments = [load_experiment(repo, name) for name in names]
    for experiment in experiments:
        paths.load_schema(experiment.schema_path, f"the schema of '{experiment.name}'")
    aliases = {
        experiment.name: paths.load_alias_table(
            experiment.aliases_path, f"the alias table of '{experiment.name}'"
        )
        for experiment in experiments
    }

    union: dict[tuple[str, str, str], dict[str, Any]] = {}
    per_experiment: dict[str, int] = {}
    unlabeled: dict[str, int] = {}
    warnings: list[str] = []
    for experiment in experiments:
        alias = aliases[experiment.name]
        entities = tables.read_entity_table(experiment.out("entities.parquet"), alias)
        table = tables.read_triples(experiment.out("triples.parquet"), alias, entities.types)
        per_experiment[experiment.name] = len(table.triples)
        unlabeled[experiment.name] = table.unlabeled
        for triple in table.triples:
            entry = union.setdefault(
                triple.key,
                {
                    "stacks": [],
                    "support": set(),
                    "subject": tables.display_of(triple.subject, alias, entities.displays),
                    "object": tables.display_of(triple.object, alias, entities.displays),
                },
            )
            if experiment.name not in entry["stacks"]:
                entry["stacks"].append(experiment.name)
            for paper in triple.papers:
                entry["support"].add((paper, ""))
            for sent_id in triple.sentences:
                paper = tables.paper_of(sent_id)
                if paper:
                    entry["support"].add((paper, sent_id))

    docs: dict[str, dict[str, Any]] = {}

    def sentence_text(paper_id: str, sent_id: str) -> str:
        if paper_id not in docs:
            docs[paper_id] = load_sentences(repo, paper_id)
        for sentence in docs[paper_id]["sentences"]:
            if sentence["sent_id"] == sent_id:
                return sentence["text"]
        return ""

    def support_order(item: tuple[str, str]) -> tuple[str, int, str]:
        match = _SentNumber.search(item[1])
        return (item[0], int(match.group(1)) if match else -1, item[1])

    rows: list[GradingRow] = []
    missing_sentences = 0
    without_sentence = 0
    for (subject, predicate, obj), entry in union.items():
        support = sorted(entry["support"], key=support_order)
        texts: list[str] = []
        paper_id = ""
        for paper, sent_id in support:
            if not sent_id or len(texts) >= MAX_SENTENCES:
                continue
            found = sentence_text(paper, sent_id)
            if not found:
                missing_sentences += 1
                continue
            if not texts:
                paper_id = paper  # the paper of the first supporting sentence
            texts.append(found)
        if not texts:
            without_sentence += 1
            paper_id = support[0][0] if support else ""
        rows.append(
            GradingRow(
                fact_id(subject, predicate, obj),
                entry["subject"],
                predicate,
                entry["object"],
                " | ".join(texts),
                paper_id,
                tuple(entry["stacks"]),
            )
        )

    rows.sort(key=lambda row: (row.predicate, row.subject, row.object))
    if missing_sentences:
        warnings.append(
            f"{missing_sentences} supporting sentence(s) are not in text/*.sentences.json"
        )
    if without_sentence:
        warnings.append(f"{without_sentence} fact(s) have no supporting sentence")

    by_stacks: dict[int, int] = {}
    for row in rows:
        by_stacks[len(row.stacks)] = by_stacks.get(len(row.stacks), 0) + 1
    raw = sum(1 for row in rows if row.predicate.startswith(RAW_PREFIX))

    xlsx.write_sheet(
        target,
        GRADING_COLUMNS,
        [row.cells() for row in rows],
        title="grading",
        spare_rows=0,
        freeze="A2",
        auto_filter=True,
    )
    return GradingResult(target, twin, rows, per_experiment, by_stacks, unlabeled, warnings, raw)
