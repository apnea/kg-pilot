"""``grading``: a seeded sample of what each stack found, for a human to grade.

    kgp-eval grading --exp s1,s2,s3 [--mapped-per-stack 80] [--raw-per-stack 30]
                      [--seed 20261224]

The plan promised one sheet of every distinct fact, for one to two hours of
grading. The first real run made that impossible: on two papers the three
stacks hold 3,957 distinct facts between them, 2,712 of them raw edges, which
is about 20,000 rows over ten papers. So the sheet is a sample, and its rule
is fixed here like everything else in this package:

- Mapped facts: for each experiment, its distinct triples whose edge label is
  a schema label. More than ``--mapped-per-stack``: a uniform random sample
  of that size. Otherwise all of them.
- Raw edges: the same with ``--raw-per-stack``. An experiment with no raw
  edges contributes none.
- The draws are united. A fact (same subject key, edge label and object key)
  that two stacks both drew is one row and is attributed to both. A stack
  that holds a fact outside its own draw does not get it: each stack's rows
  are exactly its sample, so its graded precision is the precision of a
  uniform sample.
- The draw for a stack is seeded with the seed, the stack and the kind, over
  the frame in sorted order. The same seed gives the same sheet again, and a
  stack's sample does not depend on what else is in the sheet.

Under ``out/grading/``:

- ``grading_sheet.xlsx``: one row per fact, with the columns ``id, subject,
  predicate, object, sentence, paper_id, stacks, kind, verdict, note``.
  ``kind`` is ``mapped`` or ``raw``, and mapped rows come first. A second
  sheet, ``sample``, states the seed and, per stack and kind, the sample
  size and the size of the frame it was drawn from.
- ``grading_sheet.csv``: the same rows, for a text editor.
- ``grading_sheet.sample.json``: the seed and the sizes, for ``score``.
- ``grading_sheet.md``: the same sizes, to read.

A fact's ``id`` is a hash of its three parts, so it survives a rebuilt sheet.
``subject`` and ``object`` are the canonical spelling the alias table lists
for the key, else the key. ``sentence`` is the text of the first supporting
sentence, at most two sentences joined by `` | ``, and ``paper_id`` is that
sentence's paper. ``verdict`` is empty, with a drop-down of accept, reject
and unsure; ``note`` is empty. Everything but those two is locked. A sheet
that already holds verdicts is not replaced without ``--force``.

A row with no edge label at all is not a fact; it is left out and counted.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import paths, report, tables, xlsx
from .errors import InvalidInput
from .paths import Repo, load_experiment, load_sentences
from .xlsx import Column

VERDICTS = ("accept", "reject", "unsure")
GRADING_SHEET_NAME = "grading_sheet.xlsx"
MAX_SENTENCES = 2
#: How the harness labels a relation that its stack could not map to the
#: schema: ``raw/`` plus a slug of the raw phrase.
RAW_PREFIX = "raw/"
#: The two kinds of fact, in the order they fill the sheet.
KINDS = ("mapped", "raw")
DEFAULT_MAPPED_PER_STACK = 80
DEFAULT_RAW_PER_STACK = 30
DEFAULT_SEED = 20261224

GRADING_COLUMNS: tuple[Column, ...] = (
    Column("id", width=17, locked=True),
    Column("subject", width=28, locked=True),
    Column("predicate", width=16, locked=True),
    Column("object", width=28, locked=True),
    Column("sentence", width=90, locked=True, wrap=True),
    Column("paper_id", width=20, locked=True),
    Column("stacks", width=16, locked=True),
    Column("kind", width=10, locked=True),
    Column("verdict", width=12, choices=VERDICTS),
    Column("note", width=30),
)
COLUMN_NAMES = tuple(column.name for column in GRADING_COLUMNS)
#: The name of the second sheet of the workbook, which states the sample.
SAMPLE_SHEET = "sample"

_SentNumber = re.compile(r"-S(\d{4,})$")

Fact = tuple[str, str, str]


@dataclass
class GradingRow:
    """One fact on the sheet."""

    id: str
    subject: str
    predicate: str
    object: str
    sentence: str
    paper_id: str
    stacks: tuple[str, ...]
    kind: str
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
            self.kind,
            self.verdict,
            self.note,
        ]


@dataclass(frozen=True)
class Draw:
    """What one stack contributed of one kind: its sample and its frame."""

    stack: str
    kind: str
    sample: tuple[Fact, ...]
    frame: int

    @property
    def sampled(self) -> bool:
        """A draw was needed; the frame was larger than the sample."""
        return self.frame > len(self.sample)

    def sizes(self) -> dict[str, int]:
        return {"sample": len(self.sample), "frame": self.frame}


@dataclass(frozen=True)
class VerdictRow:
    """One row of a grading sheet as read back."""

    id: str
    stacks: frozenset[str]
    kind: str
    verdict: str | None
    note: str


@dataclass
class GradingResult:
    """What ``build`` wrote."""

    path: Path
    csv_path: Path
    json_path: Path
    md_path: Path
    rows: list[GradingRow]
    seed: int
    mapped_per_stack: int
    raw_per_stack: int
    #: stack -> kind -> what was drawn.
    draws: dict[str, dict[str, Draw]]
    #: Distinct triples read per stack, both kinds and any without a label.
    per_experiment: dict[str, int]
    unlabeled: dict[str, int]
    warnings: list[str] = field(default_factory=list)

    def rows_of(self, kind: str) -> int:
        return sum(1 for row in self.rows if row.kind == kind)

    @property
    def by_stacks(self) -> dict[int, int]:
        found: dict[int, int] = {}
        for row in self.rows:
            found[len(row.stacks)] = found.get(len(row.stacks), 0) + 1
        return found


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


def kind_of(predicate: str, schema: Any) -> str | None:
    """``mapped`` for a schema label, ``raw`` for ``raw/<phrase>``, else ``None``."""
    if predicate.startswith(RAW_PREFIX):
        return "raw"
    return "mapped" if schema.is_relation(predicate) else None


def draw(frame: set[Fact], size: int, seed: int, stack: str, kind: str) -> Draw:
    """A uniform random sample of ``size`` facts from ``frame``, or the whole
    frame when it holds no more. The frame is sorted first, so the same seed
    draws the same facts whatever order the table listed them in."""
    ordered = sorted(frame)
    if len(ordered) <= size:
        return Draw(stack, kind, tuple(ordered), len(ordered))
    rng = random.Random(f"{seed}:{stack}:{kind}")
    return Draw(stack, kind, tuple(sorted(rng.sample(ordered, size))), len(ordered))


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


def sizes_path(sheet: Path) -> Path:
    """The sample file that goes with a sheet at ``sheet``."""
    return sheet.parent / (sheet.stem + ".sample.json")


def report_path(sheet: Path) -> Path:
    return sheet.with_suffix(".md")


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
    """Read a grading sheet, filled or not. A sheet without a ``kind`` column,
    from before there were two kinds, reads every raw predicate as raw."""
    sheet = xlsx.read_sheet(path)
    xlsx.need_columns(path, sheet, [name for name in COLUMN_NAMES if name != "kind"])
    rows = []
    for row in sheet.rows:
        kind = row.get("kind", "").strip()
        if kind not in KINDS:
            kind = "raw" if row.get("predicate", "").startswith(RAW_PREFIX) else "mapped"
        rows.append(
            VerdictRow(
                row.get("id", "").strip(),
                split_stacks(row.get("stacks", "")),
                kind,
                normalise_verdict(row.get("verdict", "")),
                row.get("note", ""),
            )
        )
    return rows


def count_verdicts(path: Path) -> int:
    return sum(1 for row in read_verdicts(path) if row.verdict is not None)


def read_sizes(sheet: Path) -> dict[str, dict[str, dict[str, int]]] | None:
    """The sample file that goes with the sheet: stack -> kind -> sizes.
    ``None`` when there is none, or it cannot be read."""
    path = sizes_path(sheet)
    if not path.is_file():
        return None
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        return {
            stack: {kind: dict(sizes) for kind, sizes in by_kind.items()}
            for stack, by_kind in document["stacks"].items()
        }
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def build(
    repo: Repo,
    names: list[str],
    out: str | None = None,
    force: bool = False,
    mapped_per_stack: int = DEFAULT_MAPPED_PER_STACK,
    raw_per_stack: int = DEFAULT_RAW_PER_STACK,
    seed: int = DEFAULT_SEED,
) -> GradingResult:
    """Draw the sample of each named experiment and write the sheet."""
    if not names:
        raise InvalidInput("--exp", "name at least one experiment")
    sizes = {"mapped": mapped_per_stack, "raw": raw_per_stack}
    for kind, size in sizes.items():
        if size < 0:
            raise InvalidInput(f"--{kind}-per-stack", "must be 0 or more")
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
    union: dict[Fact, dict[str, Any]] = {}
    draws: dict[str, dict[str, Draw]] = {}
    per_experiment: dict[str, int] = {}
    unlabeled: dict[str, int] = {}
    warnings: list[str] = []
    for experiment in experiments:
        name = experiment.name
        schema = paths.load_schema(experiment.schema_path, f"the schema of '{name}'")
        alias = paths.load_alias_table(experiment.aliases_path, f"the alias table of '{name}'")
        entities = tables.read_entity_table(experiment.out("entities.parquet"), alias)
        table = tables.read_triples(experiment.out("triples.parquet"), alias, entities.types)
        per_experiment[name] = len({triple.key for triple in table.triples})
        unlabeled[name] = table.unlabeled

        frames: dict[str, set[Fact]] = {"mapped": set(), "raw": set()}
        odd = 0
        for triple in table.triples:
            kind = kind_of(triple.predicate, schema)
            if kind is None:
                odd += 1  # neither a schema label nor raw: nothing to grade it as
            else:
                frames[kind].add(triple.key)
        if odd:
            warnings.append(
                f"{name}: {odd} triple(s) carry an edge label that is neither in the schema "
                "nor raw; left out"
            )
        draws[name] = {kind: draw(frames[kind], sizes[kind], seed, name, kind) for kind in KINDS}
        sampled = {key for taken in draws[name].values() for key in taken.sample}

        for triple in table.triples:
            if triple.key not in sampled:
                continue
            entry = union.setdefault(
                triple.key,
                {
                    "stacks": [],
                    "support": set(),
                    "kind": kind_of(triple.predicate, schema),
                    "subject": tables.display_of(triple.subject, alias, entities.displays),
                    "object": tables.display_of(triple.object, alias, entities.displays),
                },
            )
            if name not in entry["stacks"]:
                entry["stacks"].append(name)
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
                entry["kind"],
            )
        )
    # mapped rows first, then by predicate, subject and object
    rows.sort(key=lambda row: (KINDS.index(row.kind), row.predicate, row.subject, row.object))
    if missing_sentences:
        warnings.append(
            f"{missing_sentences} supporting sentence(s) are not in text/*.sentences.json"
        )
    if without_sentence:
        warnings.append(f"{without_sentence} fact(s) have no supporting sentence")

    result = GradingResult(
        target,
        twin,
        sizes_path(target),
        report_path(target),
        rows,
        seed,
        mapped_per_stack,
        raw_per_stack,
        draws,
        per_experiment,
        unlabeled,
        warnings,
    )
    header, body, widths = sample_sheet(result)
    xlsx.write_sheet(
        target,
        GRADING_COLUMNS,
        [row.cells() for row in rows],
        title="grading",
        spare_rows=0,
        freeze="A2",
        auto_filter=True,
        extra_sheets=[(SAMPLE_SHEET, header, body, widths)],
    )
    result.json_path.write_text(
        json.dumps(sizes_document(result), indent=2) + "\n", encoding="utf-8"
    )
    result.md_path.write_text(render_report(result), encoding="utf-8")
    return result


def sizes_document(result: GradingResult) -> dict[str, Any]:
    """What the sample file holds: the seed, and the sizes per stack and kind."""
    return {
        "seed": result.seed,
        "mapped_per_stack": result.mapped_per_stack,
        "raw_per_stack": result.raw_per_stack,
        "stacks": {
            stack: {kind: taken.sizes() for kind, taken in by_kind.items()}
            for stack, by_kind in result.draws.items()
        },
        "rows": {kind: result.rows_of(kind) for kind in KINDS},
    }


def sample_sheet(result: GradingResult) -> tuple[list[str], list[list[Any]], list[float]]:
    """The ``sample`` sheet: the seed on the first row, then a table."""
    body: list[list[Any]] = [[""] * 6]
    body.append(["stack", "kind", "sample size", "frame size", "how"])
    for stack, by_kind in result.draws.items():
        for kind in KINDS:
            taken = by_kind[kind]
            body.append(
                [
                    stack,
                    kind,
                    len(taken.sample),
                    taken.frame,
                    "a sample of the frame" if taken.sampled else "the whole frame",
                ]
            )
    body.append([""])
    body.append(
        [
            "rows",
            "",
            len(result.rows),
            "",
            f"{result.rows_of('mapped')} mapped, {result.rows_of('raw')} raw",
        ]
    )
    header = ["seed", result.seed, "mapped per stack", result.mapped_per_stack]
    header += ["raw per stack", result.raw_per_stack]
    return header, body, [20, 10, 14, 14, 24, 18]


def render_report(result: GradingResult) -> str:
    """``grading_sheet.md``: the seed and the sizes, to read."""
    lines = [
        "# Grading sample",
        "",
        f"Seed {result.seed}. Up to {result.mapped_per_stack} mapped facts and "
        f"{result.raw_per_stack} raw edges per stack; a stack that holds fewer gives all it has.",
        "",
        report.table(
            ["stack", "kind", "sample size", "frame size", "how"],
            [
                [stack, kind, len(taken.sample), taken.frame, "sampled" if taken.sampled else "all"]
                for stack, by_kind in result.draws.items()
                for kind, taken in by_kind.items()
            ],
        ),
        "",
        f"The sheet holds {len(result.rows)} rows: {result.rows_of('mapped')} mapped and "
        f"{result.rows_of('raw')} raw. A fact that two stacks both drew is one row and counts "
        "for both.",
    ]
    if result.warnings:
        lines += ["", "## Warnings", ""]
        lines.extend(f"- {warning}" for warning in result.warnings)
    return "\n".join(lines) + "\n"
