"""``score``: precision, recall and F1 of one experiment against the gold files.

Fixed here, before any result exists (plan step A7).

Scope. Only papers that have ``gold/<paper_id>.gold.csv`` are scored, and
inside them only the sentences of ``gold/<paper_id>.scope.txt`` (without that
file, the ids ``kgp_contract.scope_ids`` computes). A system row outside the
scope counts for nothing, in either direction: it is neither a match nor a
false positive.

Gold side. Every gold row gives its subject as an entity mention; a row with
a relation also gives its object and one relation. Each gold text is located
in its sentence: a unique occurrence is used; several take the first and go
into ``out/<exp>/gold_ambiguities.txt``, next to the texts that are not in
their sentence at all (those still count as gold, so recall is not flattered).
A reference ``phrase=referent`` (rule 3 of the marking guide) is matched on
its referent and never located, so it is never ambiguous.

System side. The rows of ``out/<exp>/assertions.parquet`` in the scope
sentences. An ``entity`` row is an entity mention; a ``relation`` row is a
relation. Every system mention is the graph mention (``kgp_contract.graph_subject``
and ``graph_object``: the coreference-resolved text when present, else the
surface), which is what a coreference step filled in. A relation with no
mapped predicate (``predicate == ""``) can match leniently, never strictly.

Both sides are reduced with the experiment's alias table
(``cleanup.aliases`` in the experiment file) and ``normalize``; the matching
rules are in ``matching.py``. Label accuracy is, among the lenient relation
matches, the share whose system predicate equals the gold relation.

Per label. For each gold entity type and each gold relation: how many gold
mentions carry it and how many matched, strict and lenient. Unmatched system
mentions are counted by their own label, so a per-label precision can be read
off without guessing which gold label a false point belongs to.

Graded precision. When a grading sheet (``out/grading/grading_sheet.xlsx``,
else its ``.csv`` twin) holds verdicts, the experiment gets accepted over
accepted plus rejected over its graded mapped rows, with the sample size and
the frame the sample was drawn from. Raw edges are graded too, but their
precision is kept apart as raw-edge precision and never mixed into graded
precision. "Unsure" and anything unreadable are counted and left out of the
ratio. A stack with fewer than ``MIN_GRADED_ROWS`` graded mapped rows is too
small to compare: it is reported as such, and ``decide`` does not rank on it.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import kgp_contract as contract

from . import gold, grading, matching, metrics, paths, report, tables
from .errors import MissingInput
from .matching import Mention, Relation
from .paths import Experiment, Repo, load_alias_table, load_schema, load_sentences, scope_for

AMBIGUOUS = "ambiguous"
NOT_FOUND = "not found"
KINDS = ("entity", "relation")
LEVELS: tuple[tuple[str, bool], ...] = (("strict", True), ("lenient", False))


@dataclass(frozen=True)
class Ambiguity:
    paper_id: str
    sent_id: str
    role: str
    text: str
    occurrences: int
    status: str


@dataclass
class GoldSide:
    """The gold mentions of one paper, per sentence, with spans located."""

    paper_id: str
    scope: list[str]
    scope_source: str
    entities: dict[str, list[Mention]] = field(default_factory=dict)
    relations: dict[str, list[Relation]] = field(default_factory=dict)
    ambiguities: list[Ambiguity] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class SystemSide:
    """The system mentions inside the scope sentences, per sentence."""

    entities: dict[tuple[str, str], list[Mention]] = field(default_factory=dict)
    relations: dict[tuple[str, str], list[Relation]] = field(default_factory=dict)
    total: int = 0
    outside_scope: int = 0
    unmapped_in_scope: int = 0


def _new_label() -> dict[str, int]:
    return {
        "gold": 0,
        "matched_strict": 0,
        "matched_lenient": 0,
        "label_correct": 0,
        "unmatched_system": 0,
    }


def load_gold_side(repo: Repo, paper_id: str, aliases: contract.AliasTable) -> GoldSide:
    """Read ``gold/<paper_id>.gold.csv`` and locate every entity text."""
    doc = load_sentences(repo, paper_id)
    scope, source = scope_for(repo, paper_id, doc)
    sentence_text = {sentence["sent_id"]: sentence["text"] for sentence in doc["sentences"]}
    scope_set = set(scope)
    side = GoldSide(paper_id, scope, source)

    missing_scope = [sent_id for sent_id in scope if sent_id not in sentence_text]
    if missing_scope:
        side.warnings.append(
            f"{len(missing_scope)} scope sentence id(s) of {paper_id} are not in the parsed paper"
        )
    outside = other_paper = 0
    for row in gold.read_gold(repo.gold_path(paper_id)):
        if row["paper_id"] != paper_id:
            other_paper += 1
        sent_id = row["sent_id"]
        if sent_id not in scope_set:
            outside += 1
            continue
        sentence = sentence_text.get(sent_id)
        subject = matching.gold_mention(row["subject"], row["subject_type"], aliases, sentence)
        entities = side.entities.setdefault(sent_id, [])
        entities.append(subject)
        _note_span(side, sent_id, "subject", subject)
        if row["relation"]:
            obj = matching.gold_mention(row["object"], row["object_type"], aliases, sentence)
            entities.append(obj)
            _note_span(side, sent_id, "object", obj)
            side.relations.setdefault(sent_id, []).append(Relation(subject, row["relation"], obj))
    if outside:
        side.warnings.append(f"{outside} gold row(s) of {paper_id} are outside the scope; ignored")
    if other_paper:
        side.warnings.append(
            f"{other_paper} gold row(s) of {paper_id} name another paper_id; kept, the file decides"
        )
    for sent_id, mentions in side.entities.items():
        side.entities[sent_id] = matching.collapse(mentions)
    for sent_id, relations in side.relations.items():
        side.relations[sent_id] = matching.collapse(relations)
    return side


def _note_span(side: GoldSide, sent_id: str, role: str, found: Mention) -> None:
    """Record a gold text that is not unique in its sentence, or not in it."""
    if found.occurrences == 1:
        return
    side.ambiguities.append(
        Ambiguity(
            side.paper_id,
            sent_id,
            role,
            found.text,
            found.occurrences,
            AMBIGUOUS if found.occurrences else NOT_FOUND,
        )
    )


def load_system_side(
    experiment: Experiment,
    scopes: dict[str, set[str]],
    aliases: contract.AliasTable,
) -> SystemSide:
    """Read ``assertions.parquet`` and keep the rows inside the scope."""
    table, columns = tables.read_assertions(experiment.out("assertions.parquet"))
    system = SystemSide()
    for row in table.rows:
        row_text = {name: tables.clean(row.get(column)) for name, column in columns.items()}
        kind = row_text["record_type"]
        if kind not in KINDS:
            continue
        system.total += 1
        paper_id, sent_id = row_text["paper_id"], row_text["sent_id"]
        if sent_id not in scopes.get(paper_id, ()):
            system.outside_scope += 1
            continue
        where = (paper_id, sent_id)
        if kind == "entity":
            text = contract.graph_subject(row_text)
            system.entities.setdefault(where, []).append(
                Mention(text, aliases.key(text), row_text["subject_type"])
            )
            continue
        subject_text = contract.graph_subject(row_text)
        object_text = contract.graph_object(row_text)
        system.relations.setdefault(where, []).append(
            Relation(
                Mention(subject_text, aliases.key(subject_text), row_text["subject_type"]),
                row_text["predicate"],
                Mention(object_text, aliases.key(object_text), row_text["object_type"]),
            )
        )
        if not row_text["predicate"]:
            system.unmapped_in_scope += 1
    for where, mentions in system.entities.items():
        system.entities[where] = matching.collapse(mentions)
    for where, relations in system.relations.items():
        system.relations[where] = matching.collapse(relations)
    return system


#: Fewer graded mapped rows than this: too small to compare a stack on.
MIN_GRADED_ROWS = 30


def precision_of(
    rows: list[grading.VerdictRow], kind: str, sizes: dict[str, int] | None
) -> dict[str, Any]:
    """Accepted over accepted plus rejected over the rows of one ``kind``
    attributed to the experiment, with the sample and the frame they were
    drawn from (``sizes``; the rows themselves when that is unknown)."""
    mine = [row for row in rows if row.kind == kind]
    tally = Counter(row.verdict for row in mine)
    accepted, rejected = tally["accept"], tally["reject"]
    graded = accepted + rejected
    sizes = sizes or {}
    return {
        "rows": len(mine),
        "graded": graded,
        "accepted": accepted,
        "rejected": rejected,
        "unsure": tally["unsure"],
        "unreadable": tally["invalid"],
        "sample": sizes.get("sample") if sizes.get("sample") is not None else len(mine),
        "frame": sizes.get("frame"),
        "precision": metrics.ratio(accepted, graded),
    }


def frames_from_triples(
    repo: Repo, experiment: Experiment, aliases: contract.AliasTable, schema: contract.Schema
) -> dict[str, dict[str, int | None]] | None:
    """Both frames counted from the experiment's own triple table: what
    ``score`` falls back to when the sheet has no sample file. ``None`` when
    the table is not there either."""
    path = experiment.out("triples.parquet")
    if not path.is_file():
        return None
    table = tables.read_triples(path, aliases)
    frames: dict[str, set[tuple[str, str, str]]] = {"mapped": set(), "raw": set()}
    for triple in table.triples:
        kind = grading.kind_of(triple.predicate, schema)
        if kind:
            frames[kind].add(triple.key)
    return {kind: {"sample": None, "frame": len(keys)} for kind, keys in frames.items()}


def graded_precisions(
    repo: Repo,
    experiment: Experiment,
    sheet: Path,
    aliases: contract.AliasTable,
    schema: contract.Schema,
) -> dict[str, Any]:
    """Graded precision and raw-edge precision of one experiment, from the
    sheet. The sizes come from the sheet's sample file; without one they are
    counted from the experiment's triple table, and the report says so."""
    rows = [row for row in grading.read_verdicts(sheet) if experiment.name in row.stacks]
    sizes = grading.read_sizes(sheet)
    if sizes is not None and experiment.name in sizes:
        by_kind: dict[str, dict[str, int | None]] = sizes[experiment.name]
        sizes_from = f"the sheet's sample file, {repo.rel(grading.sizes_path(sheet))}"
    else:
        by_kind = frames_from_triples(repo, experiment, aliases, schema) or {}
        sizes_from = (
            f"out/{experiment.name}/triples.parquet; the sheet has no sample file"
            if by_kind
            else "nowhere: the sheet has no sample file and the experiment has no triples.parquet"
        )
    result: dict[str, Any] = {}
    graded = precision_of(rows, "mapped", by_kind.get("mapped"))
    graded["minimum_rows"] = MIN_GRADED_ROWS
    graded["comparable"] = graded["graded"] >= MIN_GRADED_ROWS
    result["graded_precision"] = {"sheet": str(sheet), "sizes_from": sizes_from, **graded}
    # raw edges have their own name and are never mixed into the number above
    raw = precision_of(rows, "raw", by_kind.get("raw"))
    result["raw_edge_precision"] = {"sheet": str(sheet), "sizes_from": sizes_from, **raw}
    return result


def score_experiment(
    repo: Repo, experiment: Experiment, grading_sheet: str | None = None
) -> tuple[dict[str, Any], dict[str, GoldSide]]:
    """Score one experiment. Returns what ``scores.json`` holds, and the gold
    sides (they carry the ambiguities that ``gold_ambiguities.txt`` lists)."""
    aliases = load_alias_table(experiment.aliases_path, f"the alias table of '{experiment.name}'")
    schema = load_schema(experiment.schema_path, f"the schema of '{experiment.name}'")
    paths.require_file(experiment.out("assertions.parquet"), "the assertion rows of the experiment")
    gold_papers = repo.gold_paper_ids()
    if not gold_papers:
        raise MissingInput(
            repo.path("gold", "<paper_id>.gold.csv"),
            "no paper has a gold file yet",
            "kgp-eval scope --paper <id>, mark the sheet, then kgp-eval gold-import --sheet <file>",
        )
    sides = {paper_id: load_gold_side(repo, paper_id, aliases) for paper_id in gold_papers}
    scopes = {paper_id: set(side.scope) for paper_id, side in sides.items()}
    system = load_system_side(experiment, scopes, aliases)

    counts = {kind: {level: Counter() for level, _ in LEVELS} for kind in KINDS}
    entity_labels: dict[str, dict[str, int]] = {}
    relation_labels: dict[str, dict[str, int]] = {}
    lenient_pairs = 0

    for paper_id in gold_papers:
        side = sides[paper_id]
        for sent_id in side.scope:
            where = (paper_id, sent_id)
            gold_entities = side.entities.get(sent_id, [])
            sys_entities = system.entities.get(where, [])
            gold_relations = side.relations.get(sent_id, [])
            sys_relations = system.relations.get(where, [])
            for found in gold_entities:
                entity_labels.setdefault(found.type, _new_label())["gold"] += 1
            for found in gold_relations:
                relation_labels.setdefault(found.predicate, _new_label())["gold"] += 1
            for level, strict in LEVELS:
                pairs = matching.match_entities(gold_entities, sys_entities, strict)
                _tally(counts["entity"][level], pairs, gold_entities, sys_entities)
                for gold_index, _ in pairs:
                    label = entity_labels[gold_entities[gold_index].type]
                    label[f"matched_{level}"] += 1
                if strict:
                    _unmatched(entity_labels, sys_entities, pairs, lambda item: item.type)

                pairs = matching.match_relations(gold_relations, sys_relations, strict)
                _tally(counts["relation"][level], pairs, gold_relations, sys_relations)
                for gold_index, sys_index in pairs:
                    label = relation_labels[gold_relations[gold_index].predicate]
                    label[f"matched_{level}"] += 1
                    if not strict:
                        lenient_pairs += 1
                        if (
                            sys_relations[sys_index].predicate
                            == gold_relations[gold_index].predicate
                        ):
                            label["label_correct"] += 1
                if strict:
                    _unmatched(relation_labels, sys_relations, pairs, lambda item: item.predicate)

    warnings: list[str] = []
    for side in sides.values():
        warnings.extend(side.warnings)
    known = {"entity": set(schema.entity_labels), "relation": set(schema.relation_labels)}
    unknown = [
        label
        for labels, schema_labels, kind in (
            (entity_labels, known["entity"], "entity"),
            (relation_labels, known["relation"], "relation"),
        )
        for label, row in labels.items()
        if label and row["gold"] and label not in schema_labels
    ]
    if unknown:
        warnings.append(
            "gold uses labels that are not in the schema: " + ", ".join(sorted(unknown))
        )
    untyped = entity_labels.get("", _new_label())["gold"]
    if untyped:
        warnings.append(
            f"{untyped} gold entity mention(s) carry no type; they cannot match strictly"
        )
    if system.unmapped_in_scope:
        warnings.append(
            f"{system.unmapped_in_scope} system relation row(s) in scope have no mapped "
            "predicate: they can match leniently, never strictly"
        )

    correct = sum(row["label_correct"] for row in relation_labels.values())
    ambiguities = [a for side in sides.values() for a in side.ambiguities]
    references = sum(
        found.reference
        for side in sides.values()
        for mentions in side.entities.values()
        for found in mentions
    )
    result: dict[str, Any] = {
        "experiment": experiment.name,
        "gold_papers": gold_papers,
        "scope_sentences": sum(len(side.scope) for side in sides.values()),
        "scope_source": {paper_id: side.scope_source for paper_id, side in sides.items()},
        "gold_mentions": {
            kind: counts[kind]["strict"]["tp"] + counts[kind]["strict"]["fn"] for kind in KINDS
        },
        "system_mentions_in_scope": {
            kind: counts[kind]["strict"]["tp"] + counts[kind]["strict"]["fp"] for kind in KINDS
        },
        "system_rows": {"entity_and_relation": system.total, "outside_scope": system.outside_scope},
        "counts": counts,
        "measures": {
            kind: {level: metrics.prf(**counts[kind][level]) for level, _ in LEVELS}
            for kind in KINDS
        },
        "label_accuracy": {
            "correct": correct,
            "lenient_matches": lenient_pairs,
            "accuracy": metrics.ratio(correct, lenient_pairs),
        },
        "per_label": {
            "entity": _label_rows(entity_labels, known["entity"]),
            "relation": _label_rows(relation_labels, known["relation"], with_accuracy=True),
        },
        "graded_precision": None,
        "raw_edge_precision": None,
        "gold_ambiguities": {
            AMBIGUOUS: sum(1 for a in ambiguities if a.status == AMBIGUOUS),
            NOT_FOUND: sum(1 for a in ambiguities if a.status == NOT_FOUND),
        },
        "gold_references": references,
        "warnings": warnings,
    }
    sheet = grading.find_sheet(repo, grading_sheet)
    if sheet is not None:
        result.update(graded_precisions(repo, experiment, sheet, aliases, schema))
    return result, sides


def _tally(
    counter: Counter, pairs: list[tuple[int, int]], gold: list[Any], system: list[Any]
) -> None:
    counter["tp"] += len(pairs)
    counter["fp"] += len(system) - len(pairs)
    counter["fn"] += len(gold) - len(pairs)


def _unmatched(
    labels: dict[str, dict[str, int]],
    system: list[Any],
    pairs: list[tuple[int, int]],
    label_of: Any,
) -> None:
    """Count the system mentions that strict matching left alone, by label."""
    taken = {system_index for _, system_index in pairs}
    for index, item in enumerate(system):
        if index not in taken:
            labels.setdefault(label_of(item), _new_label())["unmatched_system"] += 1


def _label_rows(
    labels: dict[str, dict[str, int]], known: set[str], with_accuracy: bool = False
) -> dict[str, dict[str, Any]]:
    """One row per schema label, then any other label the data carries."""
    rows: dict[str, dict[str, Any]] = {}
    for label in sorted(known) + sorted(set(labels) - known):
        counts = labels.get(label, _new_label())
        row: dict[str, Any] = {
            "gold": counts["gold"],
            "matched_strict": counts["matched_strict"],
            "matched_lenient": counts["matched_lenient"],
            "recall_strict": metrics.ratio(counts["matched_strict"], counts["gold"]),
            "recall_lenient": metrics.ratio(counts["matched_lenient"], counts["gold"]),
            "unmatched_system": counts["unmatched_system"],
        }
        if with_accuracy:
            row["label_correct"] = counts["label_correct"]
            row["label_accuracy"] = metrics.ratio(
                counts["label_correct"], counts["matched_lenient"]
            )
        rows[label] = row
    return rows


def write_ambiguities(path: Path, sides: dict[str, GoldSide]) -> None:
    """``out/<exp>/gold_ambiguities.txt``. Always written, so a reader can
    tell "nothing ambiguous" from "not computed"."""
    lines = [
        "# Gold entity texts that are not unique in their sentence. The first occurrence is used.",
        "# status\tpaper_id\tsent_id\trole\toccurrences\ttext",
    ]
    rows = sorted(
        (a for side in sides.values() for a in side.ambiguities),
        key=lambda a: (a.paper_id, a.sent_id, a.role, a.text),
    )
    lines.extend(
        f"{a.status}\t{a.paper_id}\t{a.sent_id}\t{a.role}\t{a.occurrences}\t{a.text}" for a in rows
    )
    if not rows:
        lines.append("none")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_markdown(result: dict[str, Any]) -> str:
    """``scores.md``: the numbers of ``scores.json``, to be read."""
    counts, measures = result["counts"], result["measures"]
    lines = [
        f"# Scores: {result['experiment']}",
        "",
        f"Gold papers: {report.join(result['gold_papers'])} "
        f"({result['scope_sentences']} scope sentences). Gold: "
        f"{result['gold_mentions']['entity']} entity mentions, "
        f"{result['gold_mentions']['relation']} relations. System mentions inside the "
        f"scope: {result['system_mentions_in_scope']['entity']} entities, "
        f"{result['system_mentions_in_scope']['relation']} relations. "
        f"System rows outside the scope: {result['system_rows']['outside_scope']} of "
        f"{result['system_rows']['entity_and_relation']}; they count for nothing.",
        "",
        "## Measures",
        "",
    ]
    rows = []
    for kind in KINDS:
        for level, _ in LEVELS:
            c, m = counts[kind][level], measures[kind][level]
            rows.append(
                [
                    f"{kind} {level}",
                    c["tp"],
                    c["fp"],
                    c["fn"],
                    report.interval(m["precision"]),
                    report.interval(m["recall"]),
                    report.interval(m["f1"]),
                ]
            )
    lines.append(
        report.table(
            ["measure", "TP", "FP", "FN", "precision [95%]", "recall [95%]", "F1 [95%]"],
            rows,
        )
    )
    accuracy = result["label_accuracy"]
    lines += [
        "",
        "Label accuracy: among the lenient relation matches, the share whose system "
        f"predicate equals the gold relation: {accuracy['correct']} of "
        f"{accuracy['lenient_matches']} = {report.interval(accuracy['accuracy'])}.",
    ]
    for kind, title, extra, blank in (
        ("entity", "Per gold entity type", None, "(untyped)"),
        ("relation", "Per gold relation", "label accuracy (lenient)", "(no label)"),
    ):
        lines += ["", f"## {title}", ""]
        header = (
            [
                kind,
                "gold",
                "matched strict",
                "matched lenient",
                "recall strict",
                "recall lenient",
            ]
            + ([extra] if extra else [])
            + ["unmatched system, by its own label"]
        )
        rows = []
        quiet = 0
        for label, row in result["per_label"][kind].items():
            if not row["gold"] and not row["unmatched_system"]:
                quiet += 1  # a schema label with nothing to say
                continue
            cells = (
                [
                    label or blank,
                    row["gold"],
                    row["matched_strict"],
                    row["matched_lenient"],
                    report.interval(row["recall_strict"]),
                    report.interval(row["recall_lenient"]),
                ]
                + ([report.interval(row["label_accuracy"])] if extra else [])
                + [row["unmatched_system"]]
            )
            rows.append(cells)
        lines.append(report.table(header, rows))
        if quiet:
            lines += [
                "",
                f"{quiet} other schema {kind} label(s) have no gold and no system mention.",
            ]

    lines += ["", "## Graded precision", ""]
    graded = result["graded_precision"]
    if graded is None:
        lines.append("No grading sheet with verdicts found under out/grading/.")
    else:
        line = _precision_line(
            "Graded precision", result["experiment"], graded, "graded mapped rows only"
        )
        if not graded["comparable"]:
            line += " Too small to compare: fewer than 30 graded rows."
        lines.append(line)
        raw = result.get("raw_edge_precision")
        if raw is not None:
            lines += [
                "",
                _precision_line(
                    "Raw-edge precision",
                    result["experiment"],
                    raw,
                    "graded raw rows, kept apart from graded precision",
                ),
            ]
        lines += ["", f"Sample and frame sizes come from {graded['sizes_from']}."]

    found = result["gold_ambiguities"]
    lines += [
        "",
        "## Gold spans",
        "",
        f"{found[AMBIGUOUS]} gold entity text(s) occur more than once in their sentence; "
        f"the first occurrence was used. {found[NOT_FOUND]} are not in their sentence "
        "and count as misses. Listed in "
        f"out/{result['experiment']}/gold_ambiguities.txt.",
    ]
    if result["gold_references"]:
        lines.append(
            f"{result['gold_references']} gold entity mention(s) are references written as "
            "phrase=referent; the referent is what was matched, and it is never ambiguous."
        )
    if result["warnings"]:
        lines += ["", "## Warnings", ""]
        lines.extend(f"- {warning}" for warning in result["warnings"])
    return "\n".join(lines) + "\n"


def _precision_line(title: str, name: str, numbers: dict[str, Any], what: str) -> str:
    """One precision with its counts and where its rows came from."""
    counts = (
        f"accepted {numbers['accepted']}, rejected {numbers['rejected']}, "
        f"unsure {numbers['unsure']} (left out), unreadable {numbers['unreadable']}"
    )
    frame = numbers["frame"] if numbers["frame"] is not None else "unknown size"
    drawn = (
        f"graded {numbers['graded']} of a sample of {numbers['sample']}, from a frame of {frame}"
    )
    if numbers["precision"] is None:
        return f"{title} ({what}): no graded row for {name} ({counts}); {drawn}."
    return f"{title} ({what}): {counts}: {report.interval(numbers['precision'])}; {drawn}."


def write_outputs(
    repo: Repo, experiment: Experiment, result: dict[str, Any], sides: dict[str, GoldSide]
) -> None:
    """``scores.json``, ``scores.md`` and ``gold_ambiguities.txt``."""
    out = experiment.out("")
    out.mkdir(parents=True, exist_ok=True)
    (out / "scores.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (out / "scores.md").write_text(render_markdown(result), encoding="utf-8")
    write_ambiguities(out / "gold_ambiguities.txt", sides)
