"""Canonical entities and triples: the cleanup stage (contract/README.md,
section 9).

A canonical entity is an ``AliasTable.key()`` of the mention the graph uses:
``graph_subject(row)`` for a subject, ``graph_object(row)`` for an object. Its
display form is what the alias table lists, else its most frequent surface
form. Its type is the majority vote among the typed rows that mention it.

A canonical triple is one row per distinct (subject key, edge label, object
key) over the ``relation`` rows. The edge label is the row's schema label, or
``raw/`` plus a slug of the raw predicate when the row has none. Each triple
carries its provenance: the raw predicates, the supporting rows, the papers,
the sentence ids and the first supporting sentence's text.

``coref`` rows are links, not mentions, and add no entity.
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import kgp_contract as kc

Row = dict[str, Any]
TripleKey = tuple[str, str, str]
RAW_PREFIX = "raw/"
MAX_RAW_PREDICATES = 20
MAX_SLUG = 72
MAX_SURFACES = 10


def raw_slug(phrase: str) -> str:
    """A slug of a raw predicate, safe as an edge label. A phrase with
    nothing to slug gets a digest instead; a very long one is cut and gets a
    digest appended, so two long phrases that share their start stay apart."""
    slug = kc.slugify(phrase)
    if not slug:
        return "x" + _digest(kc.normalize(phrase))[:8]
    if len(slug) > MAX_SLUG:
        return f"{slug[:MAX_SLUG]}-{_digest(slug)[:6]}"
    return slug


def _digest(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8"), usedforsecurity=False).hexdigest()


def edge_label(row: Row) -> str:
    """The label of a ``relation`` row's edge: its schema label, or
    ``raw/<slug>`` of its raw predicate."""
    return row["predicate"] or RAW_PREFIX + raw_slug(row["raw_predicate"] or "")


@dataclass
class _Entity:
    rows: int = 0
    types: Counter[str] = field(default_factory=Counter)
    surfaces: Counter[str] = field(default_factory=Counter)
    papers: list[str] = field(default_factory=list)
    components: list[str] = field(default_factory=list)

    def add(self, mention: str, label: str, paper_id: str, component: str) -> None:
        self.rows += 1
        self.surfaces[mention] += 1
        if label:
            self.types[label] += 1
        if paper_id not in self.papers:
            self.papers.append(paper_id)
        if component not in self.components:
            self.components.append(component)

    def row(self, key: str, alias: kc.AliasTable) -> dict[str, Any]:
        # Counter.most_common keeps the first-seen order among equals.
        type_ = self.types.most_common(1)[0][0] if self.types else ""
        display = alias.display(key) or self.surfaces.most_common(1)[0][0]
        return {
            "key": key,
            "type": type_,
            "display": display,
            "n_rows": self.rows,
            "paper_ids": sorted(self.papers),
            "components": sorted(self.components),
            "surfaces": [mention for mention, _ in self.surfaces.most_common(MAX_SURFACES)],
        }


#: Mentions that must never become entities: pronouns and the bare function
#: words that survive as OpenIE or RelEx arguments. Applied to the normalized
#: key, so casing and punctuation never smuggle them through.
GENERIC_MENTIONS = frozenset(
    {
        "it",
        "its",
        "they",
        "them",
        "their",
        "we",
        "us",
        "our",
        "you",
        "your",
        "he",
        "she",
        "his",
        "her",
        "this",
        "that",
        "these",
        "those",
        "there",
        "which",
        "who",
        "whose",
        "whom",
        "what",
        "when",
        "where",
        "how",
        "one",
        "ones",
        "both",
        "each",
        "such",
    }
)


def is_generic(mention: str) -> bool:
    """True when a mention must not become an entity: a pronoun or bare
    function word, a single character (formula debris such as ``n``, ``x``),
    or a bare number (``3``, ``1.4``)."""
    key = kc.normalize(mention)
    if not key or key in GENERIC_MENTIONS:
        return True
    if len(key.replace(" ", "")) <= 1:
        return True
    return key.replace(".", "", 1).isdigit()


def build_entities(
    rows: Iterable[Row], alias: kc.AliasTable
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], int]:
    """The canonical entities of some rows: as a list sorted by support, as
    a dictionary by key, and the number of mentions with no key or dropped
    as generic."""
    entities: dict[str, _Entity] = defaultdict(_Entity)
    keyless = 0
    generic = 0
    for row in rows:
        kind = row.get("record_type")
        if kind == "entity":
            sides = ((kc.graph_subject(row), row["subject_type"]),)
        elif kind == "relation":
            sides = (
                (kc.graph_subject(row), row["subject_type"]),
                (kc.graph_object(row), row["object_type"]),
            )
        else:
            continue
        for mention, label in sides:
            key = alias.key(mention) if mention else ""
            if not key:
                keyless += 1
                continue
            if is_generic(mention):
                generic += 1
                continue
            entities[key].add(mention, label or "", row["paper_id"], row["component"])
    table = [entity.row(key, alias) for key, entity in entities.items()]
    table.sort(key=lambda item: (-item["n_rows"], item["key"]))
    by_key = {item["key"]: item for item in table}
    return table, by_key, keyless + generic


def group_relations(
    rows: Iterable[Row], alias: kc.AliasTable
) -> tuple[dict[TripleKey, list[Row]], int]:
    """The ``relation`` rows grouped by (subject key, edge label, object
    key), in order of first appearance, and the number of rows whose subject
    or object has no key."""
    groups: dict[TripleKey, list[Row]] = {}
    keyless = 0
    for row in rows:
        if row.get("record_type") != "relation":
            continue
        subject = alias.key(kc.graph_subject(row))
        obj = alias.key(kc.graph_object(row))
        if not subject or not obj:
            keyless += 1
            continue
        groups.setdefault((subject, edge_label(row), obj), []).append(row)
    return groups, keyless


def build_triples(
    groups: Mapping[TripleKey, Sequence[Row]],
    entities: Mapping[str, Mapping[str, Any]],
    sentence_text: Mapping[str, str],
) -> list[dict[str, Any]]:
    """One row per canonical triple, sorted by support, then by key."""
    triples: list[dict[str, Any]] = []
    for (subject, label, obj), support in groups.items():
        predicates = Counter(row["raw_predicate"] for row in support)
        papers: list[str] = []
        sent_ids: list[str] = []
        components: list[str] = []
        scores = [float(row["score"]) for row in support if isinstance(row["score"], (int, float))]
        for row in support:
            if row["paper_id"] not in papers:
                papers.append(row["paper_id"])
            if row["sent_id"] not in sent_ids:
                sent_ids.append(row["sent_id"])
            if row["component"] not in components:
                components.append(row["component"])
        first = support[0]["sent_id"]
        triples.append(
            {
                "subject_key": subject,
                "subject_type": entities.get(subject, {}).get("type", ""),
                "subject_display": entities.get(subject, {}).get("display", subject),
                "predicate": label,
                "object_key": obj,
                "object_type": entities.get(obj, {}).get("type", ""),
                "object_display": entities.get(obj, {}).get("display", obj),
                "raw_predicates": [
                    phrase for phrase, _ in predicates.most_common(MAX_RAW_PREDICATES)
                ],
                "n_rows": len(support),
                "paper_ids": sorted(papers),
                "sent_ids": sent_ids,
                "components": sorted(components),
                "first_sent_id": first,
                "sentence_text": sentence_text.get(first, ""),
                "mean_score": sum(scores) / len(scores) if scores else None,
            }
        )
    triples.sort(
        key=lambda item: (
            -item["n_rows"],
            item["subject_key"],
            item["predicate"],
            item["object_key"],
        )
    )
    return triples


def sentence_texts(docs: Mapping[str, dict[str, Any]]) -> dict[str, str]:
    """``sent_id -> text`` over several parsed papers."""
    texts: dict[str, str] = {}
    for doc in docs.values():
        texts.update(kc.sentence_index(doc))
    return texts
