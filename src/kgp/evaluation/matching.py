"""Matching rules between gold rows and system rows, inside one sentence.

Fixed here, before any result exists (plan step A7).

- An entity mention is a text and a type. Its key is ``AliasTable.key(text)``,
  the same reduction on both sides.
- Entity strict: same key and same type.
  Entity lenient: same key, or token Jaccard of at least 0.5 between the two
  mention texts (``kgp_contract.token_jaccard``); the type is ignored.
- Relation strict: strict subject, strict object, equal predicate.
  Relation lenient: lenient subject and lenient object, any predicate.
- Inside one sentence, mentions with the same strict identity count once on
  both sides. The gold marks an entity once; a tagger may emit it twice.
- Matching is one to one inside a sentence. Candidate pairs are taken in
  order of token overlap, highest first; a pair is skipped when either side
  is already matched. Ties go to the earlier gold mention, then to the
  earlier system mention. The overlap of a relation pair is the mean of its
  subject and object overlaps.

The gold side also locates each entity text in its sentence
(``locate``): a unique occurrence is used; several occurrences take the
first and are reported.

A gold entity cell may be a reference, ``phrase=referent`` (rule 3 of the
marking guide): when a sentence says "it", "this method" or "this dataset",
the human writes the phrase as the sentence spells it, an equals sign, then
the entity as the paper names it elsewhere. For matching, a reference is its
referent; the phrase is ignored. The referent is never looked for in the
sentence, so a reference is never ambiguous. The form belongs to gold cells
only: a system mention is an exact substring of its sentence and is taken as
it is.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import kgp_contract as contract

#: Token Jaccard at which two mentions count as the same entity, lenient.
LENIENT_JACCARD = 0.5


@dataclass(frozen=True)
class Mention:
    """An entity mention: its text, its canonical key and its schema type
    (``""`` when untyped). The gold side also knows where it sits, unless it
    is a reference (``reference``), whose referent is not in the sentence."""

    text: str
    key: str
    type: str
    start: int | None = None
    end: int | None = None
    #: How often the gold text occurs in its sentence (0: not there).
    occurrences: int = 1
    reference: bool = False


@dataclass(frozen=True)
class Relation:
    """A subject-predicate-object claim."""

    subject: Mention
    predicate: str
    object: Mention


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    occurrences: int


def locate(sentence: str | None, text: str) -> Span:
    """Where ``text`` sits in ``sentence``: the first occurrence and how many
    there are (overlapping ones included). A missing sentence, or a text that
    is not in it, gives no span and no occurrence."""
    if not sentence or not text:
        return Span(0, 0, 0)
    occurrences = 0
    position = sentence.find(text)
    while position != -1:
        occurrences += 1
        position = sentence.find(text, position + 1)
    if not occurrences:
        return Span(0, 0, 0)
    start = sentence.find(text)
    return Span(start, start + len(text), occurrences)


def split_reference(text: str) -> tuple[str, str | None]:
    """A gold cell as ``(phrase, referent)``.

    ``this dataset=Panoradio data set`` gives ``("this dataset", "Panoradio
    data set")``, both stripped, split at the first ``=``. A cell without
    ``=``, or with nothing after it, is a plain mention and gives
    ``(text, None)``.
    """
    phrase, separator, referent = text.partition("=")
    if not separator or not referent.strip():
        return text, None
    return phrase.strip(), referent.strip()


def mention(
    text_value: str,
    type_value: str,
    aliases: contract.AliasTable,
    sentence: str | None = None,
) -> Mention:
    """A mention from a cell, taken as it is: text and type stripped, key
    through the alias table, and (with a sentence) its span."""
    text_value = text_value.strip()
    type_value = type_value.strip()
    if sentence is None:
        return Mention(text_value, aliases.key(text_value), type_value)
    span = locate(sentence, text_value)
    return Mention(
        text_value,
        aliases.key(text_value),
        type_value,
        span.start if span.occurrences else None,
        span.end if span.occurrences else None,
        span.occurrences,
    )


def gold_mention(
    cell: str, type_value: str, aliases: contract.AliasTable, sentence: str | None
) -> Mention:
    """A mention from a gold cell.

    A reference ``phrase=referent`` is its referent, keyed and matched as
    that, and never located in the sentence. Anything else is a plain
    mention, located in the sentence."""
    _, referent = split_reference(cell.strip())
    if referent is not None:
        return Mention(referent, aliases.key(referent), type_value.strip(), reference=True)
    return mention(cell, type_value, aliases, sentence)


def identity(value: Mention | Relation) -> tuple[Any, ...]:
    """The strict identity of a mention or a relation inside a sentence."""
    if isinstance(value, Relation):
        return (*identity(value.subject), value.predicate, *identity(value.object))
    return (value.key, value.type)


def collapse(items: Sequence[Any]) -> list[Any]:
    """One item per strict identity, the first one, in order."""
    seen: set[tuple[Any, ...]] = set()
    kept: list[Any] = []
    for item in items:
        mark = identity(item)
        if mark in seen:
            continue
        seen.add(mark)
        kept.append(item)
    return kept


def entity_pair(gold: Mention, system: Mention, strict: bool) -> float | None:
    """The token overlap of two entity mentions when they match, else ``None``."""
    same_key = gold.key == system.key
    overlap = contract.token_jaccard(gold.text, system.text)
    if strict:
        return overlap if same_key and gold.type == system.type else None
    return overlap if same_key or overlap >= LENIENT_JACCARD else None


def relation_pair(gold: Relation, system: Relation, strict: bool) -> float | None:
    """The overlap of two relations when they match, else ``None``: the mean
    of the subject and object overlaps."""
    subject = entity_pair(gold.subject, system.subject, strict)
    if subject is None:
        return None
    obj = entity_pair(gold.object, system.object, strict)
    if obj is None:
        return None
    if strict and gold.predicate != system.predicate:
        return None
    return (subject + obj) / 2


def greedy_pairs(candidates: Sequence[tuple[float, int, int]]) -> list[tuple[int, int]]:
    """Take candidate ``(overlap, gold index, system index)`` pairs in order
    of overlap, highest first, skipping any whose sides are taken. Ties go to
    the lower gold index, then to the lower system index."""
    taken_gold: set[int] = set()
    taken_system: set[int] = set()
    pairs: list[tuple[int, int]] = []
    for _, gold_index, system_index in sorted(candidates, key=lambda c: (-c[0], c[1], c[2])):
        if gold_index in taken_gold or system_index in taken_system:
            continue
        taken_gold.add(gold_index)
        taken_system.add(system_index)
        pairs.append((gold_index, system_index))
    return pairs


def match_pairs(
    gold: Sequence[Any],
    system: Sequence[Any],
    pair: Callable[[Any, Any], float | None],
) -> list[tuple[int, int]]:
    """One-to-one matching of two lists inside a sentence. Returns the
    ``(gold index, system index)`` pairs that matched."""
    candidates: list[tuple[float, int, int]] = []
    for gold_index, gold_item in enumerate(gold):
        for system_index, system_item in enumerate(system):
            overlap = pair(gold_item, system_item)
            if overlap is not None:
                candidates.append((overlap, gold_index, system_index))
    return greedy_pairs(candidates)


def match_entities(
    gold: Sequence[Mention], system: Sequence[Mention], strict: bool
) -> list[tuple[int, int]]:
    return match_pairs(gold, system, lambda g, s: entity_pair(g, s, strict))


def match_relations(
    gold: Sequence[Relation], system: Sequence[Relation], strict: bool
) -> list[tuple[int, int]]:
    return match_pairs(gold, system, lambda g, s: relation_pair(g, s, strict))
