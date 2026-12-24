"""The ``openie`` component: CoreNLP OpenIE triples as ``relation`` rows.

It runs on the host against the CoreNLP service (contract/README.md, section
7). One in-scope sentence goes out per request, a few requests in parallel.
One ``relation`` row comes back per OpenIE triple:

- ``subject`` and ``object`` are the exact sentence substrings the triple's
  spans point at, with their character offsets;
- ``raw_predicate`` is OpenIE's relation phrase;
- ``predicate`` is the label the rule table gives that phrase, or ``""``
  when no rule matches or the label is not in the schema;
- a triple whose phrase a ``drop`` rule matches is not written at all. A bare
  copula ("is", "are", "is in") states no relation; it would only become a
  ``raw/`` edge and a row to grade by hand. It is counted as dropped;
- the entity types come from the upstream ``ner`` rows that overlap the
  arguments, when the stack has any;
- ``score`` is null: CoreNLP's JSON output carries no confidence.

The span interpretation lives in :func:`span_to_offsets`, in one place.
Verified against CoreNLP 4.6.0 on 2026-12-24: ``subjectSpan`` and the like
are half-open ``[start, end)`` ranges of token positions inside the sentence
entry (0-based, into ``tokens``), and each token's ``characterOffsetBegin``
and ``characterOffsetEnd`` count UTF-16 code units of the text that was sent.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import kgp_contract as kc

from kgp.errors import ServiceError
from kgp.paths import Repo
from kgp.rules import DEFAULT_RULES, DROP, RuleTable
from kgp.services import CoreNlpClient

COMPONENT = "openie"
#: ``token``: spans are token positions, mapped to characters through the
#: tokens' offsets. ``char``: spans are character offsets into the sentence.
SPAN_MODE = "token"
DEFAULT_WORKERS = 4
#: How many of the most frequent unmapped phrases the report lists.
MAX_PHRASES = 10
ATTEMPTS = 3
RETRY_PAUSE = 1.0

Row = dict[str, Any]


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def parse_span(span: Any) -> tuple[int, int] | None:
    """One span value as a half-open ``[start, end)`` range, or ``None``.
    CoreNLP sends ``[start, end]``; an object with ``begin`` and ``end`` or
    ``start`` and ``end`` is read as well."""
    if isinstance(span, dict):
        begin, end = span.get("begin", span.get("start")), span.get("end")
    elif isinstance(span, (list, tuple)) and len(span) == 2:
        begin, end = span
    else:
        return None
    if not (_is_int(begin) and _is_int(end)):
        return None
    return int(begin), int(end)


def java_length(text: str) -> int:
    """The length of ``text`` as Java counts it: UTF-16 code units."""
    return len(text.encode("utf-16-le")) // 2


def java_substring(text: str, start: int, end: int) -> str:
    """``text.substring(start, end)``: offsets in UTF-16 code units."""
    raw = text.encode("utf-16-le")
    return raw[2 * start : 2 * end].decode("utf-16-le", errors="replace")


def span_to_offsets(
    span: Any, tokens: Sequence[dict[str, Any]], text: str
) -> tuple[int, int] | None:
    """Character offsets of one OpenIE span in ``text``, or ``None`` when the
    span cannot be resolved.

    This is the one place that interprets a span. ``SPAN_MODE`` says what the
    two numbers mean; everything downstream works on the character offsets
    this returns.
    """
    parsed = parse_span(span)
    if parsed is None:
        return None
    begin, end = parsed
    if SPAN_MODE == "token":
        if not 0 <= begin < end <= len(tokens):
            return None
        first, last = tokens[begin], tokens[end - 1]
        begin, end = first.get("characterOffsetBegin"), last.get("characterOffsetEnd")
        if not (_is_int(begin) and _is_int(end)):
            return None
    if not 0 <= begin < end <= java_length(text):
        return None
    piece = java_substring(text, begin, end)
    if not piece.strip():
        return None
    # Python counts code points; the contract's offsets are Python's.
    start = len(java_substring(text, 0, begin))
    return start + (len(piece) - len(piece.lstrip())), start + len(piece.rstrip())


def type_at(entities: Sequence[Row], start: int, end: int) -> str:
    """The label of the ``ner`` row that overlaps ``[start, end)`` most. Ties
    go to the shorter row, then to the earlier one."""
    best: tuple[int, int, int] | None = None
    label = ""
    for row in entities:
        row_start, row_end = row.get("subject_start"), row.get("subject_end")
        if not isinstance(row_start, int) or not isinstance(row_end, int):
            continue
        overlap = min(end, row_end) - max(start, row_start)
        if overlap <= 0:
            continue
        key = (overlap, -(row_end - row_start), -row_start)
        if best is None or key > best:
            best, label = key, row.get("subject_type") or ""
    return label


def rows_for_sentence(
    paper_id: str,
    sent_id: str,
    text: str,
    answer: dict[str, Any],
    entities: Sequence[Row],
    rules: RuleTable,
    schema: kc.Schema,
    component: str = COMPONENT,
) -> tuple[list[Row], Counter[str]]:
    """The ``relation`` rows of one sentence's OpenIE answer, and a count of
    what became of each triple."""
    counts: Counter[str] = Counter()
    rows: list[Row] = []
    seen: set[tuple[int, int, str, int, int]] = set()
    entries = answer.get("sentences") if isinstance(answer.get("sentences"), list) else []
    for entry in entries:
        tokens = entry.get("tokens") if isinstance(entry, dict) else None
        tokens = [token for token in tokens if isinstance(token, dict)] if tokens else []
        triples = entry.get("openie") if isinstance(entry, dict) else None
        for triple in triples or []:
            if not isinstance(triple, dict):
                continue
            counts["triples"] += 1
            relation = triple.get("relation")
            if not isinstance(relation, str) or not relation.strip():
                counts["no_relation"] += 1
                continue
            label = rules.lookup(relation) or ""
            if label == DROP:
                counts["dropped"] += 1  # decided before any span work
                continue
            subject = span_to_offsets(triple.get("subjectSpan"), tokens, text)
            obj = span_to_offsets(triple.get("objectSpan"), tokens, text)
            if subject is None or obj is None:
                counts["span_unresolved"] += 1
                continue
            identity = (subject[0], subject[1], relation, obj[0], obj[1])
            if identity in seen:
                counts["duplicate"] += 1
                continue
            seen.add(identity)
            if not label:
                counts["unmapped"] += 1
            elif not schema.is_relation(label):
                counts["label_outside_schema"] += 1
                label = ""
            else:
                counts["mapped"] += 1
            row = kc.relation(
                paper_id,
                sent_id,
                component,
                text[subject[0] : subject[1]],
                text[obj[0] : obj[1]],
                predicate=label,
                raw_predicate=relation,
                subject_type=type_at(entities, *subject),
                object_type=type_at(entities, *obj),
                subject_start=subject[0],
                subject_end=subject[1],
                object_start=obj[0],
                object_end=obj[1],
            )
            rows.append(row)
    return rows, counts


def _request(client: CoreNlpClient, text: str) -> dict[str, Any]:
    """One request, retried while the failure looks transient."""
    for attempt in range(1, ATTEMPTS + 1):
        try:
            return client.openie(text)
        except ServiceError as error:
            transient = error.status_code is None or error.status_code >= 500
            if not transient or attempt == ATTEMPTS:
                raise
            time.sleep(RETRY_PAUSE * attempt)
    raise ServiceError("CoreNLP request did not finish")  # pragma: no cover - loop always returns


def extract(
    repo: Repo,
    doc: dict[str, Any],
    upstream: dict[str, list[Row]],
    params: dict[str, Any],
    schema: kc.Schema,
    client: CoreNlpClient,
    workers: int = DEFAULT_WORKERS,
) -> tuple[list[Row], dict[str, Any]]:
    """The rows of the ``openie`` component for one parsed paper.

    ``upstream`` holds the ``ner`` rows of the paper, when the stack has
    that role. Raises ``ServiceError`` when any sentence fails, so that a
    half-finished stage is never cached.
    """
    rules_path = repo.resolve(str(params.get("rules") or DEFAULT_RULES))
    rules = RuleTable.from_csv(rules_path)
    if "workers" in params:
        workers = max(1, int(params["workers"]))
    sentences = kc.sentence_index(doc)
    in_scope = kc.scope_ids(doc)
    entities: dict[str, list[Row]] = {}
    for row in upstream.get("ner", []):
        if row.get("record_type") == "entity":
            entities.setdefault(row["sent_id"], []).append(row)

    texts = [sentences[sent_id] for sent_id in in_scope]
    started = time.perf_counter()
    answers: list[tuple[str, dict[str, Any] | None, str | None]] = []
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="kgp-openie") as pool:
        futures = [
            (sent_id, pool.submit(_request, client, text))
            for sent_id, text in zip(in_scope, texts, strict=True)
        ]
        for sent_id, future in futures:
            try:
                answers.append((sent_id, future.result(), None))
            except (ServiceError, OSError, ValueError) as error:
                answers.append((sent_id, None, f"{type(error).__name__}: {error}"))

    failed = [(sent_id, reason) for sent_id, _, reason in answers if reason is not None]
    if failed:
        shown = "; ".join(f"{sent_id}: {reason}" for sent_id, reason in failed[:3])
        raise ServiceError(
            f"CoreNLP failed on {len(failed)} of {len(in_scope)} sentence(s): {shown}"
        )

    rows: list[Row] = []
    counts: Counter[str] = Counter()
    by_label: Counter[str] = Counter()
    unmapped_phrases: Counter[str] = Counter()
    for sent_id, answer, _ in answers:
        found, tally = rows_for_sentence(
            doc["paper_id"],
            sent_id,
            sentences[sent_id],
            answer or {},
            entities.get(sent_id, []),
            rules,
            schema,
        )
        rows.extend(found)
        counts.update(tally)
        for row in found:
            if row["predicate"]:
                by_label[row["predicate"]] += 1
            elif rules.lookup(row["raw_predicate"]) is None:  # not a label outside the schema
                unmapped_phrases[row["raw_predicate"]] += 1
            counts["typed_subject"] += bool(row["subject_type"])
            counts["typed_object"] += bool(row["object_type"])
    stats: dict[str, Any] = {
        "sentences": len(in_scope),
        "rows": len(rows),
        "triples": counts["triples"],
        "mapped": counts["mapped"],
        "unmapped": counts["unmapped"],
        "dropped": counts["dropped"],
        "label_outside_schema": counts["label_outside_schema"],
        "span_unresolved": counts["span_unresolved"],
        "no_relation": counts["no_relation"],
        "duplicate": counts["duplicate"],
        "typed_subjects": counts["typed_subject"],
        "typed_objects": counts["typed_object"],
        "by_label": dict(sorted(by_label.items())),
        "unmapped_phrases": [list(pair) for pair in unmapped_phrases.most_common(MAX_PHRASES)],
        "http_seconds": round(time.perf_counter() - started, 3),
        "rules": repo.rel(rules_path),
        "workers": workers,
    }
    return rows, stats
