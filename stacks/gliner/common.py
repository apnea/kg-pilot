"""Helpers shared by the GLiNER-stack job scripts (coref, ner, rel).

Nothing heavy is imported here: standard library and ``kgp_contract`` only, so
the host test-suite can exercise the pure logic without torch or spaCy.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Iterable, Sequence
from typing import Any

import kgp_contract as kc

Row = dict[str, Any]
Span = tuple[int, int]

#: Weights that ship with the image's pins and that ``warmup.py`` fetches.
#: See README.md for the alternatives that were measured.
DEFAULT_NER_MODEL = "gliner-community/gliner_medium-v2.5"
DEFAULT_REL_MODEL = "knowledgator/gliner-relex-large-v1.0"
DEFAULT_SPACY_MODEL = "en_core_web_sm"
DEFAULT_BATCH_SIZE = 8

#: Commit hashes on the Hugging Face Hub (as of 2026-12-24), so a warmed cache
#: and a later re-download hold the same weights. Other model ids load "main".
PINNED_REVISIONS = {
    DEFAULT_NER_MODEL: "88c3b98b57ad5e7d66fb209ed61c53f4b1fd05da",
    DEFAULT_REL_MODEL: "4aedc9226a5ac9e2f6b5ea3e91c1ee577c88a290",
}

#: Characters that are not part of a mention when they sit at its edge.
_EDGE_NOISE = "\"'`“”‘’«»„,;:!?"
_BRACKET_PAIRS = {"(": ")", "[": "]", "{": "}"}
_OPENERS = set(_BRACKET_PAIRS)
_CLOSERS = set(_BRACKET_PAIRS.values())
#: A full stop is dropped at the end of a mention only. Gold mentions carry
#: none, and "et al." or "0.5" keep theirs because theirs is not last.


def clamp01(text: str) -> float:
    """argparse type: a number from 0 to 1."""
    try:
        value = float(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from error
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"{text!r} is not between 0 and 1")
    return value


def positive_int(text: str) -> int:
    """argparse type: an integer of at least 1."""
    try:
        value = int(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from error
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text!r} is below 1")
    return value


def str2bool(text: str) -> bool:
    """argparse type for a flag that may come bare or with a value, so an
    experiment file can write ``with_descriptions: true`` or just list the flag."""
    if isinstance(text, bool):
        return text
    lowered = str(text).strip().lower()
    if lowered in {"1", "true", "yes", "on", ""}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"{text!r} is not true or false")


def spellings(flag: str) -> list[str]:
    """``--a-b`` and ``--a_b``: the runner turns an experiment file's key into
    a flag verbatim, so both spellings of a key must work."""
    return [flag, flag[:2] + flag[2:].replace("-", "_")]


def add_switch(parser: argparse.ArgumentParser, flag: str, help_text: str) -> None:
    """``--flag`` or ``--flag true|false``; off unless given."""
    parser.add_argument(
        *spellings(flag),
        dest=flag.lstrip("-").replace("-", "_"),
        nargs="?",
        const=True,
        default=False,
        type=str2bool,
        metavar="BOOL",
        help=help_text,
    )


def add_batch_size(parser: argparse.ArgumentParser, default: int) -> None:
    """``--batch-size N``; ``--batch_size`` is accepted as a spelling variant,
    so an experiment file may write the key either way."""
    parser.add_argument(
        *spellings("--batch-size"),
        dest="batch_size",
        type=positive_int,
        default=default,
        metavar="N",
        help=f"sentences per model call (default: {default})",
    )


def fail(message: str, code: int = 1) -> None:
    """Print one line to stderr and exit. Code 2 is reserved for contract
    errors, which ``kgp_contract.finish`` raises by itself."""
    sys.stderr.write(f"{message}\n")
    sys.exit(code)


def log(message: str) -> None:
    """Progress goes to stderr; stdout stays empty for the harness."""
    sys.stderr.write(f"{message}\n")
    sys.stderr.flush()


def score01(value: Any) -> float | None:
    """A model score as a float from 0 to 1, or ``None`` when it is missing.
    Scores outside the range are clipped: the contract rejects them."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return min(1.0, max(0.0, number))


def in_scope_sentences(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """The paper's in-scope sentences in file order (the contract's own rule)."""
    names = {section["section_id"]: section.get("name") for section in doc["sections"]}
    return [
        sentence
        for sentence in kc.iter_sentences(doc)
        if sentence["text"].strip()
        and kc.is_in_scope(sentence, names.get(sentence.get("section_id")))
    ]


def label_prompts(schema: kc.Schema, with_descriptions: bool) -> Any:
    """Entity labels for a GLiNER model: the schema's names, or a
    name-to-description mapping with which GLiNER prompts on the description
    and still reports the name. Descriptions must differ; a repeated one gets
    its label appended."""
    if not with_descriptions:
        return schema.entity_labels
    seen: dict[str, int] = {}
    for description in schema.entities.values():
        seen[description] = seen.get(description, 0) + 1
    mapping: dict[str, str] = {}
    for label, description in schema.entities.items():
        mapping[label] = (
            description if seen[description] == 1 else f"{description} ({label})"
        )
    return mapping


def _match_depth(chunk: str, opener: str) -> int | None:
    """Index in ``chunk`` at which the bracket opened at ``chunk[0]`` closes,
    or ``None`` when it never closes inside ``chunk``."""
    closer = _BRACKET_PAIRS[opener]
    depth = 0
    for position, character in enumerate(chunk):
        if character == opener:
            depth += 1
        elif character == closer:
            depth -= 1
            if depth == 0:
                return position
    return None


def _match_from_end(chunk: str, closer: str) -> int | None:
    """Index in ``chunk`` of the bracket that ``chunk[-1]`` closes, or ``None``
    when its opener lies outside ``chunk``."""
    opener = next(key for key, value in _BRACKET_PAIRS.items() if value == closer)
    depth = 0
    for position in range(len(chunk) - 1, -1, -1):
        character = chunk[position]
        if character == closer:
            depth += 1
        elif character == opener:
            depth -= 1
            if depth == 0:
                return position
    return None


def _trailing_noise(chunk: str) -> bool:
    """True when the last character of a span is not worth keeping: whitespace,
    a dangling hyphen, punctuation or a full stop."""
    last = chunk[-1]
    return last.isspace() or last in _EDGE_NOISE or last in "-."


def trim_span(text: str, start: int, end: int) -> Span | None:
    """Move ``[start, end)`` inward until the edges are worth keeping.

    Models that split on whitespace hand back whole tokens, so a span can carry
    a stray bracket, quote or full stop. Edge noise goes; a bracket pair that
    wraps the whole span goes with it ("(x)" becomes "x"); a bracket that is
    matched inside the span stays ("(a) and (b)" is kept whole). Returns
    ``None`` when nothing is left. The result always selects a substring of
    ``text``: callers must quote ``text[start:end]``, never a string of their own.
    """
    while start < end:
        chunk = text[start:end]
        first, last = chunk[0], chunk[-1]
        if first in _OPENERS:
            closing = _match_depth(chunk, first)
            if closing == len(chunk) - 1 and len(chunk) > 1:
                start += 1  # "(x)": the pair wraps the span
                end -= 1
                continue
            if closing is None:
                start += 1  # "(x": the opener is never closed inside the span
                continue
        if last in _CLOSERS and _match_from_end(chunk, last) is None:
            end -= 1  # "x)": the closer was opened outside the span
        elif first.isspace() or first in _EDGE_NOISE:
            start += 1
        elif _trailing_noise(chunk):
            end -= 1
        else:
            break
    if start >= end or not any(character.isalnum() for character in text[start:end]):
        return None  # nothing but brackets, punctuation or spaces
    return (start, end)


def overlapping(rows: Sequence[Row], start: int, end: int) -> list[Row]:
    """Rows of one sentence whose ``subject`` span overlaps ``[start, end)``."""
    hits = []
    for row in rows:
        row_start, row_end = row.get("subject_start"), row.get("subject_end")
        if row_start is None or row_end is None:
            continue
        if row_start < end and start < row_end:
            hits.append(row)
    return hits


def best_overlap(rows: Sequence[Row], start: int, end: int) -> Row | None:
    """The row whose span fits ``[start, end)`` best: an exact match, else the
    largest overlap, and among equal overlaps the narrower row."""
    hits = overlapping(rows, start, end)
    if not hits:
        return None
    return max(
        hits,
        key=lambda row: (
            (row["subject_start"], row["subject_end"]) == (start, end),
            min(end, row["subject_end"]) - max(start, row["subject_start"]),
            -(row["subject_end"] - row["subject_start"]),
        ),
    )


def type_from_entities(
    by_sentence: dict[str, list[Row]], sent_id: str, start: int, end: int
) -> str:
    """Entity type of the upstream ``ner`` row that overlaps a span best."""
    row = best_overlap(by_sentence.get(sent_id, []), start, end)
    return row["subject_type"] if row else ""


def index_coref(rows: Iterable[Row]) -> dict[str, list[Row]]:
    """``coref`` rows grouped by ``sent_id``."""
    grouped: dict[str, list[Row]] = {}
    for row in rows:
        if row["record_type"] == "coref" and row.get("subject_start") is not None:
            grouped.setdefault(row["sent_id"], []).append(row)
    return grouped


def resolve_argument(
    coref_rows: dict[str, list[Row]], sent_id: str, start: int, end: int
) -> str:
    """Antecedent text for a pronoun argument, or ``""``.

    An exact offset match wins. Otherwise the first ``coref`` mention that lies
    inside the argument is used, so a coordinated pronoun ("they both") still
    resolves.
    """
    candidates = coref_rows.get(sent_id, [])
    for row in candidates:
        if row["subject_start"] == start and row["subject_end"] == end:
            return row["object"]
    for row in candidates:
        if start <= row["subject_start"] and row["subject_end"] <= end:
            return row["object"]
    return ""


def pick_antecedent(
    mention: Span, mentions: Sequence[tuple[int, int, bool]], most_specific: int
) -> int | None:
    """Choose the antecedent of a pronoun from one coreference chain.

    ``mention`` is the pronoun's own ``[start, end)`` span. ``mentions`` holds
    the chain's mentions in text order as ``(start, end, is_pronoun)``.
    ``most_specific`` is the index of the chain's longest mention, which is the
    one coreferee itself treats as the best description of the entity.

    A full noun phrase that precedes the pronoun is wanted, never another
    pronoun. The most specific mention wins when it qualifies; otherwise the
    nearest earlier non-pronoun mention. Returns the index of the chosen
    mention, or ``None`` when there is nothing to link to.
    """
    if not mentions:
        return None
    best = mentions[most_specific]
    if not best[2] and best[1] <= mention[0]:
        return most_specific
    earlier = [
        index
        for index, item in enumerate(mentions)
        if not item[2] and item[1] <= mention[0]
    ]
    if not earlier:
        return None
    return max(earlier, key=lambda index: mentions[index][0])


def strip_leading_determiner(text: str, start: int, end: int, det_end: int) -> Span:
    """Drop a leading determiner ("the method" becomes "method") when
    ``det_end`` marks where the determiner ends inside the span. The spaces
    after it go too. A span that would be left empty keeps its determiner."""
    if start < det_end < end:
        while det_end < end and text[det_end].isspace():
            det_end += 1
        if text[det_end:end].strip():
            return (det_end, end)
    return (start, end)


def log_timing(
    component: str,
    device: str,
    sentences: int,
    load_s: float,
    infer_s: float,
    batch_size: int,
) -> None:
    """One machine-readable line per run: where, how many sentences, how long.
    On CUDA it adds PyTorch's own peak; the host's nvidia-smi sees the whole card."""
    peak = ""
    if device == "cuda":
        import torch

        peak = (
            f" torch_peak_allocated_mib={torch.cuda.max_memory_allocated() / 2**20:.0f}"
            f" torch_peak_reserved_mib={torch.cuda.max_memory_reserved() / 2**20:.0f}"
        )
    per_sentence = infer_s / max(1, sentences)
    log(
        f"TIMING component={component} device={device} sentences={sentences} "
        f"load_s={load_s:.2f} infer_s={infer_s:.2f} seconds_per_sentence={per_sentence:.4f} "
        f"batch_size={batch_size}{peak}"
    )


def next_batch_sizes(batch_size: int) -> list[int]:
    """The batch sizes to try when a CUDA run runs out of memory: the requested
    one, then each halving down to one sentence per call."""
    sizes = [batch_size]
    while sizes[-1] > 1:
        sizes.append(max(1, sizes[-1] // 2))
    return sizes
