"""The ``sentences.json`` format: one parsed paper.

Stdlib only, Python 3.8+. The normative text is ``contract/README.md``.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, Iterator, List, Optional

PAPER_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,63}$")
SENT_ID_RE = re.compile(r"^(?P<paper>[a-z0-9][a-z0-9_.-]{0,63})-S(?P<n>\d{4,})$")
SECTION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,31}$")

#: What a sentence is. ``title`` and ``heading`` are labels. ``abstract`` and
#: ``prose`` are the sentences extraction works on (``IN_SCOPE_KINDS``).
#: ``caption``, ``reference`` and ``other`` are kept for provenance only.
SENTENCE_KINDS = ("title", "abstract", "heading", "prose", "caption", "reference", "other")
IN_SCOPE_KINDS = ("abstract", "prose")

DOCUMENT_KEYS = ("paper_id", "title", "source_file", "parser", "meta", "sections", "sentences")
PARSER_KEYS = ("name", "version")


class ContractError(ValueError):
    """A file breaks the contract. The message lists every problem found."""


def slugify(text: str) -> str:
    """Turn a file stem into a ``paper_id``: lower case, ``[a-z0-9_.-]``.
    A dot survives only between two digits, as in ``2312.00964v3``."""
    slug = re.sub(r"[^a-z0-9.]+", "-", text.strip().lower())
    slug = re.sub(r"(?<=\d)\.(?=\d)", "\0", slug)
    slug = slug.replace(".", "-").replace("\0", ".")
    return re.sub(r"-{2,}", "-", slug).strip("-")


def make_sent_id(paper_id: str, n: int) -> str:
    """Sentence ids are ``<paper_id>-S<four or more digits>``."""
    return f"{paper_id}-S{n:04d}"


def new_document(
    paper_id: str,
    title: str,
    source_file: str,
    parser_name: str,
    parser_version: str,
    meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """An empty sentences document with the required keys in place."""
    return {
        "paper_id": paper_id,
        "title": title,
        "source_file": source_file,
        "parser": {"name": parser_name, "version": parser_version},
        "meta": meta or {},
        "sections": [],
        "sentences": [],
    }


def add_section(
    doc: Dict[str, Any], section_id: str, name: str, number: Optional[str] = None
) -> None:
    """Append a section. ``section_id`` is unique inside the paper."""
    doc["sections"].append({"section_id": section_id, "name": name, "number": number})


def add_sentence(doc: Dict[str, Any], section_id: Optional[str], kind: str, text: str) -> str:
    """Append a sentence and return its id. Ids number up in file order."""
    text = " ".join(text.split())
    sent_id = make_sent_id(doc["paper_id"], len(doc["sentences"]) + 1)
    doc["sentences"].append(
        {"sent_id": sent_id, "section_id": section_id, "kind": kind, "text": text}
    )
    return sent_id


def validate_sentences(doc: Any) -> List[str]:
    """Return every problem with a sentences document. Empty list means valid."""
    if not isinstance(doc, dict):
        return ["document is not a JSON object"]
    problems: List[str] = []
    for key in DOCUMENT_KEYS:
        if key not in doc:
            problems.append(f"missing key: {key}")
    if problems:
        return problems

    paper_id = doc["paper_id"]
    paper_ok = isinstance(paper_id, str) and bool(PAPER_ID_RE.match(paper_id))
    if not paper_ok:
        problems.append(f"paper_id {paper_id!r} must match {PAPER_ID_RE.pattern}")
    for key in ("title", "source_file"):
        if not isinstance(doc[key], str):
            problems.append(f"{key} must be a string")
    parser = doc["parser"]
    if not isinstance(parser, dict) or not all(
        isinstance(parser.get(k), str) and parser.get(k) for k in PARSER_KEYS
    ):
        problems.append("parser must be an object with non-empty string 'name' and 'version'")
    if not isinstance(doc["meta"], dict):
        problems.append("meta must be an object")

    section_ids = set()
    sections = doc["sections"]
    if not isinstance(sections, list):
        problems.append("sections must be a list")
        sections = []
    for i, section in enumerate(sections):
        if (
            not isinstance(section, dict)
            or not isinstance(section.get("section_id"), str)
            or not SECTION_ID_RE.match(section["section_id"])
        ):
            problems.append(f"sections[{i}] needs a section_id matching {SECTION_ID_RE.pattern}")
            continue
        if section["section_id"] in section_ids:
            problems.append(f"duplicate section_id {section['section_id']}")
        section_ids.add(section["section_id"])
        for key in ("name", "number"):
            value = section.get(key)
            if value is not None and not isinstance(value, str):
                problems.append(f"sections[{i}].{key} must be a string or null")

    sentences = doc["sentences"]
    if not isinstance(sentences, list):
        problems.append("sentences must be a list")
        return problems

    seen = set()
    numbers = []
    for i, sentence in enumerate(sentences):
        where = f"sentences[{i}]"
        if not isinstance(sentence, dict):
            problems.append(f"{where} is not an object")
            continue
        sent_id = sentence.get("sent_id")
        if not isinstance(sent_id, str):
            problems.append(f"{where}: sent_id must be a string")
            continue
        match = SENT_ID_RE.match(sent_id)
        if not match:
            problems.append(f"{where}: sent_id {sent_id!r} must look like <paper_id>-S0001")
        elif paper_ok and match.group("paper") != paper_id:
            problems.append(
                f"{where}: sent_id {sent_id!r} does not start with paper_id {paper_id!r}"
            )
        else:
            numbers.append(int(match.group("n")))
        if sent_id in seen:
            problems.append(f"{where}: duplicate sent_id {sent_id}")
        seen.add(sent_id)
        kind = sentence.get("kind")
        if kind not in SENTENCE_KINDS:
            problems.append(f"{where}: kind {kind!r} is not one of {', '.join(SENTENCE_KINDS)}")
        text = sentence.get("text")
        if not isinstance(text, str) or not text.strip():
            problems.append(f"{where}: text must be a non-empty string")
        elif "\n" in text or "\r" in text:
            problems.append(f"{where}: text contains a line break")
        section_id = sentence.get("section_id")
        if section_id is not None and section_id not in section_ids:
            problems.append(f"{where}: unknown section_id {section_id!r}")
    if any(a >= b for a, b in zip(numbers, numbers[1:])):
        problems.append("sent_id numbers must increase down the file")
    return problems


def load_sentences(path: str) -> Dict[str, Any]:
    """Read and validate a sentences file. Raises ``ContractError`` if invalid."""
    with open(path, encoding="utf-8") as handle:
        doc = json.load(handle)
    problems = validate_sentences(doc)
    if problems:
        raise ContractError(f"{path}: {'; '.join(problems)}")
    return doc


def write_sentences(doc: Dict[str, Any], path: str) -> None:
    """Validate, then write a sentences file."""
    problems = validate_sentences(doc)
    if problems:
        raise ContractError("; ".join(problems))
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(doc, handle, ensure_ascii=False, indent=1, sort_keys=False)
        handle.write("\n")


def iter_sentences(doc: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
    """Yield sentence objects in file order."""
    return iter(doc["sentences"])


def sentence_index(doc: Dict[str, Any]) -> Dict[str, str]:
    """``sent_id -> text`` for the whole paper."""
    return {s["sent_id"]: s["text"] for s in doc["sentences"]}
