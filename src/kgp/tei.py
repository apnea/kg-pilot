"""GROBID's TEI XML to ``sentences.json`` (contract/README.md, section 1).

The rules are the contract's parse rules. These are the choices it leaves open:

- Sentences are GROBID's own ``<s>`` elements when the service sent them (the
  client asks for ``segmentSentences=1``). A text block without ``<s>`` is
  split here by :func:`split_sentences`, and ``parser.version`` says so.
- The header ``<abstract>`` and a body ``<div>`` headed ``Abstract`` are one
  section, ``ABS``. A body copy of a header-abstract sentence is dropped.
- A sentence before the first ``<head>`` that reads like a byline (the
  header's names and affiliations, an e-mail address, the arXiv stamp, a
  copyright line, a date) gets kind ``other`` and section ``null``. Anything
  else before it is ``prose``, as the contract reads literally.
- GROBID now and then merges a section heading into the first sentence of its
  section (``1 Introduction Plasma turbulence drives...``). The heading is
  recovered from the paragraph and starts the section. Without this the whole
  Introduction of a paper can come out as byline.
- ``<ref type="bibr">`` is a citation call and goes. Exception: GROBID also
  tags a list of numbers as a citation, as in ``m ∈ [3, 4, 5]``. A bare number
  list right after a mathematical sign stays.
- Besides sentences under four words, a line that is really a formula or a
  number goes too: fewer than two of its words carry two letters.
- The rules that work on plain text (cleaning, the fallback splitter, byline
  and merged-heading detection) are in ``kgp.textsplit``.

Headings, titles and references are labels and stay as they are.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Iterator
from typing import Any
from xml.etree.ElementTree import Element

import kgp_contract as kc

from kgp.errors import HarnessError
from kgp.textsplit import (
    clean,
    header_words,
    is_section_number,
    local,
    looks_like_front_matter,
    looks_like_text,
    merged_heading,
    split_sentences,
)

TEI_NS = "http://www.tei-c.org/ns/1.0"
PARSER_NAME = "grobid"
ABSTRACT_SECTION = "ABS"
MIN_WORDS = 4
DUPLICATE_JACCARD = 0.8

_ABSTRACT_HEAD = re.compile(r"^\s*abstract\b", re.IGNORECASE)
_NUMERIC_CALL = re.compile(r"^[\[(]?\s*\d+\s*[,\-–—…]*\s*[\])]?\s*\.?$")
_MATH_SIGNS = frozenset("∈=<>≤≥≈~±")

#: Text blocks that contain other blocks rather than being one.
_CONTAINERS = frozenset({"div", "body", "back", "front", "quote", "cit", "said", "epigraph"})
#: Removed wherever they appear: formulas and their MathML.
_REMOVED = frozenset({"formula", "footnote", "math"})
_FOOT_PLACES = frozenset({"foot", "footnote", "margin", "bottom"})
_FOOT_TYPES = frozenset({"foot", "footnote"})
_BIB_ENTRIES = frozenset({"biblStruct", "bibl"})
_LABEL_KINDS = frozenset({"title", "heading", "reference"})
#: The kinds that are segmented into sentences.
SEGMENTED_KINDS = frozenset({"abstract", "prose", "caption"})


def _is_footnote(element: Element) -> bool:
    name = local(element.tag)
    return name == "footnote" or (
        name == "note"
        and (
            (element.get("place") or "").lower() in _FOOT_PLACES
            or (element.get("type") or "").lower() in _FOOT_TYPES
        )
    )


def _is_citation_call(ref: Element, kept_before: str) -> bool:
    """True when a ``<ref type="bibr">`` is a citation call to remove.

    False for a list of numbers that GROBID tagged as a citation although it
    is a parameter range: nothing points at a bibliography entry, and a
    mathematical sign or an open bracket sits right before it.
    """
    if ref.get("target"):
        return True
    if not _NUMERIC_CALL.match("".join(ref.itertext()).strip()):
        return True
    before = kept_before.rstrip()
    if before and before[-1] in _MATH_SIGNS:
        return False
    return before.count("[") <= before.count("]")


def _inline(node: Element) -> str:
    """The text of a block on one line, with citation calls, formulas and
    footnotes taken out."""
    parts: list[str] = []
    if node.text:
        parts.append(node.text)
    for child in node:
        name = local(child.tag)
        if name == "ref" and child.get("type") == "bibr":
            if _is_citation_call(child, "".join(parts)):
                pass
            else:
                parts.append(_inline(child))
        elif name in _REMOVED or _is_footnote(child):
            pass
        else:
            parts.append(_inline(child))
        if child.tail:
            parts.append(child.tail)
    return "".join(parts)


def _child(element: Element, name: str) -> Element | None:
    return next((child for child in element if local(child.tag) == name), None)


def _leaf_text(node: Element) -> str:
    """The text of an entry made of elements, such as a bibliography entry:
    one space between the leaves, whatever whitespace the XML put there."""
    pieces = [clean("".join(found.itertext())) for found in node.iter() if len(found) == 0]
    return " ".join(piece for piece in pieces if piece)


def _descendants(element: Element, name: str) -> Iterator[Element]:
    for found in element.iter():
        if found is not element and local(found.tag) == name:
            yield found


class _Builder:
    """Fills one ``sentences.json`` document from the TEI."""

    def __init__(self, paper_id: str, source_file: str, record_dropped: bool = False) -> None:
        self.paper_id = paper_id
        self.record_dropped = record_dropped
        self.dropped: list[tuple[str, str, str]] = []
        self.source_file = source_file
        self.doc: dict[str, Any] = kc.new_document(paper_id, paper_id, source_file, PARSER_NAME, "")
        kc.add_section(self.doc, ABSTRACT_SECTION, "Abstract", None)
        self.section: str | None = None
        self.seen_head = False
        self.last_number: str | None = None
        #: Words a byline is made of: the header's names and places.
        self.header_words: frozenset[str] = frozenset()
        self.abstract_kept: list[str] = []
        self.by_kind: Counter[str] = Counter()
        #: Where the sentences extraction works on came from: GROBID's ``<s>``
        #: elements (``tei``) or the adapter's split (``adapter``). Labels and
        #: loose ``other`` text are not segmented and do not count.
        self.segmented_by: Counter[str] = Counter()
        self.dropped_short = 0
        self.dropped_unusable = 0
        self.duplicates = 0
        self.front_matter = 0
        self.merged_headings = 0

    # -- adding -------------------------------------------------------------

    def _add(self, section: str | None, kind: str, text: str, source: str) -> bool:
        if not text:
            return False
        if kind not in _LABEL_KINDS:
            if len(text.split()) < MIN_WORDS:
                self.dropped_short += 1
                self._note("short", kind, text)
                return False
            if not looks_like_text(text):
                self.dropped_unusable += 1
                self._note("unusable", kind, text)
                return False
        if kind == "abstract":
            if any(
                kc.normalize(text) == kc.normalize(kept)
                or kc.token_jaccard(text, kept) >= DUPLICATE_JACCARD
                for kept in self.abstract_kept
            ):
                self.duplicates += 1
                self._note("duplicate", kind, text)
                return False
            self.abstract_kept.append(text)
        kc.add_sentence(self.doc, section, kind, text)
        self.by_kind[kind] += 1
        if kind in SEGMENTED_KINDS:
            self.segmented_by[source] += 1
        return True

    def _note(self, reason: str, kind: str, text: str) -> None:
        if self.record_dropped:
            self.dropped.append((reason, kind, text))

    def _start_section(self, name: str, number: str | None) -> str:
        section = f"SEC{len(self.doc['sentences']) + 1}"
        kc.add_section(self.doc, section, name, number)
        self.section = section
        self.seen_head = True
        if number is not None and is_section_number(number):
            self.last_number = number
        self._add(section, "heading", name, "tei")
        return section

    # -- walking ------------------------------------------------------------

    def _segments(self, block: Element) -> Iterator[tuple[str, str]]:
        """``(text, source)`` for each sentence of a text block. ``source`` is
        ``tei`` for a GROBID ``<s>`` element and ``adapter`` for its own split."""
        own = [found for found in _descendants(block, "s")]
        if own:
            for found in own:
                yield clean(_inline(found)), "tei"
            return
        for piece in split_sentences(clean(_inline(block))):
            yield piece, "adapter"

    def _block(self, block: Element, kind: str) -> None:
        for text, source in self._segments(block):
            self._add(self.section, kind, text, source)

    def _text(self, text: str, source: str, in_abstract: bool) -> None:
        """One sentence of body text: abstract, byline (``other``) or prose."""
        if in_abstract:
            self._add(ABSTRACT_SECTION, "abstract", text, source)
        elif not self.seen_head and looks_like_front_matter(text, self.header_words):
            self.front_matter += 1
            self._add(None, "other", text, source)
        else:
            self._add(self.section, "prose", text, source)

    def _loose(self, container: Element, in_abstract: bool) -> None:
        """Text that sits directly in a container, or after one of its blocks."""
        pieces = [container.text or ""] + [child.tail or "" for child in container]
        text = clean(" ".join(pieces))
        for piece in split_sentences(text):
            self._text(piece, "adapter", in_abstract)

    def walk(
        self, container: Element, in_abstract: bool = False, skip: Element | None = None
    ) -> None:
        self._loose(container, in_abstract)
        for child in container:
            if child is skip:
                continue
            name = local(child.tag)
            if name in _REMOVED or _is_footnote(child):
                continue
            if name == "div":
                self._div(child, in_abstract)
            elif name == "head":
                heading = clean(_inline(child))
                if heading and not in_abstract:
                    self._start_section(heading, child.get("n"))
            elif name == "p":
                self._paragraph(child, in_abstract)
            elif name in ("figure", "table"):
                self._caption(child)
            elif name == "listBibl":
                self._bibliography(child)
            elif name == "list":
                self._loose(child, in_abstract)
                for item in child:
                    if local(item.tag) == "item":
                        self._block(item, "other")
            else:
                self._block(child, "other")

    def _div(self, div: Element, in_abstract: bool) -> None:
        head = _child(div, "head")
        heading = clean(_inline(head)) if head is not None else ""
        if head is not None and _ABSTRACT_HEAD.match(heading):
            self.seen_head = True
            self._add(ABSTRACT_SECTION, "heading", heading, "tei")
            self.walk(div, in_abstract=True, skip=head)
        elif head is not None and heading:
            self._start_section(heading, head.get("n"))
            self.walk(div, in_abstract, skip=head)
        elif (div.get("type") or "").lower() == "references":
            self._start_section("References", None)
            self.walk(div, in_abstract)
        else:
            self.walk(div, in_abstract)

    def _paragraph(self, paragraph: Element, in_abstract: bool) -> None:
        segments = list(self._segments(paragraph))
        if not in_abstract and segments:
            heading = merged_heading(segments[0][0], self.last_number, self.seen_head)
            if heading is not None:
                title, number, rest = heading
                self.merged_headings += 1
                self._start_section(title, number)
                segments[0] = (rest, segments[0][1])
        for text, source in segments:
            self._text(text, source, in_abstract)

    def _caption(self, figure: Element) -> None:
        blocks = list(_descendants(figure, "figDesc"))
        if not blocks:
            head = _child(figure, "head")
            if head is not None and len(clean(_inline(head)).split()) >= MIN_WORDS:
                blocks = [head]
        for block in blocks:
            self._block(block, "caption")

    def _bibliography(self, bibliography: Element) -> None:
        for child in bibliography:
            text = _leaf_text(child)
            if text:
                kind = "reference" if local(child.tag) in _BIB_ENTRIES else "other"
                self._add(self.section, kind, text, "tei")


def _title(header: Element) -> str:
    title_stmt = next(_descendants(header, "titleStmt"), None)
    if title_stmt is None:
        return ""
    title = _child(title_stmt, "title")
    return clean(_inline(title)) if title is not None else ""


def _text_of(element: Element) -> str:
    return clean("".join(element.itertext()))


def _meta(header: Element) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    for found in _descendants(header, "idno"):
        value = _text_of(found)
        kind = (found.get("type") or "").lower()
        if not value:
            continue
        if kind == "doi":
            meta.setdefault("doi", value)
        elif kind == "arxiv":
            meta.setdefault("arxiv_id", value.removeprefix("arXiv:").split("[")[0].strip())
    publication = next(_descendants(header, "publicationStmt"), None)
    date = _child(publication, "date") if publication is not None else None
    when = (date.get("when") or "") if date is not None else ""
    if re.match(r"^\d{4}", when):
        meta.setdefault("year", int(when[:4]))
    authors = []
    for author in _descendants(header, "author"):
        person = _child(author, "persName")
        if person is None:
            continue
        names = [
            clean(_inline(found)) for found in person if local(found.tag) in ("forename", "surname")
        ]
        name = " ".join(part for part in names if part)
        if name and name not in authors:
            authors.append(name)
    if authors:
        meta["authors"] = authors
    return meta


def tei_to_document(
    xml: str | bytes,
    source_file: str,
    grobid_version: str = "unknown",
    record_dropped: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Turn one GROBID TEI document into a ``sentences.json`` document.

    ``source_file`` is the PDF's file name; the ``paper_id`` is
    ``slugify()`` of its stem. Returns the document and a dictionary of
    counts, which lists the dropped sentences too when ``record_dropped`` is
    set. Raises ``HarnessError`` when the XML cannot be parsed or the document
    would break the contract.
    """
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as error:
        raise HarnessError(f"GROBID's TEI is not well-formed XML: {error}") from error
    paper_id = kc.slugify(source_file.rsplit("/", 1)[-1].rsplit(".", 1)[0])
    builder = _Builder(paper_id, source_file, record_dropped)

    header = next(_descendants(root, "teiHeader"), None)
    title = _title(header) if header is not None else ""
    builder.doc["title"] = title or paper_id
    kc.add_sentence(builder.doc, ABSTRACT_SECTION, "title", builder.doc["title"])
    builder.by_kind["title"] += 1
    builder.header_words = header_words(header)
    if header is not None:
        builder.doc["meta"] = _meta(header)
        abstract = next(_descendants(header, "abstract"), None)
        if abstract is not None:
            builder.walk(abstract, in_abstract=True)

    texts = list(_descendants(root, "text")) if local(root.tag) != "text" else [root]
    for text in texts:
        parts = [child for child in text if local(child.tag) in _CONTAINERS] or [text]
        for part in parts:
            builder.walk(part)

    if builder.segmented_by["adapter"] == 0:
        mode = "sentences"  # every sentence came in a GROBID <s> element
    elif builder.segmented_by["tei"] == 0:
        mode = "split"  # GROBID sent no <s>; the adapter split
    else:
        mode = "mixed"
    builder.doc["parser"]["version"] = f"{grobid_version}+{mode}"

    problems = kc.validate_sentences(builder.doc)
    if problems:
        raise HarnessError(f"the parsed document breaks the contract: {'; '.join(problems)}")
    stats: dict[str, Any] = {
        "sentences": len(builder.doc["sentences"]),
        "by_kind": dict(builder.by_kind),
        "by_source": dict(builder.segmented_by),
        "dropped_short": builder.dropped_short,
        "dropped_unusable": builder.dropped_unusable,
        "duplicates": builder.duplicates,
        "front_matter": builder.front_matter,
        "merged_headings": builder.merged_headings,
        "sections": len(builder.doc["sections"]),
    }
    if record_dropped:
        stats["dropped"] = builder.dropped
    return builder.doc, stats
