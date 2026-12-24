"""Text rules of the TEI adapter that need no XML: cleaning, the fallback
sentence splitter, byline detection and merged headings.

``kgp.tei`` walks GROBID's TEI; everything here works on one string, so it is
tested on its own.
"""

from __future__ import annotations

import re
from xml.etree.ElementTree import Element

MIN_WORDLIKE = 2

_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.;:!?%\)\]])")
_PUNCT_RUN = re.compile(r"([,;])\s*[,;](?:\s*[,;])*")

_WORDLIKE = re.compile(r"[^\W\d_]{2,}", re.UNICODE)

# Abbreviations that do not end a sentence. Those that keep inner dots are
# spelled with them: "e.g." normalises to "e.g".
_ABBREVIATIONS = frozenset(
    {
        "al", "fig", "figs", "eq", "eqs", "ref", "refs", "tab", "tabs", "sec", "secs",
        "sect", "cf", "vs", "ca", "approx", "max", "min", "resp", "no", "nos", "vol",
        "vols", "pp", "ch", "chs", "ed", "eds", "dr", "prof", "mr", "mrs", "ms", "st",
        "dept", "univ", "inc", "ltd", "jr", "sr", "wrt", "nb", "phd",
        "e.g", "i.e", "u.s", "u.k", "w.r.t", "n.b", "ph.d", "a.m", "p.m",
    }
)  # fmt: skip

_CANDIDATE = re.compile(
    r"""(?P<end>[.!?…]["”’')\]]{0,2})(?P<space>\s+)(?=["“‘'\(\[]{0,2}[A-Z0-9])"""
)
_LAST_DOTTED = re.compile(r"([^\s]+)\.$")
_INITIALS = re.compile(r"^(?:[A-Za-z]\.)+[A-Za-z]?$")


def local(tag: str) -> str:
    """An element's name without its namespace."""
    return tag.rsplit("}", 1)[-1]


def clean(text: str) -> str:
    """One line, whitespace folded. A space that a removed citation call or
    formula left before punctuation is closed, and the ``; ; ;`` that a run of
    removed calls leaves between them becomes one ``;``."""
    folded = _SPACE_BEFORE_PUNCT.sub(r"\1", " ".join(text.split()))
    return _PUNCT_RUN.sub(r"\1", folded)


def looks_like_text(text: str) -> bool:
    """False for a line that is really a formula or a number: fewer than
    ``MIN_WORDLIKE`` of its words carry two letters or more."""
    return sum(1 for word in text.split() if _WORDLIKE.search(word)) >= MIN_WORDLIKE


def split_sentences(text: str) -> list[str]:
    """The adapter's own sentence splitter, for a block GROBID sent without
    ``<s>``. It cuts after ``.``, ``!``, ``?`` or ``...`` when the next
    character starts a sentence, and not after an abbreviation or an
    initial."""
    pieces: list[str] = []
    start = 0
    for match in _CANDIDATE.finditer(text):
        if _continues(text[: match.start("space")]):
            continue
        piece = text[start : match.start("space")].strip()
        if piece:
            pieces.append(piece)
        start = match.end("space")
    piece = text[start:].strip()
    if piece:
        pieces.append(piece)
    return pieces


def _continues(before: str) -> bool:
    """True when the punctuation that ends ``before`` does not end a sentence."""
    core = before.rstrip().rstrip("\"'”’)]}")
    if not core or core[-1] in "!?…":
        return False
    match = _LAST_DOTTED.search(core)
    if match is None:
        return False
    word = match.group(1)  # the last word, without its dot
    if _INITIALS.match(word + ".") and word[:1].isupper():
        return True  # "J. Smith", "J.M. Smith"
    return word.casefold() in _ABBREVIATIONS


#: Elements of a header that spell who wrote the paper and where.
_HEADER_NAME_ELEMENTS = frozenset(
    {"forename", "surname", "orgName", "settlement", "region", "country", "email"}
)
_FRONT_SIGNAL = re.compile(
    r"@(?:[\w.-]+|\{[^}]*\})|\barxiv\b|©|\bcopyright\b"
    r"|^(?:preprint|published|submitted|received|accepted|edited by"
    r"|corresponding author|keywords)\b",
    re.IGNORECASE,
)
_SENTENCE_END = re.compile(r"[.!?](?:\s|$)")
#: A byline has at most this many sentence ends and, without any, is short.
FRONT_MAX_ENDS = 2
FRONT_MAX_WORDS = 60
FRONT_SHARE = 0.5
#: Words a sentence has and a byline rarely has. ``of`` and ``and`` are not
#: here: "Department of Physics, University of X" is a byline.
_SENTENCE_WORDS = frozenset(
    {
        "the", "is", "are", "was", "were", "in", "to", "a", "an", "that", "for", "with",
        "this", "we", "as", "by", "be", "it", "has", "have",
    }
)  # fmt: skip


def header_words(header: Element | None) -> frozenset[str]:
    """The lower-cased words of a header's names and places: what a byline is
    made of."""
    if header is None:
        return frozenset()
    words: set[str] = set()
    for found in header.iter():
        if local(found.tag) in _HEADER_NAME_ELEMENTS:
            text = "".join(found.itertext())
            words.update(word.casefold() for word in re.findall(r"[^\W\d_]{2,}", text))
    return frozenset(words)


def looks_like_front_matter(text: str, words: frozenset[str]) -> bool:
    """True for a byline: authors, affiliations, the arXiv stamp, a date or a
    copyright line, none of which is prose.

    A sentence is not a byline when it has more than two sentence ends. A
    line with an e-mail address, the arXiv stamp or a copyright word is one.
    So is a line with no sentence end at all, unless it reads like a sentence
    (two or more sentence words), and a line that is mostly made of the
    header's names and places.
    """
    tokens = re.findall(r"[^\W\d_]{2,}", text)
    if not tokens:
        return True  # a date, a page number, a symbol
    if len(_SENTENCE_END.findall(text)) > FRONT_MAX_ENDS:
        return False
    if _FRONT_SIGNAL.search(text):
        return True
    if "." not in text and "?" not in text and "!" not in text:
        sentence_words = sum(1 for token in tokens if token.casefold() in _SENTENCE_WORDS)
        return len(text.split()) < FRONT_MAX_WORDS and sentence_words < 2
    known = sum(1 for token in tokens if token.casefold() in words)
    return known / len(tokens) >= FRONT_SHARE


#: Words that open a section heading. ``merged_heading`` trusts them.
_HEADING_WORDS = frozenset(
    {
        "introduction",
        "background",
        "related",
        "works",
        "method",
        "methods",
        "materials",
        "results",
        "discussion",
        "conclusion",
        "conclusions",
        "experiment",
        "experiments",
        "experimental",
        "setup",
        "model",
        "models",
        "data",
        "evaluation",
        "applications",
        "application",
        "acknowledgements",
        "acknowledgments",
        "references",
        "appendix",
        "summary",
        "proof",
        "proofs",
        "derivation",
        "formulation",
        "problem",
        "overview",
        "framework",
        "approach",
        "implementation",
        "analysis",
        "findings",
        "supplementary",
        "supporting",
        "notes",
    }
)  # fmt: skip
_SECTION_NUMBER = re.compile(r"^\d{1,2}(?:\.\d{1,2})?$")
_CONNECTORS = frozenset(
    {
        "of",
        "and",
        "the",
        "in",
        "on",
        "for",
        "to",
        "a",
        "an",
        "with",
        "by",
        "via",
        "at",
        "from",
        "under",
        "over",
    }
)  # fmt: skip


def is_section_number(text: str) -> bool:
    """``"3"`` or ``"2.1"``: what a TEI ``<head n="...">`` carries."""
    return bool(_SECTION_NUMBER.match(text))


def merged_heading(
    text: str, last_number: str | None, any_head_seen: bool
) -> tuple[str, str | None, str] | None:
    """A section heading that GROBID left at the start of a paragraph, as
    ``(title, number, the rest of the text)``, or ``None``.

    GROBID now and then writes ``1 Introduction Plasma turbulence drives...``
    instead of a ``<head>``. Without this, the whole section would come out
    as byline. A number is trusted when its first word names a section or
    when it follows the last heading's number and a capitalised word comes
    after its title. A heading without a number is only trusted before the
    first ``<head>``: ``Results show that...`` is a sentence. The title is the
    run of capitalised words and connectors before the sentence begins, less
    its last word, which is where the sentence starts.
    """
    words = text.split()
    if not words:
        return None
    number: str | None = None
    if _SECTION_NUMBER.match(words[0]):
        number, words = words[0], words[1:]
        if not words:
            return None
    elif any_head_seen or words[0].casefold() not in _HEADING_WORDS:
        return None
    first = words[0]
    if not first[:1].isupper():
        return None
    named = first.casefold() in _HEADING_WORDS
    if number is not None and not named and not _follows(number, last_number):
        return None
    if number is None and (len(words) < 2 or not words[1][:1].isupper()):
        return None
    run: list[str] = []
    for word in words:
        if word[:1].isupper() or word.casefold().strip(",;:") in _CONNECTORS:
            run.append(word)
        else:
            break
    if len(run) == len(words):
        return " ".join(run), number, ""
    if not named and len(run) < 2:
        return None  # "2 GHz signals show..." only follows the number
    title = run[:-1] if len(run) >= 2 else run
    if not title:
        return None
    return " ".join(title), number, " ".join(words[len(title) :])


def _follows(number: str, last_number: str | None) -> bool:
    """``number`` is the next top-level section after ``last_number``."""
    if last_number is None or not _SECTION_NUMBER.match(last_number):
        return False
    try:
        return int(number.split(".")[0]) == int(last_number.split(".")[0]) + 1
    except ValueError:
        return False
