"""coreferee: coreference resolution with spaCy and coreferee, as a job.

Reads one paper (``sentences.json``), resolves pronouns in the paper's prose
and writes one ``coref`` row per pronoun that has a full noun phrase to link
to::

    python /work/coref.py --input /input/sentences.json --output /output/assertions.jsonl

All ``abstract`` and ``prose`` sentences go into one spaCy document in file
order, so a pronoun can look back at earlier sentences (coreferee considers
candidates up to five sentences back). Rows are written only for pronouns in
in-scope sentences. ``subject`` is the pronoun as the sentence spells it;
``object`` is the noun phrase of the chain's most specific earlier mention,
without a leading determiner, with ``object_sent_id`` naming its sentence.

spaCy and coreferee run on the CPU whatever ``--gpus`` says. Their weights ship
inside the image; nothing is downloaded.
"""

from __future__ import annotations

import bisect
import time
from collections.abc import Iterator, Sequence
from typing import Any

import kgp_contract as kc

from common import (
    DEFAULT_SPACY_MODEL,
    Row,
    log,
    log_timing,
    pick_antecedent,
    positive_int,
    spellings,
    strip_leading_determiner,
)

COMPONENT = "coreferee"
SEPARATOR = "\n"
DEFAULT_BLOCK_CHARS = 400_000


def build_parser() -> Any:
    parser = kc.job_parser(
        "Coreference resolution with spaCy and coreferee; writes `coref` rows for one paper"
    )
    parser.add_argument(
        *spellings("--spacy-model"),
        dest="spacy_model",
        default=DEFAULT_SPACY_MODEL,
        help=f"installed spaCy model (default: {DEFAULT_SPACY_MODEL})",
    )
    parser.add_argument(
        *spellings("--max-block-chars"),
        dest="max_block_chars",
        type=positive_int,
        default=DEFAULT_BLOCK_CHARS,
        metavar="N",
        help=(
            "prose is processed in blocks of at most N characters; coreference chains do not "
            f"cross a block (default: {DEFAULT_BLOCK_CHARS})"
        ),
    )
    return parser


def prose_sentences(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """``abstract`` and ``prose`` sentences in file order: the paper's prose."""
    return [
        sentence
        for sentence in kc.iter_sentences(doc)
        if sentence["kind"] in kc.IN_SCOPE_KINDS and sentence["text"].strip()
    ]


class Block:
    """Sentences joined into one text, each with a known character offset."""

    def __init__(self, sentences: Sequence[dict[str, Any]]) -> None:
        self.sentences: list[dict[str, Any]] = []
        self.starts: list[int] = []
        self.length = 0
        for sentence in sentences:
            self.add(sentence)

    def add(self, sentence: dict[str, Any]) -> None:
        self.starts.append(self.length)
        self.length += len(sentence["text"]) + len(SEPARATOR)
        self.sentences.append(sentence)

    def text(self) -> str:
        return SEPARATOR.join(sentence["text"] for sentence in self.sentences)

    def sentence_at(self, offset: int) -> int | None:
        """Index of the sentence that contains character ``offset``, or ``None``
        when the offset falls on the separator between two sentences."""
        index = bisect.bisect_right(self.starts, offset) - 1
        if index < 0 or offset >= self.starts[index] + len(
            self.sentences[index]["text"]
        ):
            return None
        return index

    def holds(self, index: int, start: int, end: int) -> bool:
        """True when ``[start, end)`` lies inside sentence ``index``."""
        return self.starts[index] <= start and end <= self.starts[index] + len(
            self.sentences[index]["text"]
        )


def blocks_of(sentences: Sequence[dict[str, Any]], max_chars: int) -> Iterator[Block]:
    """Pack sentences into blocks under ``max_chars``. A longer sentence gets a
    block of its own rather than being cut."""
    current: list[dict[str, Any]] = []
    length = 0
    for sentence in sentences:
        size = len(sentence["text"]) + len(SEPARATOR)
        if current and length + size > max_chars:
            yield Block(current)
            current, length = [], 0
        current.append(sentence)
        length += size
    if current:
        yield Block(current)


def mention_facts(doc: Any, chain: Any) -> list[Any]:
    """The chain's mentions as ``(first_char, last_char, is_pronoun, root_index)``,
    in text order."""
    facts = []
    for mention in chain.mentions:
        tokens = [doc[index] for index in mention.token_indexes]
        first = min(token.idx for token in tokens)
        last = max(token.idx + len(token) for token in tokens)
        facts.append(
            (
                first,
                last,
                all(token.pos_ == "PRON" for token in tokens),
                mention.root_index,
            )
        )
    return facts


def antecedent_of(token: Any, doc: Any, chunk_of: dict[int, Any], block: Block) -> Any:
    """``(sentence_index, start, end)`` of the noun phrase ``token`` refers to,
    or ``None``. The first chain with a usable antecedent wins."""
    position = (token.idx, token.idx + len(token))
    for chain in token._.coref_chains:
        facts = mention_facts(doc, chain)
        index = pick_antecedent(position, facts, chain.most_specific_mention_index)
        if index is None:
            continue
        first, last, _, root_index = facts[index]
        chunk = chunk_of.get(root_index)
        if chunk is not None:
            # coreferee names the head noun; the noun chunk around it is the full phrase
            span = [chunk.start_char, chunk.end_char]
            lead = chunk[0]
            if lead.pos_ == "DET" or (lead.pos_ == "PRON" and lead.tag_ == "PRP$"):
                span = strip_leading_determiner(
                    doc.text, span[0], span[1], lead.idx + len(lead)
                )
        else:
            span = [first, last]
        which = block.sentence_at(span[0])
        if which is None or not block.holds(which, span[0], span[1]):
            which = block.sentence_at(
                first
            )  # the phrase crosses sentences: use the head noun
            if which is None or not block.holds(which, first, last):
                continue
            span = [first, last]
        return which, span[0], span[1]
    return None


def rows_for_block(
    nlp: Any, block: Block, paper_id: str, names: dict[Any, Any]
) -> list[Row]:
    doc = nlp(block.text())
    chunk_of: dict[int, Any] = {}
    for chunk in doc.noun_chunks:
        for token in chunk:
            chunk_of.setdefault(token.i, chunk)
    rows: list[Row] = []
    seen = set()
    for token in doc:
        holder = token._.coref_chains
        if token.pos_ != "PRON" or holder is None or not len(holder):
            continue
        index = block.sentence_at(token.idx)
        if index is None:
            continue
        sentence = block.sentences[index]
        if not kc.is_in_scope(sentence, names.get(sentence.get("section_id"))):
            continue
        found = antecedent_of(token, doc, chunk_of, block)
        if found is None:
            continue
        which, start, end = found
        base = block.starts[index]
        key = (sentence["sent_id"], token.idx - base)
        if key in seen:
            continue
        seen.add(key)
        target = block.sentences[which]
        rows.append(
            kc.coref(
                paper_id,
                sentence["sent_id"],
                COMPONENT,
                sentence["text"][token.idx - base : token.idx - base + len(token)],
                target["text"][start - block.starts[which] : end - block.starts[which]],
                target["sent_id"],
                token.idx - base,
                token.idx - base + len(token),
                start - block.starts[which],
                end - block.starts[which],
            )
        )
    return rows


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    inputs = kc.load_job_inputs(args)
    paper_id = inputs.sentences["paper_id"]
    names = {
        section["section_id"]: section.get("name")
        for section in inputs.sentences["sections"]
    }
    sentences = prose_sentences(inputs.sentences)
    log(f"{COMPONENT}: {len(sentences)} prose sentence(s) in {args.input}")

    import spacy

    started = time.perf_counter()
    nlp = spacy.load(args.spacy_model)
    nlp.add_pipe("coreferee")
    log(
        f"{COMPONENT}: spaCy {spacy.__version__} + {args.spacy_model} + coreferee loaded in {time.perf_counter() - started:.1f}s"
    )

    loaded = time.perf_counter()
    rows: list[Row] = []
    in_scope = 0
    for number, block in enumerate(blocks_of(sentences, args.max_block_chars), start=1):
        if block.length > nlp.max_length:
            nlp.max_length = block.length + 1
        log(
            f"{COMPONENT}: block {number}: {len(block.sentences)} sentence(s), {block.length} characters"
        )
        rows.extend(rows_for_block(nlp, block, paper_id, names))
        in_scope += sum(
            1
            for sentence in block.sentences
            if kc.is_in_scope(sentence, names.get(sentence.get("section_id")))
        )
    log_timing(
        COMPONENT, "cpu", in_scope, loaded - started, time.perf_counter() - loaded, 0
    )
    kc.finish(rows, args)


if __name__ == "__main__":
    main()
