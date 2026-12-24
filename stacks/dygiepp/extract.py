"""DyGIE++ with the pretrained SciERC model: entities and relations for one paper.

Inside ``kgp/dygiepp:<tag>``::

    python /work/extract.py --input /input/sentences.json \\
        --schema /input/schema.json --output /output/assertions.jsonl

The model does named entity recognition and relation extraction in one pass, so
this one component fills the ``ner`` and the ``rel`` role and writes ``entity``
rows and ``relation`` rows to the same file. The normative text is
``contract/README.md``, sections 2 and 6.

DyGIE++ takes a document as a list of tokenised sentences and returns spans as
token offsets into the whole document. This script tokenises the in-scope
sentences with spaCy, which keeps character offsets, so every surface form it
writes is an exact slice of its sentence.

Only the standard library and ``kgp_contract`` are imported at module level. The
model stack is imported when the model is loaded, so the label mapping and the
row shaping can be tested on the host without it.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import resource
import sys
import time
from collections.abc import Callable, Sequence
from typing import Any, Dict, NamedTuple, Tuple

import kgp_contract
from kgp_contract import Schema, load_schema

COMPONENT = "dygiepp"
HERE = os.path.dirname(os.path.abspath(__file__))
#: The label namespaces of the model start with the name of its training set.
DEFAULT_DATASET = "scierc"
DEFAULT_LABEL_MAP = os.path.join(HERE, "label_map.json")
DEFAULT_MODEL = os.environ.get("DYGIEPP_MODEL", "/opt/models/scierc.tar.gz")
#: AllenNLP 1.1.0 loads the base SciBERT files of this model by hub name, from a
#: host that no longer exists. The image keeps a copy and the archive is pointed
#: at it.
DEFAULT_SCIBERT = "/opt/models/scibert_scivocab_cased"
#: The coreference code of DyGIE++ breaks on sentences with fewer tokens.
MIN_TOKENS = 2
#: Consecutive in-scope sentences are cut into documents of at most this many
#: tokens. The memory of the model grows with the square of the length of its
#: document, so a whole paper does not fit. 0 sends the whole paper as one.
DEFAULT_MAX_TOKENS = 500

Span = Tuple[int, int]
LabelMap = Dict[str, Dict[str, Any]]
#: How one relation label of the model is written, once the label map is read.
#: ``predicate`` is the schema label; ``reverse`` swaps subject and object;
#: ``by_first_label`` overrides ``predicate`` when the first span is a
#: predicted entity with that model label.
EMPTY_RELATION: dict[str, Any] = {
    "predicate": "",
    "reverse": False,
    "by_first_label": {},
}

logger = logging.getLogger("dygiepp")
_TOKENIZER = None


class Sent(NamedTuple):
    """One sentence as it was sent to the model."""

    sent_id: str
    text: str
    #: Character span of each token: ``text[start:end]`` is the token.
    tokens: list[Span]
    #: Index of the first token in the document the model saw.
    token_start: int


def load_label_map(path: str) -> LabelMap:
    """The label map: ``{"entities": {model label: schema label}, "relations":
    {model label: entry}}``.

    A model label that is missing from the map, or mapped to ``""``, stays
    untyped.
    """
    with open(path, encoding="utf-8") as handle:
        doc = json.load(handle)
    relations = {
        label: relation_entry(entry)
        for label, entry in doc.get("relations", {}).items()
    }
    return {"entities": dict(doc.get("entities", {})), "relations": relations}


def relation_entry(value: Any) -> dict[str, Any]:
    """One relation label's entry in the label map.

    A plain string is short for ``{"predicate": ...}``, with the subject and
    the object in the order the model gives them.
    """
    if isinstance(value, str):
        return {**EMPTY_RELATION, "predicate": value}
    unknown = sorted(set(value) - set(EMPTY_RELATION))
    if unknown:
        raise ValueError(
            f"unknown keys in a relation entry of the label map: {unknown}"
        )
    return {**EMPTY_RELATION, **value}


def known_label(label: str, schema: Schema | None, part: str) -> str:
    """``label`` as the schema has it, or ``""``.

    The schema file has the last word: a label it does not know is left empty,
    because the contract rejects unknown labels.
    """
    if not label or schema is None:
        return label
    known = schema.is_entity(label) if part == "entities" else schema.is_relation(label)
    return label if known else ""


def mapped_label(
    label: str, table: dict[str, str], schema: Schema | None, part: str
) -> str:
    """The schema label for a model label, or ``""``."""
    return known_label(table.get(label, ""), schema, part)


def relation_direction(
    entry: dict[str, Any], first_label: str, schema: Schema | None
) -> tuple[str, bool]:
    """The schema predicate for one predicted relation, and whether its subject
    and object change places.

    ``first_label`` is the model's entity label of the relation's first span,
    when that span is a predicted entity, else ``""``.
    """
    predicate = known_label(
        entry["by_first_label"].get(first_label, entry["predicate"]),
        schema,
        "relations",
    )
    return predicate, bool(entry["reverse"])


def doc_span_to_chars(sent: Sent, first: int, last: int) -> tuple[str, int, int]:
    """Surface text and character offsets of the tokens ``first`` to ``last``.

    ``first`` and ``last`` are token indices into the document, and ``last`` is
    inclusive: that is how DyGIE++ reports a span.
    """
    i = first - sent.token_start
    j = last - sent.token_start
    if not 0 <= i <= j < len(sent.tokens):
        raise ValueError(
            f"token span {first}..{last} is not inside sentence {sent.sent_id}"
        )
    start = sent.tokens[i][0]
    end = sent.tokens[j][1]
    return sent.text[start:end], start, end


def rows_from_prediction(
    prediction: dict[str, Any],
    sents: Sequence[Sent],
    labels: LabelMap,
    schema: Schema | None,
    paper_id: str,
) -> list[dict[str, Any]]:
    """Entity and relation rows from one DyGIE++ prediction.

    ``sents`` are the sentences of the document the prediction was made on, in
    order. Each predicted entry carries token offsets into that document.
    """
    ner_lists = prediction.get("predicted_ner") or []
    relation_lists = prediction.get("predicted_relations") or []
    if len(ner_lists) != len(sents) or len(relation_lists) != len(sents):
        raise ValueError(
            f"the prediction holds {len(ner_lists)} and {len(relation_lists)} sentences, "
            f"the document had {len(sents)}"
        )

    rows: list[dict[str, Any]] = []
    # The predicted entities by token span, for typing relation arguments: their
    # schema type, and the model's own label.
    entity_types: dict[tuple[str, int, int], str] = {}
    entity_labels: dict[tuple[str, int, int], str] = {}
    for sent, entries in zip(sents, ner_lists):
        for first, last, label, _raw_score, softmax_score in entries:
            surface, start, end = doc_span_to_chars(sent, first, last)
            kind = mapped_label(label, labels["entities"], schema, "entities")
            entity_types[(sent.sent_id, first, last)] = kind
            entity_labels[(sent.sent_id, first, last)] = label
            row = kgp_contract.entity(
                paper_id, sent.sent_id, COMPONENT, surface, kind, start, end
            )
            row["score"] = softmax_score
            rows.append(row)

    for sent, entries in zip(sents, relation_lists):
        seen: set[tuple[int, int, int, int, str]] = set()
        for first1, last1, first2, last2, label, _raw_score, softmax_score in entries:
            if (first1, last1) == (first2, last2):
                continue  # an entity related to itself is no claim
            # DyGIE++ repeats a relation when a sentence keeps fewer spans than
            # the longest sentence of its document does: its pruner fills the
            # spare slots with a copy of one span, and the relation decode does
            # not mask them. The copies are exact, so they are dropped.
            if (first1, last1, first2, last2, label) in seen:
                continue
            seen.add((first1, last1, first2, last2, label))
            # DyGIE++ reports the first span, the label, the second span. The
            # label map says for each label whether that is the order of the row.
            head, tail = (first1, last1), (first2, last2)
            found = {span: doc_span_to_chars(sent, *span) for span in (head, tail)}
            entry = labels["relations"].get(label, EMPTY_RELATION)
            predicate, reverse = relation_direction(
                entry, entity_labels.get((sent.sent_id, *head), ""), schema
            )
            if reverse:
                head, tail = tail, head
            # A relation argument is one of the candidate spans the relation
            # module kept, which need not be a predicted entity.
            subject_type = entity_types.get((sent.sent_id, *head), "")
            object_type = entity_types.get((sent.sent_id, *tail), "")
            row = kgp_contract.relation(
                paper_id,
                sent.sent_id,
                COMPONENT,
                found[head][0],
                found[tail][0],
                predicate=predicate,
                raw_predicate=label,
                subject_type=subject_type,
                object_type=object_type,
                score=softmax_score,
                subject_start=found[head][1],
                subject_end=found[head][2],
                object_start=found[tail][1],
                object_end=found[tail][2],
            )
            rows.append(row)
    return rows


def build_documents(
    doc: dict[str, Any],
    tokenize: Callable[[str], list[Span]],
    dataset: str,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> list[tuple[dict[str, Any], list[Sent]]]:
    """The in-scope sentences of a paper as DyGIE++ documents, in file order.

    The model was trained on documents, so the sentences go in together, not
    one at a time. With ``max_tokens`` above zero, consecutive sentences are
    cut into documents of at most that many tokens, because the memory of the
    model grows with the square of the length of its document. A sentence that
    is longer than ``max_tokens`` gets a document of its own. Sentences with
    fewer than ``MIN_TOKENS`` tokens are left out: DyGIE++ cannot process them.
    """
    names = {section["section_id"]: section.get("name") for section in doc["sections"]}
    chunks: list[list[tuple[str, str, list[Span]]]] = []
    current: list[tuple[str, str, list[Span]]] = []
    size = 0
    for sentence in doc["sentences"]:
        if not kgp_contract.is_in_scope(
            sentence, names.get(sentence.get("section_id"))
        ):
            continue
        text = sentence["text"]
        spans = tokenize(text)
        if len(spans) < MIN_TOKENS:
            logger.warning(
                "%s has %d token(s) and is skipped: DyGIE++ needs at least %d",
                sentence["sent_id"],
                len(spans),
                MIN_TOKENS,
            )
            continue
        if current and max_tokens and size + len(spans) > max_tokens:
            chunks.append(current)
            current, size = [], 0
        current.append((sentence["sent_id"], text, spans))
        size += len(spans)
    if current:
        chunks.append(current)

    documents: list[tuple[dict[str, Any], list[Sent]]] = []
    for number, chunk in enumerate(chunks, start=1):
        sents: list[Sent] = []
        token_lists: list[list[str]] = []
        for sent_id, text, spans in chunk:
            sents.append(Sent(sent_id, text, spans, sum(map(len, token_lists))))
            token_lists.append([text[start:end] for start, end in spans])
        key = doc["paper_id"] if len(chunks) == 1 else f"{doc['paper_id']}-{number:03d}"
        document = {"doc_key": key, "dataset": dataset, "sentences": token_lists}
        documents.append((document, sents))
    return documents


def join_hyphenated(text: str, spans: list[Span]) -> list[Span]:
    """Join a hyphen that touches its neighbours on both sides into one token.

    spaCy splits "state-of-the-art" into "state - of - the - art". The SciERC
    data keeps such words whole ("non-rigid", "particle-filter" in the gold
    fixture of the DyGIE++ repository), so the model expects them whole.
    """
    merged: list[Span] = []
    i = 0
    while i < len(spans):
        start, end = spans[i]
        if text[start:end] == "-" and merged and i + 1 < len(spans):
            previous_start, previous_end = merged[-1]
            next_start, next_end = spans[i + 1]
            if previous_end == start and end == next_start:
                merged[-1] = (previous_start, next_end)
                i += 2
                continue
        merged.append((start, end))
        i += 1
    return merged


def tokenize(text: str) -> list[Span]:
    """Character span of every token in ``text``, as spaCy's English tokenizer
    splits it, with hyphenated words kept whole.

    DyGIE++ expects spaCy tokens: its own scripts turn new text into model
    input with ``[tok.text for tok in sent]``. spaCy tokens know their
    character offset.
    """
    global _TOKENIZER
    if _TOKENIZER is None:
        import spacy

        _TOKENIZER = spacy.blank("en").tokenizer
    spans = [(token.idx, token.idx + len(token.text)) for token in _TOKENIZER(text)]
    return join_hyphenated(text, spans)


def load_model(model_path: str, scibert: str) -> tuple[Any, Any]:
    """Load the archive. Returns the predictor and the dataset reader that goes
    with it. Imports the model stack here.

    This is what ``allennlp predict --predictor dygie --use-dataset-reader``
    does: the dataset reader turns the document into an instance and the
    predictor runs that instance.
    """
    # Importing these registers the dataset reader, the model and the predictor.
    import dygie.data
    import dygie.models
    import dygie.predictors  # noqa: F401
    from allennlp.data import DatasetReader
    from allennlp.models.archival import load_archive
    from allennlp.predictors.predictor import Predictor

    overrides = {}
    if scibert:
        overrides = {
            "dataset_reader.token_indexers.bert.model_name": scibert,
            "model.embedder.token_embedders.bert.model_name": scibert,
        }
    archive = load_archive(model_path, cuda_device=-1, overrides=json.dumps(overrides))
    reader = DatasetReader.from_params(archive.config.duplicate()["dataset_reader"])
    archive.model.eval()  # the feed-forward layers drop out by default
    return Predictor.by_name("dygie")(archive.model, reader), reader


def predict(predictor: Any, reader: Any, document: dict[str, Any]) -> dict[str, Any]:
    """Run DyGIE++ on ``document``.

    The predictor of DyGIE++ runs the model with gradient tracking on, which
    keeps every intermediate activation alive. Nothing is trained here.
    """
    import torch

    with torch.no_grad():
        return predictor.predict_instance(reader.text_to_instance(document))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = kgp_contract.job_parser("DyGIE++ entities and relations for one paper")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="SciERC model archive")
    parser.add_argument(
        "--scibert",
        default=DEFAULT_SCIBERT,
        help="directory with the SciBERT files the archive needs, or '' for the names "
        "stored in the archive",
    )
    parser.add_argument(
        "--label-map",
        default=DEFAULT_LABEL_MAP,
        help="model labels mapped to schema labels",
    )
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET,
        help="dataset name the model was trained on",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help="cut the paper into documents of at most this many tokens; 0 sends it whole",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    started = time.time()
    doc = kgp_contract.load_sentences(args.input)
    schema = load_schema(args.schema) if args.schema else None
    labels = load_label_map(args.label_map)
    documents = build_documents(doc, tokenize, args.dataset, args.max_tokens)
    if not documents:
        logger.warning("%s has no sentence to send to the model", doc["paper_id"])
        kgp_contract.finish([], args)
        return

    loaded = time.time()
    predictor, reader = load_model(args.model, args.scibert)
    model_ready = time.time()
    rows: list[dict[str, Any]] = []
    for document, sents in documents:
        prediction = predict(predictor, reader, document)
        if prediction.get("_FAILED_PREDICTION"):
            # The predictor turns a RuntimeError into this flag instead of failing.
            sys.stderr.write(
                f"MODEL ERROR: DyGIE++ could not predict on {document['doc_key']}\n"
            )
            sys.exit(1)
        rows.extend(
            rows_from_prediction(prediction, sents, labels, schema, doc["paper_id"])
        )
    done = time.time()
    n_sentences = sum(len(sents) for _, sents in documents)
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    sys.stderr.write(
        f"dygiepp: {n_sentences} sentences in {len(documents)} document(s), {len(rows)} rows, "
        f"model load {model_ready - loaded:.1f}s, prediction {done - model_ready:.1f}s "
        f"({(done - model_ready) / n_sentences:.3f}s per sentence), "
        f"{done - started:.1f}s in total, peak RSS {peak_mb:.0f} MB\n"
    )
    kgp_contract.finish(rows, args)


if __name__ == "__main__":
    main()
