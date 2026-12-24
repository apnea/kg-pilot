"""gliner-relex: zero-shot relation extraction with GLiNER-RelEx, as a job.

Reads one paper (``sentences.json``), runs the RelEx model over the in-scope
sentences with the schema's entity and relation labels, and writes one
``relation`` row per extracted relation::

    python /work/rel.py --input /input/sentences.json --schema /input/schema.json \\
        --upstream /input/upstream --output /output/assertions.jsonl \\
        --model knowledgator/gliner-relex-large-v1.0 --threshold 0.5 --relation-threshold 0.7

RelEx finds entities and relations together in one forward pass: it has to see
its own entity spans to score a relation between them. This component emits
only ``relation`` rows; the ``entity`` rows of the stack come from
``gliner-ner`` (``ner.py``). Each argument is typed by RelEx itself, or by the
overlapping upstream ``ner`` row when RelEx gives no schema type. With
``--entities ner`` the arguments are restricted to the upstream ``ner`` spans
and take their type from them.

Upstream ``coref`` rows (role ``coref``) fill ``subject_resolved`` and
``object_resolved`` for the arguments they link; ``subject`` and ``object``
stay exactly as the sentence spells them.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from typing import Any

import kgp_contract as kc

from common import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_REL_MODEL,
    Row,
    add_batch_size,
    add_switch,
    clamp01,
    fail,
    in_scope_sentences,
    index_coref,
    label_prompts,
    log,
    log_timing,
    resolve_argument,
    score01,
    spellings,
    trim_span,
    type_from_entities,
)
from gliner_io import choose_device, load_model, run_with_backoff

COMPONENT = "gliner-relex"


def build_parser() -> Any:
    parser = kc.job_parser(
        "Zero-shot relation extraction with GLiNER-RelEx; writes `relation` rows for one paper"
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_REL_MODEL,
        help=f"Hugging Face id (default: {DEFAULT_REL_MODEL})",
    )
    parser.add_argument(
        "--threshold",
        type=clamp01,
        default=0.5,
        help="minimum score for an entity to take part in a relation, 0 to 1 (default: 0.5)",
    )
    parser.add_argument(
        *spellings("--adjacency-threshold"),
        dest="adjacency_threshold",
        type=clamp01,
        default=None,
        help="minimum score for an entity pair to be scored (default: same as --threshold)",
    )
    parser.add_argument(
        *spellings("--relation-threshold"),
        dest="relation_threshold",
        type=clamp01,
        default=0.7,
        help="minimum relation score, 0 to 1 (default: 0.7)",
    )
    add_batch_size(parser, DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="default: auto",
    )
    parser.add_argument(
        "--dtype",
        choices=["fp32", "fp16"],
        default="fp32",
        help="weight precision (default: fp32)",
    )
    parser.add_argument(
        "--entities",
        choices=["model", "ner"],
        default="model",
        help="model: RelEx finds its own entity spans (default); ner: only the upstream `ner` spans",
    )
    add_switch(
        parser,
        "--download",
        "allow downloads from Hugging Face; default: only the warmed cache is read",
    )
    add_switch(
        parser,
        "--with-descriptions",
        "prompt the model with each entity label's schema description instead of its name",
    )
    add_switch(
        parser,
        "--flat-entities",
        "keep only non-overlapping entity spans, as ner.py does (default: nested spans are kept)",
    )
    return parser


def rows_by_sentence(rows: Sequence[Row], record_type: str) -> dict[str, list[Row]]:
    """Upstream rows of one record type, grouped by ``sent_id``."""
    grouped: dict[str, list[Row]] = {}
    for row in rows:
        if row["record_type"] == record_type:
            grouped.setdefault(row["sent_id"], []).append(row)
    return grouped


def upstream_spans(
    ner_by_sentence: dict[str, list[Row]], sentences: Sequence[dict[str, Any]]
) -> list[list[dict[str, int]]]:
    """RelEx's ``input_spans``: the distinct entity spans of each sentence."""
    return [
        [
            {"start": start, "end": end}
            for start, end in sorted(
                {
                    (row["subject_start"], row["subject_end"])
                    for row in ner_by_sentence.get(sentence["sent_id"], [])
                    if row.get("subject_start") is not None
                }
            )
        ]
        for sentence in sentences
    ]


def ner_type(
    ner_by_sentence: dict[str, list[Row]], sent_id: str, start: int, end: int
) -> str:
    """Type of the upstream entity row that overlaps ``[start, end)`` best."""
    return type_from_entities(ner_by_sentence, sent_id, start, end)


def argument(
    text: str,
    sent_id: str,
    start: int,
    end: int,
    model_type: str,
    schema: kc.Schema,
    ner_by_sentence: dict[str, list[Row]],
) -> dict[str, Any] | None:
    """One relation argument: a tight span, the sentence's own words and a
    schema type (RelEx's, else the type of the overlapping upstream entity)."""
    span = trim_span(text, start, end)
    if span is None:
        return None
    start, end = span
    label = (
        model_type
        if schema.is_entity(model_type)
        else ner_type(ner_by_sentence, sent_id, start, end)
    )
    return {"start": start, "end": end, "text": text[start:end], "type": label}


def span_of(part: dict[str, Any]) -> tuple[int, int]:
    """The ``[start, end)`` span of a relation argument."""
    return (part["start"], part["end"])


def head_first(item: dict[str, Any]) -> tuple[int, int]:
    """Sort key: relations by the position of their head, then their tail."""
    return (item["head"]["start"], item["tail"]["start"])


def rows_from_outputs(
    paper_id: str,
    sentences: Sequence[dict[str, Any]],
    found_per_sentence: Sequence[list[dict[str, Any]]],
    schema: kc.Schema,
    ner_by_sentence: dict[str, list[Row]],
    coref_by_sentence: dict[str, list[Row]],
    typed_by_ner: bool,
) -> list[dict[str, Any]]:
    """Contract rows for one paper. ``found_per_sentence`` holds RelEx's
    relation dicts (``head``, ``tail``, ``relation``, ``score``)."""
    rows: list[dict[str, Any]] = []
    seen = set()
    for sentence, found in zip(sentences, found_per_sentence, strict=True):
        text, sent_id = sentence["text"], sentence["sent_id"]
        found = sorted(found, key=head_first)
        for item in found:
            head = argument(
                text,
                sent_id,
                item["head"]["start"],
                item["head"]["end"],
                item["head"]["type"],
                schema,
                ner_by_sentence,
            )
            tail = argument(
                text,
                sent_id,
                item["tail"]["start"],
                item["tail"]["end"],
                item["tail"]["type"],
                schema,
                ner_by_sentence,
            )
            raw = str(item["relation"])
            if head is None or tail is None or not raw:
                continue
            if (
                typed_by_ner
            ):  # the arguments are the upstream entity rows: carry their type
                head["type"] = ner_type(
                    ner_by_sentence, sent_id, head["start"], head["end"]
                )
                tail["type"] = ner_type(
                    ner_by_sentence, sent_id, tail["start"], tail["end"]
                )
            key = (sent_id, head["start"], head["end"], raw, tail["start"], tail["end"])
            if key in seen:
                continue
            seen.add(key)
            rows.append(
                kc.relation(
                    paper_id,
                    sent_id,
                    COMPONENT,
                    head["text"],
                    tail["text"],
                    predicate=raw if schema.is_relation(raw) else "",
                    raw_predicate=raw,
                    subject_type=head["type"],
                    object_type=tail["type"],
                    score=score01(item.get("score")),
                    subject_resolved=resolve_argument(
                        coref_by_sentence, sent_id, *span_of(head)
                    ),
                    object_resolved=resolve_argument(
                        coref_by_sentence, sent_id, *span_of(tail)
                    ),
                    subject_start=head["start"],
                    subject_end=head["end"],
                    object_start=tail["start"],
                    object_end=tail["end"],
                )
            )
    return rows


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    logging.getLogger("transformers").setLevel(logging.ERROR)
    inputs = kc.load_job_inputs(args)
    if inputs.schema is None:
        fail(
            f"{COMPONENT}: --schema is required; the entity and relation labels come from it"
        )
    sentences = in_scope_sentences(inputs.sentences)
    paper_id = inputs.sentences["paper_id"]
    ner_by_sentence = rows_by_sentence(inputs.upstream.get("ner", []), "entity")
    coref_by_sentence = index_coref(inputs.upstream.get("coref", []))
    log(
        f"{COMPONENT}: {len(sentences)} in-scope sentence(s) in {args.input}; upstream: "
        f"{sum(len(rows) for rows in ner_by_sentence.values())} entity row(s), "
        f"{sum(len(rows) for rows in coref_by_sentence.values())} coref row(s)"
    )

    device = choose_device(args.device)
    started = time.perf_counter()
    model = load_model(
        args.model,
        device,
        None if args.dtype == "fp32" else args.dtype,
        not args.download,
    )
    log(
        f"{COMPONENT}: {type(model).__name__} {args.model} loaded on {device} in {time.perf_counter() - started:.1f}s"
    )
    if not callable(getattr(model, "predict_relations", None)):
        fail(
            f"{COMPONENT}: {args.model!r} loads as {type(model).__name__}, not a joint entity-relation model"
        )

    input_spans = None
    if args.entities == "ner":
        input_spans = upstream_spans(ner_by_sentence, sentences)
        usable = sum(len(spans) for spans in input_spans)
        if not usable:
            fail(
                f"{COMPONENT}: --entities ner needs `ner` rows with offsets in --upstream; none were found"
            )
        log(f"{COMPONENT}: restricting arguments to {usable} upstream entity span(s)")

    texts = [sentence["text"] for sentence in sentences]

    def infer(batch_size: int) -> Any:
        return model.inference(
            texts,
            labels=label_prompts(inputs.schema, args.with_descriptions),
            relations=inputs.schema.relation_labels,
            threshold=args.threshold,
            adjacency_threshold=args.adjacency_threshold,
            relation_threshold=args.relation_threshold,
            flat_ner=args.flat_entities,
            batch_size=batch_size,
            input_spans=input_spans,
            return_relations=True,
        )

    loaded = time.perf_counter()
    (_found_entities, found_per_sentence), batch_size = run_with_backoff(
        COMPONENT, infer, args.batch_size
    )
    log_timing(
        COMPONENT,
        device,
        len(sentences),
        loaded - started,
        time.perf_counter() - loaded,
        batch_size,
    )
    rows = rows_from_outputs(
        paper_id,
        sentences,
        found_per_sentence,
        inputs.schema,
        ner_by_sentence,
        coref_by_sentence,
        args.entities == "ner",
    )
    kc.finish(rows, args)


if __name__ == "__main__":
    main()
