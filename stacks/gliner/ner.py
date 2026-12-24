"""gliner-ner: zero-shot entity extraction with GLiNER, as a job container.

Reads one paper (``sentences.json``), labels the in-scope sentences with the
entity labels of the schema file and writes ``entity`` rows through
``kgp_contract``::

    python /work/ner.py --input /input/sentences.json --schema /input/schema.json \\
        --output /output/assertions.jsonl --model gliner-community/gliner_medium-v2.5 \\
        --threshold 0.5 --batch-size 8

GLiNER scores whole words, split here on whitespace, and the library maps each
predicted span back to character offsets in the sentence. The script quotes
``sentence[start:end]`` for every mention, so a mention can never be a
reconstructed token string that the sentence does not contain.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from typing import Any

import kgp_contract as kc

from common import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_NER_MODEL,
    Row,
    add_batch_size,
    add_switch,
    clamp01,
    fail,
    in_scope_sentences,
    label_prompts,
    log,
    log_timing,
    score01,
    trim_span,
)
from gliner_io import choose_device, load_model, run_with_backoff

COMPONENT = "gliner-ner"


def build_parser() -> Any:
    parser = kc.job_parser(
        "Zero-shot entity extraction with GLiNER; writes `entity` rows for one paper"
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_NER_MODEL,
        help=f"Hugging Face id (default: {DEFAULT_NER_MODEL})",
    )
    parser.add_argument(
        "--threshold",
        type=clamp01,
        default=0.5,
        help="minimum entity score, 0 to 1 (default: 0.5)",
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
    add_switch(
        parser,
        "--download",
        "allow downloads from Hugging Face; default: only the warmed cache is read",
    )
    add_switch(
        parser,
        "--with-descriptions",
        "prompt the model with each label's schema description instead of its name",
    )
    return parser


def rows_from_outputs(
    paper_id: str,
    sentences: Sequence[dict[str, Any]],
    found_per_sentence: Sequence[Sequence[dict[str, Any]]],
    schema: kc.Schema,
) -> list[Row]:
    """Contract rows for one paper. Offsets are tightened onto the mention and
    the surface text is always sliced from the sentence itself."""
    rows: list[Row] = []
    seen = set()
    dropped = 0
    for sentence, found in zip(sentences, found_per_sentence, strict=True):
        text, sent_id = sentence["text"], sentence["sent_id"]
        for entity in sorted(found, key=lambda item: (item["start"], item["end"])):
            span = trim_span(text, entity["start"], entity["end"])
            label = str(entity["label"])
            if span is None or not schema.is_entity(label):
                dropped += 1
                continue
            start, end = span
            key = (sent_id, start, end, label)
            if key in seen:
                continue
            seen.add(key)
            row = kc.entity(
                paper_id, sent_id, COMPONENT, text[start:end], label, start, end
            )
            row["score"] = score01(entity.get("score"))
            rows.append(row)
    if dropped:
        log(
            f"{COMPONENT}: dropped {dropped} prediction(s) with an empty span or a label outside the schema"
        )
    return rows


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    logging.getLogger("transformers").setLevel(logging.ERROR)
    inputs = kc.load_job_inputs(args)
    if inputs.schema is None:
        fail(f"{COMPONENT}: --schema is required; the entity labels come from it")
    sentences = in_scope_sentences(inputs.sentences)
    paper_id = inputs.sentences["paper_id"]
    log(f"{COMPONENT}: {len(sentences)} in-scope sentence(s) in {args.input}")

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

    texts = [sentence["text"] for sentence in sentences]
    max_words = int(model.config.max_len)
    too_long = sum(
        1
        for text in texts
        if sum(1 for _ in model.data_processor.words_splitter(text)) > max_words
    )
    if too_long:
        log(
            f"{COMPONENT}: {too_long} sentence(s) exceed the model's {max_words} words; "
            "entities past the cut-off cannot be found"
        )

    def infer(batch_size: int) -> Any:
        return model.inference(
            texts,
            labels=label_prompts(inputs.schema, args.with_descriptions),
            threshold=args.threshold,
            flat_ner=True,
            batch_size=batch_size,
        )

    loaded = time.perf_counter()
    found_per_sentence, batch_size = run_with_backoff(COMPONENT, infer, args.batch_size)
    log_timing(
        COMPONENT,
        device,
        len(sentences),
        loaded - started,
        time.perf_counter() - loaded,
        batch_size,
    )
    rows = rows_from_outputs(paper_id, sentences, found_per_sentence, inputs.schema)
    kc.finish(rows, args)


if __name__ == "__main__":
    main()
