"""Argument parsing shared by every job script that runs inside a container.

Stdlib only, Python 3.8+. A job script ends with ``finish(rows, args)``,
which validates against the sentences and the schema before writing.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from typing import Any, Dict, List, NamedTuple, Optional

from . import assertions
from .schema import Schema, load_schema
from .sentences import ContractError, load_sentences, sentence_index

UPSTREAM_SUFFIX = ".assertions.jsonl"


class JobInputs(NamedTuple):
    sentences: Dict[str, Any]
    schema: Optional[Schema]
    upstream: Dict[str, List[Dict[str, Any]]]


def job_parser(description: str) -> argparse.ArgumentParser:
    """The standard arguments of a component job."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--input", required=True, help="sentences.json for one paper")
    parser.add_argument("--output", required=True, help="assertions.jsonl to write")
    parser.add_argument(
        "--schema", default=None, help="schema.json with the entity and relation labels"
    )
    parser.add_argument(
        "--upstream",
        action="append",
        default=[],
        metavar="DIR",
        help="directory holding <role>.assertions.jsonl from earlier stages; repeatable",
    )
    return parser


def load_job_inputs(args: argparse.Namespace) -> JobInputs:
    """Read what the container was given: sentences, schema, upstream rows."""
    doc = load_sentences(args.input)
    schema = load_schema(args.schema) if args.schema else None
    upstream: Dict[str, List[Dict[str, Any]]] = {}
    for directory in args.upstream:
        pattern = os.path.join(directory, "*" + UPSTREAM_SUFFIX)
        for path in sorted(glob.glob(pattern)):
            role = os.path.basename(path)[: -len(UPSTREAM_SUFFIX)]
            upstream[role] = assertions.read_assertions(path)
    return JobInputs(doc, schema, upstream)


def finish(rows: List[Dict[str, Any]], args: argparse.Namespace) -> None:
    """Validate, write, and print a one-line summary. Exits 2 on a contract
    error so the runner can tell a broken row from a crashed model."""
    try:
        inputs = load_job_inputs(args)
        assertions.write_assertions(
            rows, args.output, sentences=sentence_index(inputs.sentences), schema=inputs.schema
        )
    except ContractError as error:
        sys.stderr.write(f"CONTRACT ERROR: {error}\n")
        sys.exit(2)
    counts = assertions.summarize(rows)
    sys.stderr.write(
        f"wrote {len(rows)} rows to {args.output} "
        f"({counts['entity']} entity, {counts['relation']} relation, {counts['coref']} coref)\n"
    )
