"""kgp-contract: the file formats shared by every component of the KG pilot.

Stdlib only, Python 3.8+. Imported on the host (harness, scoring) and inside
job containers. The normative text is ``contract/README.md``.
"""

from __future__ import annotations

__version__ = "1.1.1"

from .assertions import (
    RECORD_TYPES,
    ROW_KEYS,
    coref,
    entity,
    graph_object,
    graph_subject,
    read_assertions,
    relation,
    summarize,
    validate_assertion,
    validate_rows,
    write_assertions,
)
from .canon import AliasTable, normalize, token_jaccard, tokens
from .cli import JobInputs, finish, job_parser, load_job_inputs
from .schema import (
    Schema,
    load_schema,
    validate_schema,
)
from .scope import (
    EXCLUDED_SECTION_RE,
    is_in_scope,
    scope_ids,
    section_name,
)
from .sentences import (
    IN_SCOPE_KINDS,
    SENTENCE_KINDS,
    ContractError,
    add_section,
    add_sentence,
    iter_sentences,
    load_sentences,
    make_sent_id,
    new_document,
    sentence_index,
    slugify,
    validate_sentences,
    write_sentences,
)

__all__ = [
    "EXCLUDED_SECTION_RE",
    "IN_SCOPE_KINDS",
    "RECORD_TYPES",
    "ROW_KEYS",
    "SENTENCE_KINDS",
    "AliasTable",
    "ContractError",
    "JobInputs",
    "Schema",
    "add_section",
    "add_sentence",
    "coref",
    "entity",
    "finish",
    "graph_object",
    "graph_subject",
    "is_in_scope",
    "iter_sentences",
    "job_parser",
    "load_job_inputs",
    "load_schema",
    "load_sentences",
    "make_sent_id",
    "new_document",
    "normalize",
    "read_assertions",
    "relation",
    "scope_ids",
    "section_name",
    "sentence_index",
    "slugify",
    "summarize",
    "token_jaccard",
    "tokens",
    "validate_assertion",
    "validate_rows",
    "validate_schema",
    "validate_sentences",
    "write_assertions",
    "write_sentences",
]
