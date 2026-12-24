"""The parquet tables the harness writes (contract/README.md, section 9).

``assertions.parquet`` has the row keys of section 2 as its columns: strings,
with integer offsets and a float ``score``, all nullable. The tables of the
graph step (``kgp.graph``) are defined here too, so their column names have
one home.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import kgp_contract as kc
import pyarrow as pa
import pyarrow.parquet as pq

STRING, INTEGER, FLOAT, BOOLEAN = pa.string(), pa.int64(), pa.float64(), pa.bool_()
STRINGS = pa.list_(pa.string())

#: Mirrors ``kgp_contract.assertions.INT_KEYS``, which is not exported.
INT_KEYS = ("subject_start", "subject_end", "object_start", "object_end")

ASSERTIONS = "assertions.parquet"
SENTENCES = "sentences.parquet"
TRIPLES = "triples.parquet"
ENTITIES = "entities.parquet"
GRAPHML = "graph.graphml"
TURTLE = "graph.ttl"
RUN_REPORT = "run_report.json"


def _assertions_schema() -> pa.Schema:
    fields = []
    for key in kc.ROW_KEYS:
        arrow = INTEGER if key in INT_KEYS else FLOAT if key == "score" else STRING
        fields.append(pa.field(key, arrow, nullable=True))
    return pa.schema(fields)


ASSERTION_SCHEMA = _assertions_schema()

#: One row per sentence of every paper in the run: what ``kgp_contract``
#: keeps, and how many rows each sentence got.
SENTENCE_SCHEMA = pa.schema(
    [
        pa.field("paper_id", STRING),
        pa.field("sent_id", STRING),
        pa.field("section_id", STRING),
        pa.field("section_name", STRING),
        pa.field("kind", STRING),
        pa.field("in_scope", BOOLEAN),
        pa.field("n_entity", INTEGER),
        pa.field("n_relation", INTEGER),
        pa.field("n_coref", INTEGER),
    ]
)

ENTITY_SCHEMA = pa.schema(
    [
        pa.field("key", STRING),
        pa.field("type", STRING),
        pa.field("display", STRING),
        pa.field("n_rows", INTEGER),
        pa.field("paper_ids", STRINGS),
        pa.field("components", STRINGS),
        pa.field("surfaces", STRINGS),
    ]
)

TRIPLE_SCHEMA = pa.schema(
    [
        pa.field("subject_key", STRING),
        pa.field("subject_type", STRING),
        pa.field("subject_display", STRING),
        pa.field("predicate", STRING),
        pa.field("object_key", STRING),
        pa.field("object_type", STRING),
        pa.field("object_display", STRING),
        pa.field("raw_predicates", STRINGS),
        pa.field("n_rows", INTEGER),
        pa.field("paper_ids", STRINGS),
        pa.field("sent_ids", STRINGS),
        pa.field("components", STRINGS),
        pa.field("first_sent_id", STRING),
        pa.field("sentence_text", STRING),
        pa.field("mean_score", FLOAT),
    ]
)


def write_table(path: Path, rows: Sequence[dict[str, Any]], schema: pa.Schema) -> int:
    """Write ``rows`` as a parquet file with exactly the schema's columns, in
    its order. Keys a row lacks are null. Returns the number of rows."""
    records = [{name: row.get(name) for name in schema.names} for row in rows]
    table = pa.Table.from_pylist(records, schema=schema)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
    return table.num_rows


def read_rows(path: Path) -> list[dict[str, Any]]:
    """Read a parquet file as plain dictionaries; null stays ``None``."""
    return pq.read_table(path).to_pylist()
