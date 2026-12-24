"""``stats``: what the graph of one experiment looks like.

From ``out/<exp>/triples.parquet`` and ``out/<exp>/entities.parquet`` (read as
``tables.py`` describes), with the raw mentions from ``assertions.parquet``:

- counts of entities and triples, and of the papers the triples come from
- type histograms: entities per type, triples per relation, per endpoint types
- connected components over entities and triples, and the share of entities
  in the largest one
- the ten highest-degree entities (degree: the triples an entity takes part in)
- duplicate rate: one minus distinct canonical entities over distinct raw
  mentions. Raw mentions are the surface strings of ``entity`` rows (their
  subject) and of ``relation`` rows (subject and object) in
  ``assertions.parquet``, counted once per distinct string. Canonical means
  through ``normalize`` and the experiment's alias table. The rate after
  ``normalize`` alone is reported beside it: that is the merging that case
  and punctuation do, before any alias.
- entities with no relation: in no triple, neither as subject nor as object
- the share of triples whose endpoint types break the schema's expectations
  (the ``subject`` and ``object`` lists of the relation; an empty list accepts
  any type). An untyped endpoint where a type is expected breaks it. A
  predicate that is not in the schema (the harness writes an unmapped relation
  as ``raw/<phrase>``) has no expectations: it is counted apart, as
  ``outside_schema``, and never as a break.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

import kgp_contract as contract
import networkx as nx

from . import report, tables
from .paths import Experiment, Repo, load_alias_table, load_schema

TOP_DEGREES = 10
EXAMPLES = 20


def raw_mentions(table: tables.Table, columns: dict[str, str]) -> list[str]:
    """The surface mentions of an experiment, one per entity mention."""
    found: list[str] = []
    for row in table.rows:
        kind = tables.clean(row[columns["record_type"]])
        if kind == "entity":
            found.append(tables.clean(row[columns["subject"]]))
        elif kind == "relation":
            found.append(tables.clean(row[columns["subject"]]))
            found.append(tables.clean(row[columns["object"]]))
    return [mention for mention in found if mention]


def schema_break(schema: contract.Schema, triple: tables.Triple) -> str | None:
    """Why a triple breaks the schema's expectations, or ``None``.

    A predicate that is not in the schema has no expectations, so it cannot
    break them. The harness keeps an unmapped relation as ``raw/<phrase>``;
    those triples are counted apart (``outside_schema``)."""
    definition = schema.relations.get(triple.predicate)
    if definition is None:
        return None
    reasons = []
    for side, value in (("subject", triple.subject_type), ("object", triple.object_type)):
        expected = definition.get(side) or []
        if expected and value not in expected:
            reasons.append(f"{side} is {value or 'untyped'}, not {' or '.join(expected)}")
    return "; ".join(reasons) or None


def compute(repo: Repo, experiment: Experiment) -> dict[str, Any]:
    """The statistics of one experiment; what ``stats.json`` holds."""
    schema = load_schema(experiment.schema_path, f"the schema of '{experiment.name}'")
    aliases = load_alias_table(experiment.aliases_path, f"the alias table of '{experiment.name}'")
    entities = tables.read_entity_table(experiment.out("entities.parquet"), aliases)
    table = tables.read_triples(experiment.out("triples.parquet"), aliases, entities.types)
    assertions, assertion_columns = tables.read_assertions(
        experiment.out("assertions.parquet"), ("record_type", "subject", "object")
    )

    listed = set(entities.types)
    # An endpoint the entity table does not list takes its type from the triples.
    types = dict(entities.types)
    for triple in table.triples:
        for key, kind in (
            (triple.subject, triple.subject_type),
            (triple.object, triple.object_type),
        ):
            if key not in types:
                types[key] = kind
    keys = set(types)
    unlisted = keys - listed

    degree: Counter = Counter()
    as_subject: Counter = Counter()
    as_object: Counter = Counter()
    linked: set[str] = set()
    papers: set[str] = set()
    relation_labels: Counter = Counter()
    endpoint_types: Counter = Counter()
    breaking = 0
    outside = 0
    breaking_per_relation: Counter = Counter()
    break_kinds: Counter = Counter()
    graph = nx.Graph()
    graph.add_nodes_from(keys)
    for triple in table.triples:
        as_subject[triple.subject] += 1
        as_object[triple.object] += 1
        degree[triple.subject] += 1
        degree[triple.object] += 1 if triple.object != triple.subject else 0
        linked.update((triple.subject, triple.object))
        papers.update(triple.papers)
        relation_labels[triple.predicate] += 1
        pair = f"{triple.subject_type or '(untyped)'} -> {triple.object_type or '(untyped)'}"
        endpoint_types[pair] += 1
        graph.add_edge(triple.subject, triple.object)
        if triple.predicate not in schema.relations:
            outside += 1
        reason = schema_break(schema, triple)
        if reason:
            breaking += 1
            breaking_per_relation[triple.predicate] += 1
            break_kinds[f"{triple.predicate}: {reason}"] += 1

    sizes = sorted((len(component) for component in nx.connected_components(graph)), reverse=True)
    largest = sizes[0] if sizes else 0

    mentions = raw_mentions(assertions, assertion_columns)
    raw_distinct = len(set(mentions))
    normalized_distinct = len({contract.normalize(m) for m in mentions})
    canonical_distinct = len({aliases.key(m) for m in mentions})

    entity_types = Counter(types[key] for key in keys)
    without = sorted(key for key in keys if key not in linked)
    hubs = sorted(keys, key=lambda key: (-degree[key], key))[:TOP_DEGREES]

    return {
        "experiment": experiment.name,
        "entities": len(keys),
        "entity_table_rows": len(listed),
        "endpoints_not_in_entity_table": len(unlisted),
        "triples": len(table.triples),
        "rows_without_label": table.unlabeled,
        "papers": len(papers) if table.has_papers or table.has_sentences else None,
        "entity_types": dict(sorted(entity_types.items())),
        "relation_labels": dict(sorted(relation_labels.items())),
        "endpoint_types": dict(endpoint_types.most_common()),
        "components": {
            "count": len(sizes),
            "singletons": sum(1 for size in sizes if size == 1),
            "largest": largest,
            "share_in_largest": largest / len(keys) if keys else None,
        },
        "hubs": [
            {
                "entity": key,
                "display": tables.display_of(key, aliases, entities.displays),
                "type": types[key],
                "degree": degree[key],
                "as_subject": as_subject[key],
                "as_object": as_object[key],
            }
            for key in hubs
        ],
        "duplicates": {
            "raw_distinct_mentions": raw_distinct,
            "normalized_distinct_mentions": normalized_distinct,
            "canonical_distinct_mentions": canonical_distinct,
            "canonical_entities": len(listed),
            "rate": 1 - len(listed) / raw_distinct if raw_distinct else None,
            "rate_after_normalize_only": 1 - normalized_distinct / raw_distinct
            if raw_distinct
            else None,
            "entity_table_matches_alias_table": len(listed) == canonical_distinct,
        },
        "entities_without_relation": {
            "count": len(without),
            "share": len(without) / len(keys) if keys else None,
            "examples": [{"entity": key, "type": types[key]} for key in without[:EXAMPLES]],
        },
        "schema_breaks": {
            "breaking": breaking,
            "triples": len(table.triples),
            "share": breaking / len(table.triples) if table.triples else None,
            "per_relation": dict(sorted(breaking_per_relation.items())),
            "kinds": dict(break_kinds.most_common()),
        },
        "outside_schema": {
            "count": outside,
            "share": outside / len(table.triples) if table.triples else None,
        },
    }


def render_markdown(stats: dict[str, Any]) -> str:
    """``stats.md``: the numbers of ``stats.json``, to be read."""
    components, duplicates = stats["components"], stats["duplicates"]
    alone, breaks = stats["entities_without_relation"], stats["schema_breaks"]
    unlisted = stats["endpoints_not_in_entity_table"]
    papers = stats["papers"] if stats["papers"] is not None else "not in the table"
    lines = [
        f"# Graph statistics: {stats['experiment']}",
        "",
        f"Entities: {stats['entities']} ({stats['entity_table_rows']} in entities.parquet"
        + (f", {unlisted} endpoints it does not list" if unlisted else "")
        + "). "
        f"Triples: {stats['triples']}"
        + (
            f" ({stats['rows_without_label']} row(s) without an edge label left out)."
            if stats["rows_without_label"]
            else "."
        )
        + f" Papers the triples come from: {papers}.",
        "",
        "## Entity types",
        "",
        report.table(
            ["type", "entities"],
            [(label or "(untyped)", count) for label, count in stats["entity_types"].items()],
        ),
        "",
        "## Relation labels",
        "",
        report.table(
            ["relation", "triples"],
            [(label or "(no label)", count) for label, count in stats["relation_labels"].items()],
        ),
        "",
        "## Endpoint types",
        "",
        "Subject type to object type; the ten most common.",
        "",
        report.table(
            ["subject -> object", "triples"],
            list(stats["endpoint_types"].items())[:TOP_DEGREES],
        ),
        "",
        "## Components",
        "",
        f"Connected components: {components['count']} "
        f"({components['singletons']} are a lone entity). Largest: {components['largest']} of "
        f"{stats['entities']} entities ({report.number(components['share_in_largest'])}).",
        "",
        "## Hubs",
        "",
        "The ten highest-degree entities. Degree is the number of triples an entity takes part in.",
        "",
        report.table(
            ["entity", "type", "degree", "as subject", "as object"],
            [
                (
                    hub["display"],
                    hub["type"] or "(untyped)",
                    hub["degree"],
                    hub["as_subject"],
                    hub["as_object"],
                )
                for hub in stats["hubs"]
            ],
        ),
        "",
        "## Duplicates",
        "",
        f"Distinct raw mentions in assertions.parquet: {duplicates['raw_distinct_mentions']}. "
        f"After normalize(): {duplicates['normalized_distinct_mentions']}. "
        f"After the alias table: {duplicates['canonical_distinct_mentions']}.",
        "",
        "Duplicate rate, one minus distinct canonical entities over distinct raw mentions: "
        f"{report.number(duplicates['rate'])}. After normalize() alone: "
        f"{report.number(duplicates['rate_after_normalize_only'])}. "
        "The difference is what the alias table adds.",
        "",
        f"entities.parquet lists {duplicates['canonical_entities']} entities; the alias table "
        f"on assertions.parquet gives {duplicates['canonical_distinct_mentions']}: "
        + ("they agree." if duplicates["entity_table_matches_alias_table"] else "THEY DISAGREE."),
        "",
        "## Entities with no relation",
        "",
        f"{report.share(alone['count'], stats['entities'])} entities are in no triple.",
    ]
    if alone["examples"]:
        lines.append("")
        lines.append(
            "First: " + ", ".join(example["entity"] for example in alone["examples"]) + "."
        )
    lines += [
        "",
        "## Schema expectations",
        "",
        "Triples whose endpoint types break the schema: "
        f"{report.share(breaks['breaking'], breaks['triples'])}.",
        "",
        report.table(
            ["relation", "breaking triples"],
            list(breaks["per_relation"].items()) or [("(none)", 0)],
        ),
        "",
        report.table(
            ["what breaks", "triples"],
            list(breaks["kinds"].items())[:EXAMPLES] or [("(none)", 0)],
        ),
    ]
    outside = stats["outside_schema"]
    if outside["count"]:
        lines += [
            "",
            f"{report.share(outside['count'], stats['triples'])} triple(s) carry a predicate "
            "outside the schema (raw/...). They have no expectations to break.",
        ]
    return "\n".join(lines) + "\n"


def write_outputs(repo: Repo, experiment: Experiment, stats: dict[str, Any]) -> None:
    """``stats.json`` and ``stats.md`` in the experiment's output directory."""
    out = experiment.out("")
    out.mkdir(parents=True, exist_ok=True)
    (out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    (out / "stats.md").write_text(render_markdown(stats), encoding="utf-8")
