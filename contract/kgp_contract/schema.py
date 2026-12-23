"""The domain schema: entity types and relation labels, one JSON file.

Stdlib only, Python 3.8+. Components take their labels from this file, so a
new schema is a config edit, not a code change.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from .sentences import ContractError

#: Entity labels are PascalCase: ``Method``, ``Dataset``, ``ApplicationDomain``.
ENTITY_LABEL_RE = re.compile(r"^[A-Z][A-Za-z0-9]*$")
#: Relation labels are lower-case with hyphens: ``used-for``, ``evaluated-on``.
RELATION_LABEL_RE = re.compile(r"^[a-z][a-z0-9-]*$")

RESERVED_LABELS = ("coref",)


class Schema:
    """Entity types and relation labels, each with a description."""

    def __init__(
        self,
        schema_id: str,
        entities: Dict[str, str],
        relations: Dict[str, Dict[str, Any]],
        source: Optional[str] = None,
    ) -> None:
        self.schema_id = schema_id
        self.entities = entities
        self.relations = relations
        self.source = source

    @property
    def entity_labels(self) -> List[str]:
        return list(self.entities)

    @property
    def relation_labels(self) -> List[str]:
        return list(self.relations)

    def is_entity(self, label: str) -> bool:
        return label in self.entities

    def is_relation(self, label: str) -> bool:
        return label in self.relations

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"Schema({self.schema_id!r}, {len(self.entities)} entities, "
            f"{len(self.relations)} relations)"
        )


def validate_schema(doc: Any) -> List[str]:
    """Return every problem with a schema document. Empty list means valid."""
    if not isinstance(doc, dict):
        return ["schema is not a JSON object"]
    problems: List[str] = []
    for key in ("schema_id", "entities", "relations"):
        if key not in doc:
            problems.append(f"missing key: {key}")
    if problems:
        return problems
    if not isinstance(doc["schema_id"], str) or not doc["schema_id"].strip():
        problems.append("schema_id must be a non-empty string")
    entities = doc["entities"]
    relations = doc["relations"]
    if not isinstance(entities, dict):
        problems.append("entities must be an object of label -> description")
        entities = {}
    if not isinstance(relations, dict):
        problems.append("relations must be an object of label -> definition")
        relations = {}
    for label, description in entities.items():
        if not ENTITY_LABEL_RE.match(label):
            problems.append(f"entity label {label!r} must match {ENTITY_LABEL_RE.pattern}")
        if not isinstance(description, str) or not description.strip():
            problems.append(f"entity {label!r} needs a description")
    for label, definition in relations.items():
        if not RELATION_LABEL_RE.match(label):
            problems.append(f"relation label {label!r} must match {RELATION_LABEL_RE.pattern}")
        if label in RESERVED_LABELS:
            problems.append(f"relation label {label!r} is reserved")
        if not isinstance(definition, dict):
            problems.append(f"relation {label!r} must be an object")
            continue
        description = definition.get("description")
        if not isinstance(description, str) or not description.strip():
            problems.append(f"relation {label!r} needs a description")
        for side in ("subject", "object"):
            allowed = definition.get(side, [])
            if not isinstance(allowed, list) or not all(isinstance(x, str) for x in allowed):
                problems.append(f"relation {label!r}: {side} must be a list of entity labels")
                continue
            for entity_label in allowed:
                if entity_label not in entities:
                    problems.append(
                        f"relation {label!r}: {side} refers to unknown entity label "
                        f"{entity_label!r}"
                    )
    return problems


def load_schema(path: str) -> Schema:
    """Read and validate ``schema.json``. Raises ``ContractError`` if invalid."""
    with open(path, encoding="utf-8") as handle:
        doc = json.load(handle)
    problems = validate_schema(doc)
    if problems:
        raise ContractError(f"{path}: {'; '.join(problems)}")
    return Schema(doc["schema_id"], doc["entities"], doc["relations"], source=path)
