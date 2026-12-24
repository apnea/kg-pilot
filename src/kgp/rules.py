"""The OpenIE rule table: ``stacks/openie/relation_rules.csv``.

Two columns, ``pattern`` and ``label``. The pattern is a case-insensitive
regular expression that is searched, not anchored, in the normalised relation
phrase (``kgp_contract.normalize``). The first rule that matches wins.

A rule may name a label the experiment's schema does not have.
``kgp.openie`` then writes ``""`` for ``predicate`` and counts it, so a row
can never carry a label outside the schema.
"""

from __future__ import annotations

import csv
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import kgp_contract as kc

from kgp.errors import HarnessError

HEADER = ("pattern", "label")
DEFAULT_RULES = "stacks/openie/relation_rules.csv"


@dataclass(frozen=True)
class Rule:
    """One line of the table."""

    pattern: str
    label: str
    regex: re.Pattern[str]


class RuleTable:
    """The rules of one file, in file order."""

    def __init__(self, rules: Iterable[Rule], source: Path | None = None) -> None:
        self.rules: list[Rule] = list(rules)
        self.source = source

    @classmethod
    def from_csv(cls, path: Path) -> RuleTable:
        """Read the table. Blank lines and ``#`` comments are skipped, also
        above the header row."""
        rules: list[Rule] = []
        try:
            with open(path, encoding="utf-8", newline="") as handle:
                reader = csv.reader(handle)
                rows = [
                    (line_no, row)
                    for line_no, row in enumerate(reader, start=1)
                    if row and row[0].strip() and not row[0].lstrip().startswith("#")
                ]
        except OSError as error:
            raise HarnessError(f"{path}: cannot read the rule table: {error}") from error
        if not rows or tuple(cell.strip().lower() for cell in rows[0][1][:2]) != HEADER:
            raise HarnessError(f"{path}: first row must be 'pattern,label'")
        for line_no, row in rows[1:]:
            if len(row) < 2 or not row[1].strip():
                raise HarnessError(f"{path} line {line_no}: needs a pattern and a label")
            try:
                regex = re.compile(row[0].strip(), re.IGNORECASE)
            except re.error as error:
                raise HarnessError(f"{path} line {line_no}: bad pattern: {error}") from error
            rules.append(Rule(row[0].strip(), row[1].strip(), regex))
        return cls(rules, path)

    def lookup(self, phrase: str) -> str | None:
        """The label of the first rule that matches the normalised phrase,
        or ``None``."""
        normalised = kc.normalize(phrase)
        if not normalised:
            return None
        for rule in self.rules:
            if rule.regex.search(normalised):
                return rule.label
        return None

    def labels(self) -> list[str]:
        """The distinct labels of the table, in order of first appearance."""
        seen: list[str] = []
        for rule in self.rules:
            if rule.label not in seen:
                seen.append(rule.label)
        return seen
