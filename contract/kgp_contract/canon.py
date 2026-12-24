"""Entity keys: normalisation and the alias table.

Stdlib only, Python 3.8+. Cleanup (harness) and scoring use this one
implementation, so a gold entity and a system entity are reduced the same way.
"""

from __future__ import annotations

import csv
import re
import unicodedata
from typing import Dict, List, Optional

from .sentences import ContractError

_WHITESPACE = re.compile(r"\s+")
_NON_ALNUM = re.compile(r"[^0-9a-z]+")

ALIAS_HEADER = ("alias", "canonical")


def normalize(text: str) -> str:
    """The entity key before aliases: NFKC, case fold, non-alphanumerics to
    one space, trimmed. ``"BERT-base"`` and ``"bert base"`` share a key."""
    folded = unicodedata.normalize("NFKC", text).casefold()
    return _WHITESPACE.sub(" ", _NON_ALNUM.sub(" ", folded)).strip()


def tokens(text: str) -> List[str]:
    """Normalised tokens of a mention."""
    return normalize(text).split()


def token_jaccard(first: str, second: str) -> float:
    """Token overlap of two mentions: |A and B| / |A or B|. 0.0 to 1.0."""
    left = set(tokens(first))
    right = set(tokens(second))
    if not left and not right:
        return 1.0
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)


class AliasTable:
    """Maps spelling variants onto one canonical entity.

    ``key(mention)`` is the normalised, alias-resolved identity of a mention.
    ``display(key)`` is the canonical spelling the table lists for that key,
    or ``None`` when the table has none.
    """

    def __init__(self, mapping: Optional[Dict[str, str]] = None) -> None:
        self._alias_to_display: Dict[str, str] = {}
        self._key_to_display: Dict[str, str] = {}
        for alias, canonical in (mapping or {}).items():
            self.add(alias, canonical)

    def add(self, alias: str, canonical: str) -> None:
        """Add one row. A row whose alias and canonical normalise to the same
        key only fixes the display form; it is not an alias."""
        if not normalize(alias) or not normalize(canonical):
            raise ContractError(
                f"alias and canonical must not be empty: {alias!r} -> {canonical!r}"
            )
        self._key_to_display.setdefault(normalize(canonical), canonical)
        if normalize(alias) != normalize(canonical):
            self._alias_to_display[normalize(alias)] = canonical

    @classmethod
    def from_csv(cls, path: str) -> AliasTable:
        """Read a two-column CSV with the header ``alias,canonical``."""
        table = cls()
        with open(path, encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            if header is None or tuple(h.strip().lower() for h in header[:2]) != ALIAS_HEADER:
                raise ContractError(f"{path}: first row must be 'alias,canonical'")
            for line_no, row in enumerate(reader, start=2):
                if not row or all(not cell.strip() for cell in row):
                    continue
                if len(row) < 2:
                    raise ContractError(f"{path} line {line_no}: need alias and canonical")
                if not row[0].strip() or not row[1].strip():
                    raise ContractError(
                        f"{path} line {line_no}: alias and canonical must not be empty"
                    )
                table.add(row[0].strip(), row[1].strip())
        return table

    def __len__(self) -> int:
        return len(self._alias_to_display)

    def key(self, mention: str) -> str:
        """Normalised identity of a mention, following alias chains.

        Every spelling of one entity lands on the same key. A cycle in the
        table leaves the mention as it is.
        """
        current = normalize(mention)
        visited = {current}
        while current in self._alias_to_display:
            following = normalize(self._alias_to_display[current])
            if following in visited:
                return normalize(mention)
            visited.add(following)
            current = following
        return current

    def display(self, key: str) -> Optional[str]:
        """Canonical spelling for a key, or ``None``."""
        return self._key_to_display.get(key)
