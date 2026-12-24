"""Which sentences extraction and annotation work on.

Stdlib only, Python 3.8+. One rule, used by the runner, the sheet builder
and the scorer. The normative text is section 1 of ``contract/README.md``.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from .sentences import IN_SCOPE_KINDS

#: Sections that carry no method, result or dataset. Technical background is
#: deliberately not listed: in this field a "background" section is where the
#: definitions live.
EXCLUDED_SECTION_RE = re.compile(
    r"related works?|prior work|literature review|conclusions?|acknowledg|appendi"
    r"|supplementary|data availability|availability statement|author contributions?"
    r"|conflicts? of interest|conflicting interests?|competing interests?|funding"
    r"|references|bibliography",
    re.IGNORECASE,
)


def section_name(doc: Dict[str, Any], section_id: Optional[str]) -> Optional[str]:
    """Name of a section, or ``None``."""
    if section_id is None:
        return None
    for section in doc["sections"]:
        if section["section_id"] == section_id:
            return section.get("name")
    return None


def is_in_scope(sentence: Dict[str, Any], name: Optional[str]) -> bool:
    """In scope means kind ``abstract`` or ``prose``, in a section whose name
    does not name matter that carries no method, result or dataset."""
    if sentence.get("kind") not in IN_SCOPE_KINDS:
        return False
    return not (name and EXCLUDED_SECTION_RE.search(name))


def scope_ids(doc: Dict[str, Any]) -> List[str]:
    """Ids of the in-scope sentences of a paper, in file order."""
    names = {section["section_id"]: section.get("name") for section in doc["sections"]}
    return [
        sentence["sent_id"]
        for sentence in doc["sentences"]
        if is_in_scope(sentence, names.get(sentence.get("section_id")))
    ]
