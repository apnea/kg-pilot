"""The components an experiment file can name, and the images they run in.

Experiment files use these names (contract/README.md, section 5). A ``job``
component handles one paper per container invocation (section 6). A
``service`` component runs on the host and calls a long-lived container over
HTTP (section 7).

The image tags live here, and nowhere else in the harness: a dependency
change bumps the tag. Images hold dependencies only; the code a job runs is
mounted from ``stacks/<name>/`` and hashed into the cache key.

``code`` lists what makes the component's code, as paths from the repository
root. For a job it is the directory mounted at ``/work``. A service runs host
code, so its version also covers the harness modules (``kgp.cache``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

JOB = "job"
SERVICE = "service"

GLINER_IMAGE = "kgp/gliner:0.1.0"
DYGIEPP_IMAGE = "kgp/dygiepp:0.1.0"
CORENLP_IMAGE = "kgp/corenlp:4.6.0"


@dataclass(frozen=True)
class Component:
    """One named component."""

    name: str
    kind: str
    image: str
    code: tuple[str, ...]
    script: str | None = None
    #: Upstream roles whose ``<role>.assertions.jsonl`` the component reads.
    reads: tuple[str, ...] = ()
    #: Roles the component can fill in an experiment file.
    fills: tuple[str, ...] = ()
    #: Job only: the script that fills the image's caches, as ``/work/<script>``.
    warmup: str | None = None
    #: Extra Docker volumes of the image, such as a cache: ``name:/path``.
    volumes: tuple[str, ...] = ()

    @property
    def is_job(self) -> bool:
        return self.kind == JOB

    @property
    def mounted_code(self) -> str:
        """The directory mounted at ``/work``: the first code path."""
        return self.code[0]


COMPONENTS: Mapping[str, Component] = {
    component.name: component
    for component in (
        Component(
            name="coreferee",
            kind=JOB,
            image=GLINER_IMAGE,
            code=("stacks/gliner",),
            script="coref.py",
            fills=("coref",),
            warmup="warmup.py",
            volumes=("kgp_hf_cache:/hf_cache",),
        ),
        Component(
            name="gliner-ner",
            kind=JOB,
            image=GLINER_IMAGE,
            code=("stacks/gliner",),
            script="ner.py",
            fills=("ner",),
            warmup="warmup.py",
            volumes=("kgp_hf_cache:/hf_cache",),
        ),
        Component(
            name="gliner-relex",
            kind=JOB,
            image=GLINER_IMAGE,
            code=("stacks/gliner",),
            script="rel.py",
            reads=("ner", "coref"),
            fills=("rel",),
            warmup="warmup.py",
            volumes=("kgp_hf_cache:/hf_cache",),
        ),
        Component(
            name="dygiepp",
            kind=JOB,
            image=DYGIEPP_IMAGE,
            code=("stacks/dygiepp",),
            script="extract.py",
            fills=("ner", "rel"),
        ),
        Component(
            name="openie",
            kind=SERVICE,
            image=CORENLP_IMAGE,
            code=("stacks/openie",),
            reads=("ner",),
            fills=("rel",),
        ),
    )
}
