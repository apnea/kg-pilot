"""Where the harness reads and writes, relative to the repository root.

The layout is the one in ``AGENTS.md`` and contract/README.md, sections 8 and
9. The root is ``--root``, the working directory by default, because the
Makefile runs ``uv run kgp`` from the repository root.
"""

from __future__ import annotations

import re
from pathlib import Path

from kgp.errors import HarnessError

#: Experiment names are file names under ``experiments/`` and ``out/``.
EXPERIMENT_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,63}$")
#: Directories that make a directory the repository.
ROOT_MARKERS = ("experiments", "contract", "stacks")


class Repo:
    """The repository root, and the paths under it."""

    def __init__(self, root: Path | str = ".") -> None:
        self.root = Path(root).resolve()

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Repo({str(self.root)!r})"

    def path(self, *parts: str) -> Path:
        """A path under the root. An absolute part is taken as it is."""
        return self.root.joinpath(*parts)

    def resolve(self, value: str) -> Path:
        """A path as an experiment file spells it: relative to the root
        unless absolute."""
        path = Path(value)
        return path if path.is_absolute() else self.root / value

    def rel(self, path: Path | str) -> str:
        """A path as printed in messages: relative to the root when inside."""
        path = Path(path)
        try:
            return str(path.relative_to(self.root))
        except ValueError:
            return str(path)

    def require(self) -> None:
        """Fail unless the root looks like the repository."""
        missing = [name for name in ROOT_MARKERS if not (self.root / name).is_dir()]
        if missing:
            raise HarnessError(
                f"{self.root} is not the kg-pilot repository: no "
                + ", ".join(f"'{name}/'" for name in missing)
                + " directory; pass --root"
            )

    def experiment_path(self, name: str) -> Path:
        return self.path("experiments", f"{name}.yaml")

    def experiment_names(self) -> list[str]:
        """Experiment files under ``experiments/``: names that pass the regex."""
        names = []
        for path in sorted(self.path("experiments").glob("*.yaml")):
            stem = path.stem
            if EXPERIMENT_NAME_RE.match(stem) and stem not in names:
                names.append(stem)
        return names

    def sentences_path(self, paper_id: str) -> Path:
        return self.path("text", f"{paper_id}.sentences.json")

    def parsed_paper_ids(self) -> list[str]:
        """Every parsed paper, by ``paper_id``, sorted."""
        return sorted(
            path.name[: -len(".sentences.json")]
            for path in self.path("text").glob("*.sentences.json")
            if path.is_file()
        )

    def out_dir(self, experiment: str) -> Path:
        return self.path("out", experiment)

    def cache_root(self) -> Path:
        return self.path("cache")
