"""The cache key of a stage (contract/README.md, section 8).

A stage's output is stored under ``cache/<component>/<version>/<config-hash>/
<input-hash>/``:

- ``version`` is the image id plus a hash of the component's mounted code. A
  service runs host code, so its version also covers the harness modules.
- ``config-hash`` covers the component's parameters and the schema file. A
  parameter that names a file, such as the OpenIE rule table, brings in that
  file's content.
- ``input-hash`` covers the input sentence file and every upstream file the
  component reads. A role that no stage fills counts as absent, explicitly.

Next to ``assertions.jsonl`` sits ``meta.json`` with how the output was made.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kgp.paths import Repo

#: Only source files are hashed: under a directory, a file counts when its
#: suffix is one of these. ``make lint`` leaves ``.ruff_cache`` under
#: ``stacks/`` and Python leaves ``__pycache__``; neither is code, and hashing
#: them would empty the cache on every lint run. Neither is a README.
SOURCE_SUFFIXES = frozenset(
    {".py", ".json", ".csv", ".txt", ".yaml", ".yml", ".toml", ".cfg", ".ini", ".sh"}
)
SKIPPED_NAMES = frozenset({"__pycache__", ".pytest_cache", ".ruff_cache", ".DS_Store"})
HASH_CHARS = 16
VERSION_CHARS = 12
ASSERTIONS_FILE = "assertions.jsonl"
META_FILE = "meta.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def digest_object(value: Any) -> str:
    """A stable hash of a JSON-able value."""
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def digest_bytes(parts: Sequence[bytes]) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part)
    return digest.hexdigest()


def code_files(path: Path) -> list[Path]:
    """The source files under a path, in a stable order: a file keeps its
    suffix whatever it is; under a directory only source suffixes count, and
    no cache or hidden directory is entered."""
    if path.is_file():
        return [path]
    if not path.is_dir():
        return []
    found: list[Path] = []
    for names, dirs, files in os.walk(path):
        dirs[:] = sorted(d for d in dirs if d not in SKIPPED_NAMES and not d.startswith("."))
        for name in sorted(files):
            if name.startswith(".") or Path(name).suffix.lower() not in SOURCE_SUFFIXES:
                continue
            found.append(Path(names) / name)
    return found


def hash_code(repo: Repo, paths: Sequence[str]) -> str:
    """A hash of the name and the content of every source file under the
    paths, each taken relative to the repository root. The order of the paths
    does not matter; a missing path is hashed as missing."""
    parts: list[bytes] = []
    for each in sorted(set(paths)):
        files = code_files(repo.resolve(each))
        parts.append(f"{each}:{len(files)}\0".encode())
        for file in files:
            parts.append(repo.rel(file).encode("utf-8") + b"\0")
            parts.append(sha256_file(file).encode("ascii"))
    return digest_bytes(parts)


def harness_code_hash(repo: Repo) -> str:
    """A hash of the harness's own modules, the ``src/kgp/*.py`` files. The
    evaluation package under ``src/kgp/evaluation`` is not part of it."""
    package = repo.path("src", "kgp")
    modules = sorted(str(path.relative_to(repo.root)) for path in package.glob("*.py"))
    return hash_code(repo, modules)


def file_digest(repo: Repo, value: Any) -> str | None:
    """The content hash of a parameter value that names an existing file,
    else ``None``."""
    if not isinstance(value, str) or not value or "\n" in value:
        return None
    path = repo.resolve(value)
    return sha256_file(path) if path.is_file() else None


@dataclass(frozen=True)
class CacheKey:
    """Where a stage's output lives."""

    component: str
    version: str
    config_hash: str
    input_hash: str

    def dir(self, cache_root: Path) -> Path:
        return (
            cache_root
            / self.component
            / self.version
            / self.config_hash[:HASH_CHARS]
            / self.input_hash[:HASH_CHARS]
        )


def version_of(image_id: str | None, code_hash: str) -> str:
    """``version``: 12 hex of the image id and 12 of the code hash."""
    image = (image_id or "").split(":", 1)[-1][:VERSION_CHARS] or "noimage"
    return f"{image}-{code_hash[:VERSION_CHARS]}"


def config_digest(
    repo: Repo, params: dict[str, Any], schema_path: Path, extra: dict[str, Any]
) -> str:
    """``config-hash``: the parameters, the files they name, the schema file,
    and what the component adds to it (``extra``)."""
    return digest_object(
        {
            "params": params,
            "param_files": {key: file_digest(repo, value) for key, value in params.items()},
            "schema": sha256_file(schema_path),
            **extra,
        }
    )


def input_digest(inputs: Sequence[tuple[str, str | None]]) -> str:
    """``input-hash``: ``(label, content hash or None)`` pairs, in order."""
    return digest_object(list(inputs))


def write_json(path: Path, value: Any) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=1, sort_keys=False, default=str)
        handle.write("\n")


def read_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def now_iso() -> str:
    """A local timestamp with its offset."""
    return time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime())
