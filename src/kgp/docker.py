"""The Docker command lines the harness runs, and the one way to run them.

Every bind mount carries the ``z`` flag: this host runs SELinux enforcing, and
without it the container sees an empty directory (contract/README.md, section
6). Job containers run with ``--rm`` and ``--network none``; only warm-up,
which downloads weights, gets a network.

Docker on this host is rootful, so a job runs as the harness user
(``--user uid:gid``). Otherwise the files it writes to ``/output`` belong to
root and the harness cannot replace them. The one container that runs as root
is the handover of a cache volume (``kgp.warmup.prepare_volume``).

``Docker`` takes the function that starts a process, so tests can hand in a
fake that answers like the Docker client.
"""

from __future__ import annotations

import contextlib
import os
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from kgp.errors import HarnessError

DOCKER = "docker"
INSPECT_TIMEOUT = 60.0
TAIL_LINES = 30
TAIL_CHARS = 4000

Execute = Callable[..., subprocess.CompletedProcess[str]]


def execute(argv: list[str], timeout: float | None = None) -> subprocess.CompletedProcess[str]:
    """Run a command and capture its output. A missing binary is an error the
    caller records, so it raises ``HarnessError``."""
    try:
        return subprocess.run(
            argv, capture_output=True, text=True, errors="replace", timeout=timeout, check=False
        )
    except FileNotFoundError as error:
        raise HarnessError(f"{argv[0]}: command not found: {error}") from error


def tail(text: str, lines: int = TAIL_LINES, chars: int = TAIL_CHARS) -> str:
    """The last lines of a captured output, bounded in length."""
    if not text:
        return ""
    kept = text.strip().splitlines()[-lines:]
    joined = "\n".join(kept)
    return joined[-chars:]


@dataclass(frozen=True)
class Mount:
    """A bind mount. ``mode`` is ``ro`` or ``rw``."""

    host: str
    container: str
    mode: str = "ro"

    def flag(self) -> str:
        return f"{self.host}:{self.container}:{self.mode},z"


def host_user() -> str:
    """The user a job container runs as: the user running the harness."""
    return f"{os.getuid()}:{os.getgid()}"


def param_flags(params: dict[str, Any]) -> list[str]:
    """The experiment's ``params`` as ``--key value``. ``True`` is a flag on
    its own; ``False`` and ``null`` are left out; a list repeats the key."""
    flags: list[str] = []
    for key, value in params.items():
        name = "--" + key.strip().lstrip("-")
        if value is None or value is False:
            continue
        if value is True:
            flags.append(name)
        elif isinstance(value, list):
            flags.extend(part for item in value for part in (name, _param_text(item)))
        else:
            flags.extend((name, _param_text(value)))
    return flags


def _param_text(value: Any) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def job_command(
    image: str,
    command: list[str],
    mounts: list[Mount],
    volumes: tuple[str, ...] = (),
    name: str | None = None,
    gpus: bool = False,
    network: bool = False,
    user: str | None = None,
) -> list[str]:
    """``docker run`` for one container.

    ``network`` is False for a job (``--network none``) and True for warm-up.
    ``user`` is the ``--user`` flag: a job and a warm-up script get the harness
    user, so their files do not come out owned by root. Without ``user`` the
    container runs as the image's own user, root.
    """
    argv = [DOCKER, "run", "--rm"]
    if name:
        argv += ["--name", name]
    if user:
        argv += ["--user", user]
    if gpus:
        argv += ["--gpus", "all"]
    if not network:
        argv += ["--network", "none"]
    for volume in volumes:
        argv += ["-v", volume]
    for mount in mounts:
        argv += ["-v", mount.flag()]
    argv.append(image)
    argv.extend(command)
    return argv


def container_command(script: str, params: dict[str, Any]) -> list[str]:
    """What a job container runs (contract/README.md, section 6)."""
    return [
        "python",
        f"/work/{script}",
        "--input",
        "/input/sentences.json",
        "--schema",
        "/input/schema.json",
        "--upstream",
        "/input/upstream",
        "--output",
        "/output/assertions.jsonl",
        *param_flags(params),
    ]


class Docker:
    """Runs Docker commands through ``execute_fn``, which tests replace."""

    def __init__(self, execute_fn: Execute | None = None) -> None:
        self._execute_fn = execute_fn

    def _execute(
        self, argv: list[str], timeout: float | None = None
    ) -> subprocess.CompletedProcess[str]:
        function = self._execute_fn or execute
        return function(argv, timeout=timeout)

    def image_id(self, image: str) -> str | None:
        """The id of an installed image, ``sha256:...``, or ``None`` when the
        image is not installed."""
        try:
            done = self._execute(
                [DOCKER, "image", "inspect", "--format", "{{.Id}}", image], INSPECT_TIMEOUT
            )
        except (HarnessError, subprocess.SubprocessError, OSError):
            return None
        image_id = done.stdout.strip()
        if done.returncode != 0 or not image_id:
            return None
        return image_id

    def run(
        self, argv: list[str], timeout: float | None = None
    ) -> tuple[subprocess.CompletedProcess[str] | None, bool]:
        """Run ``docker run``. Returns the completed process, or ``None`` and
        ``True`` when it hit ``timeout``."""
        try:
            done = self._execute(argv, timeout)
        except subprocess.TimeoutExpired:
            return None, True
        return done, False

    def remove(self, name: str) -> None:
        """Force-remove a container that outlived its timeout. Best effort."""
        with contextlib.suppress(HarnessError, subprocess.SubprocessError, OSError):
            self._execute([DOCKER, "rm", "--force", name], INSPECT_TIMEOUT)
