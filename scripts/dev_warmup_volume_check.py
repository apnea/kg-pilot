#!/usr/bin/env python3
"""Check the warm-up handover of a cache volume on a scratch volume.

    .venv/bin/python scripts/dev_warmup_volume_check.py [--image python:3.8-slim]

A root warm-up leaves a root-owned tree in the image's cache volume. This
shows what a job as the host user can do with it, and what the handover in
``kgp.warmup.prepare_volume`` changes. It runs with an image that is already
on the host and a scratch volume, which is removed at the end:

1. as root: a tree the way ``huggingface_hub`` leaves one (directories 755,
   files 644, a tree listing 0600, the root 1777 as in ``kgp/gliner``);
2. as the host user: read a file, then try to write into the tree;
3. the handover: ``prepare_volume``, which runs as root;
4. as the host user: write into the same tree, and list the owners.

Prints one PASS or FAIL line per step and exits 0 only when every step passes.
It does not touch ``kgp_hf_cache`` and never pulls, builds or removes an image.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kgp.docker import DOCKER, Docker, host_user
from kgp.warmup import prepare_volume

VOLUME = "kgp_a6_warmup_check"
MOUNT = f"{VOLUME}:/data"

ROOT_WRITES = """import os, tempfile
for d in ("hub/models--x/blobs", "hub/models--x/trees", "hub/.locks/models--x"):
    os.makedirs("/data/" + d)  # umask 022: directories 755, as a root warm-up leaves them
for name in ("config.json", "weights.bin"):
    with open("/data/hub/models--x/blobs/" + name, "w") as f:
        f.write("x" * 16)
fd, tmp = tempfile.mkstemp(dir="/data/hub/models--x/trees", suffix=".json")  # mode 0600
os.close(fd)
os.rename(tmp, "/data/hub/models--x/trees/rev.json")
os.chmod("/data", 0o1777)  # what kgp/gliner does to /hf_cache
"""

AS_USER = """import os, sys
mode = sys.argv[1]
blob = "/data/hub/models--x/blobs/config.json"
tree = "/data/hub/models--x/trees/rev.json"
with open(blob) as f:
    print("read blobs/config.json: ok,", len(f.read()), "bytes")
try:
    with open(tree) as f:
        f.read()
    print("read trees/rev.json: ok")
except OSError as error:
    print("read trees/rev.json:", type(error).__name__)
target = "/data/hub/models--x/blobs/new-weights.bin"
try:
    with open(target, "w") as f:
        f.write("written as uid %d" % os.getuid())
    print("write into the root-made tree: ok")
except OSError as error:
    print("write into the root-made tree:", type(error).__name__)
if mode == "owners":
    for root, dirs, files in os.walk("/data"):
        for path in [root] + [os.path.join(root, n) for n in files]:
            info = os.lstat(path)
            mode = oct(info.st_mode & 0o7777)
            where = os.path.relpath(path, "/data")
            print("  %d:%d %s %s" % (info.st_uid, info.st_gid, mode, where))
"""


def run(user: str | None, script: str, *args: str) -> subprocess.CompletedProcess[str]:
    argv = [DOCKER, "run", "--rm", "--network", "none"]
    if user:
        argv += ["--user", user]
    argv += ["-v", MOUNT, IMAGE, "python", "-I", "-c", script, *args]
    return subprocess.run(argv, capture_output=True, text=True, check=False)


def step(name: str, ok: bool, output: str) -> bool:
    print(f"{'PASS' if ok else 'FAIL'} {name}")
    for line in output.strip().splitlines():
        print("      " + line)
    return ok


def main(argv: list[str] | None = None) -> int:
    global IMAGE
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image", default="python:3.8-slim", help="an image already on this host")
    args = parser.parse_args(argv)
    IMAGE = args.image
    user = host_user()
    results: list[bool] = []
    subprocess.run([DOCKER, "volume", "create", VOLUME], capture_output=True, check=True)
    try:
        done = run(None, ROOT_WRITES)
        results.append(
            step(
                "1 root wrote a tree into the scratch volume",
                done.returncode == 0,
                done.stdout + done.stderr,
            )
        )

        done = run(user, AS_USER, "probe")
        out = done.stdout + done.stderr
        results.append(
            step(
                "2 the host user reads it but cannot write into it",
                done.returncode == 0
                and "read blobs/config.json: ok" in out
                and "read trees/rev.json: PermissionError" in out
                and "write into the root-made tree: PermissionError" in out,
                out,
            )
        )

        record = prepare_volume(Docker(), IMAGE, MOUNT, user, timeout=120.0)
        results.append(
            step(
                f"3 the handover gave {record.rows} entries to {user}",
                record.status == "ok",
                f"{record.status} {record.outcome or ''} in {record.seconds:.1f} s\n"
                f"{record.stderr_tail}",
            )
        )

        done = run(user, AS_USER, "owners")
        out = done.stdout + done.stderr
        uid, gid = user.split(":")
        results.append(
            step(
                "4 the host user writes into the same tree, and owns it",
                done.returncode == 0
                and "write into the root-made tree: ok" in out
                and "read trees/rev.json: ok" in out
                and f"{uid}:{gid} 0o600 hub/models--x/trees/rev.json" in out  # 0600, its owner's
                and f"{uid}:{gid} 0o755 hub" in out
                and "0:0 " not in out,  # nothing is root's any more
                out,
            )
        )
    finally:
        removed = subprocess.run([DOCKER, "volume", "rm", VOLUME], capture_output=True, text=True)
    results.append(
        step(f"5 scratch volume {VOLUME} removed", removed.returncode == 0, removed.stderr)
    )
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
