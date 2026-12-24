"""Download every weight the GLiNER-stack scripts need, once, into the cache.

Run inside ``kgp/gliner`` with network access and the cache volume mounted::

    docker run --rm -v kgp_hf_cache:/hf_cache -v "$PWD/stacks/gliner:/work:ro,z" \\
        kgp/gliner:0.1.0 python /work/warmup.py

What it fetches, all into ``HF_HOME`` (``/hf_cache`` in the image):

- every GLiNER model it is given (default: the ids that ``ner.py`` and
  ``rel.py`` load by default): the complete repository snapshot, plus whatever
  the loader reads from the backbone's own repository (tokenizer, config);
- nothing for coreferee and the spaCy model: their weights ship inside the
  image's site-packages, so they are only loaded and run once to prove it.

Each model is then loaded again the way a job loads it, ``local_files_only``
and on the CPU, so a second run with ``--network none`` cannot fail on a
missing file. Exit code 0 means every weight is in place.
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from common import (
    DEFAULT_NER_MODEL,
    DEFAULT_REL_MODEL,
    DEFAULT_SPACY_MODEL,
    PINNED_REVISIONS,
    fail,
    log,
)

PROBE_TEXT = (
    "Katherine Johnson calculated trajectories for NASA. "
    "She worked at Langley Research Center, which the agency ran."
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fill the Hugging Face cache for the GLiNER stack."
    )
    parser.add_argument(
        "--ner-model", default=DEFAULT_NER_MODEL, help="NER model to fetch"
    )
    parser.add_argument(
        "--rel-model", default=DEFAULT_REL_MODEL, help="RelEx model to fetch"
    )
    parser.add_argument(
        "--extra-model",
        action="append",
        default=[],
        metavar="ID",
        help="any other GLiNER model to fetch; repeatable",
    )
    parser.add_argument(
        "--spacy-model", default=DEFAULT_SPACY_MODEL, help="spaCy model to check"
    )
    return parser


def fetch(repo_id: str) -> None:
    """Complete repository snapshot at the pinned revision, when there is one."""
    from huggingface_hub import snapshot_download

    revision = PINNED_REVISIONS.get(repo_id)
    started = time.perf_counter()
    path = snapshot_download(repo_id, revision=revision)
    size = sum(
        os.path.getsize(os.path.join(root, name))
        for root, _, files in os.walk(path)
        for name in files
    )
    log(
        f"fetched {repo_id}@{revision or 'main'}: {size / 2**20:.0f} MiB in {time.perf_counter() - started:.0f}s"
    )


def probe(model: Any, repo_id: str) -> None:
    """Run one sentence through a loaded model and print what comes back."""
    if callable(getattr(model, "predict_relations", None)):
        found, relations = model.predict_relations(
            PROBE_TEXT, ["person", "organization"], ["works for"]
        )
        log(f"  {repo_id}: {type(model).__name__} (joint entity-relation model)")
        log(f"    entities: {[(e['text'], e['label']) for e in found]}")
        log(
            f"    relations: {[(r['head']['text'], r['relation'], r['tail']['text']) for r in relations]}"
        )
    else:
        found = model.predict_entities(PROBE_TEXT, ["person", "organization"])
        log(f"  {repo_id}: {type(model).__name__}")
        log(f"    entities: {[(e['text'], e['label']) for e in found]}")


def load(repo_id: str, local_only: bool) -> Any:
    from gliner import GLiNER

    started = time.perf_counter()
    model = GLiNER.from_pretrained(
        repo_id,
        revision=PINNED_REVISIONS.get(repo_id),
        map_location="cpu",
        local_files_only=local_only,
    )
    log(
        f"  loaded {'offline' if local_only else 'online'} in {time.perf_counter() - started:.1f}s"
    )
    return model


def check_model(repo_id: str) -> None:
    """Load online once, which pulls in whatever the loader reads from the
    backbone's repository too, then load offline the way a job does."""
    import torch
    from gliner import GLiNER  # noqa: F401 - the import itself must work

    log(f"checking {repo_id} (torch {torch.__version__})")
    model = load(repo_id, local_only=False)
    probe(model, repo_id)
    del model
    gc.collect()
    model = load(repo_id, local_only=True)
    probe(model, repo_id)
    del model
    gc.collect()


def check_spacy(spacy_model: str) -> None:
    import spacy

    nlp = spacy.load(spacy_model)
    nlp.add_pipe("coreferee")
    doc = nlp("Albert Einstein worked in Princeton. He liked the town.")
    chains = doc._.coref_chains
    log(
        f"checked spaCy {spacy.__version__} + {spacy_model} + coreferee: {len(chains)} chain(s)"
    )
    log(f"  chains: {chains.pretty_representation}")
    if not len(chains):
        fail("coreferee linked nothing in its probe text; check the image")


def directory_size(path: str) -> int:
    """Bytes on disk below ``path``; symlinks (the hub's snapshots are full of
    them) are counted once, as the files they point to already are."""
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            full = os.path.join(root, name)
            if not os.path.islink(full):
                total += os.path.getsize(full)
    return total


def main(argv: list[str] | None = None) -> None:
    # The Xet chunk downloader stalled on a slow link (1.2 GB fetched, 67 MB
    # reconstructed in four minutes); the plain CDN path did not.
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    args = build_parser().parse_args(argv)
    home = os.environ.get("HF_HOME")
    if not home:
        fail("HF_HOME is not set; use the kgp/gliner image")
    if not os.path.ismount(home):
        log(
            f"warning: {home} is not a mount point; the weights will be lost when this container exits"
        )
    elif not os.access(home, os.W_OK):
        fail(f"{home} is not writable for user {os.getuid()}:{os.getgid()}")
    os.environ.pop("HF_HUB_OFFLINE", None)

    models = []
    for repo_id in [args.ner_model, args.rel_model, *args.extra_model]:
        if repo_id not in models:
            models.append(repo_id)
    log(f"warming {len(models)} GLiNER model(s) into {home}")
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, len(models))) as pool:
        deque(
            pool.map(fetch, models), maxlen=0
        )  # fetch logs; an exception surfaces here
    log(f"downloads took {time.perf_counter() - started:.0f}s")
    started = time.perf_counter()
    check_spacy(args.spacy_model)
    for repo_id in models:
        check_model(repo_id)
    size = directory_size(home)
    log(
        f"warm-up complete: {len(models)} GLiNER model(s), {size / 2**30:.2f} GiB in {home}, "
        f"{time.perf_counter() - started:.0f}s for the checks"
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
