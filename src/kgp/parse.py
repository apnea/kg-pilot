"""``kgp parse``: every PDF to ``text/<paper_id>.sentences.json`` through
GROBID (contract/README.md, sections 1 and 7).

The ``paper_id`` is ``slugify()`` of the PDF's file stem. A paper whose
file exists is skipped unless ``--force`` is given. GROBID's TEI is kept
next to the result as ``text/<paper_id>.tei.xml``, so a parse can be
inspected or redone without asking GROBID again.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import kgp_contract as kc

from kgp.errors import HarnessError, ServiceError
from kgp.paths import Repo
from kgp.services import GrobidClient
from kgp.tei import tei_to_document

DEFAULT_CORPORA = ("corpus", "standin")
TEI_SUFFIX = ".tei.xml"


def find_pdfs(repo: Repo, corpora: Sequence[str]) -> list[Path]:
    """Every PDF under the corpus directories, sorted by name. A directory
    that does not exist is skipped: ``corpus/`` is empty until the papers
    arrive."""
    pdfs: list[Path] = []
    for name in corpora:
        directory = repo.resolve(name)
        if directory.is_dir():
            pdfs.extend(
                path for path in sorted(directory.iterdir()) if path.suffix.lower() == ".pdf"
            )
    seen: dict[str, Path] = {}
    for pdf in pdfs:
        slug = kc.slugify(pdf.stem)
        if slug in seen:
            raise HarnessError(
                f"{repo.rel(pdf)} and {repo.rel(seen[slug])} both give the paper_id '{slug}'"
            )
        seen[slug] = pdf
    return pdfs


def parse_one(client: GrobidClient, pdf: Path, target: Path, version: str) -> dict[str, Any]:
    """One PDF through GROBID and the TEI adapter, written to ``target``.
    Returns what was written: the adapter's counts and the parser version."""
    xml = client.process_pdf(pdf)
    doc, stats = tei_to_document(xml, pdf.name, version)
    kc.write_sentences(doc, str(target))
    tei_path = target.with_name(target.name[: -len(".sentences.json")] + TEI_SUFFIX)
    tei_path.write_bytes(xml)
    stats["parser_version"] = doc["parser"]["version"]
    stats["in_scope"] = len(kc.scope_ids(doc))
    return stats


def parse_pdfs(
    repo: Repo,
    corpora: Sequence[str] | None = None,
    force: bool = False,
    timeout: float = 900.0,
    log: Callable[[str], None] = print,
) -> int:
    """Parse every PDF under ``corpora`` (default: ``corpus/`` and
    ``standin/``). Returns 1 when any paper failed."""
    repo.require()
    names = list(corpora or DEFAULT_CORPORA)
    pdfs = find_pdfs(repo, names)
    if not pdfs:
        raise HarnessError(f"no PDF under {', '.join(names)} below {repo.root}")
    client = GrobidClient(timeout=timeout)
    version = client.version()  # an unreachable service is not one paper's fault
    log(f"GROBID {version} at {client.base_url}: {len(pdfs)} PDF(s)")
    failed = 0
    for pdf in pdfs:
        paper_id = kc.slugify(pdf.stem)
        target = repo.sentences_path(paper_id)
        if target.is_file() and not force:
            log(f"  skip   {paper_id:24s} {repo.rel(target)} exists")
            continue
        started = time.perf_counter()
        try:
            stats = parse_one(client, pdf, target, version)
        except (ServiceError, HarnessError, OSError, kc.ContractError, ValueError) as error:
            failed += 1
            log(f"  FAIL   {paper_id:24s} {error}")
            continue
        seconds = time.perf_counter() - started
        prose = stats["by_kind"].get("prose", 0)
        log(
            f"  ok     {paper_id:24s} {stats['sentences']:4d} sentences, "
            f"{stats['in_scope']:4d} in scope, {prose:4d} prose, {seconds:6.1f} s, "
            f"parser {stats['parser_version']}"
        )
    done = len(pdfs) - failed
    log(f"parse: {done} of {len(pdfs)} paper(s) in {repo.rel(repo.path('text'))}, {failed} failed")
    return 1 if failed else 0
