#!/usr/bin/env python3
"""Run the TEI adapter on one GROBID sample and print what it made of it.

    .venv/bin/python scripts/dev_parse_tei.py FILE.tei.xml [--papers-out DIR]
        [--show dropped|prose|abstract|other|caption|heading|reference|all]

A developer aid for tuning ``kgp.tei`` against real GROBID output. The sample
is paper text: it stays out of git, and this script writes nothing into the
repository unless ``--papers-out`` names a directory.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import kgp_contract as kc

from kgp.tei import tei_to_document


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tei", type=Path)
    parser.add_argument("--papers-out", type=Path, default=None)
    parser.add_argument("--show", default="dropped")
    parser.add_argument("--limit", type=int, default=80)
    args = parser.parse_args(argv)

    doc, stats = tei_to_document(args.tei.read_bytes(), args.tei.name, "0.9.1", record_dropped=True)
    dropped = stats.pop("dropped", [])
    scope = set(kc.scope_ids(doc))
    names = {section["section_id"]: section["name"] for section in doc["sections"]}
    print(json.dumps(stats, indent=1, ensure_ascii=False))
    print("in scope:", len(scope), "| parser:", doc["parser"]["version"], "| meta:", doc["meta"])
    print("sections:", [(s["section_id"], s["name"], s["number"]) for s in doc["sections"]])

    if args.show == "dropped":
        for reason, kind, text in dropped[: args.limit]:
            print(f"DROP {reason:10s} {kind:9s} {text[:150]}")
    elif args.show != "none":
        shown = 0
        for sentence in doc["sentences"]:
            if args.show not in ("all", sentence["kind"]):
                continue
            mark = "*" if sentence["sent_id"] in scope else " "
            section = names.get(sentence["section_id"], "-")
            print(
                f"{mark} {sentence['sent_id']:22s} {sentence['kind']:9s} "
                f"{section[:22]:22s} {sentence['text'][:150]}"
            )
            shown += 1
            if shown >= args.limit:
                break
    if args.papers_out:
        kc.write_sentences(doc, args.papers_out / f"{doc['paper_id']}.sentences.json")
        print("wrote", args.papers_out / f"{doc['paper_id']}.sentences.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
