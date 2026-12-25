"""Small, readable subgraphs for eyeballing in Gephi (plan step C4 helper).

For each experiment: take the top ``--nodes`` canonical entities by support,
keep the labelled edges between them (raw OpenIE edges only when their support
is at least ``--min-support``), and write ``out/<exp>/graph_small.graphml``.

Usage:
    .venv/bin/python scripts/dev_graph_small.py --exp s1 [--nodes 200] [--min-support 5]
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter

import networkx as nx
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def graph_path(exp: str, root: str) -> str:
    return os.path.join(root, "out", exp, "graph_small.graphml")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", required=True)
    parser.add_argument("--nodes", type=int, default=200)
    parser.add_argument("--min-support", type=int, default=5, help="minimum n_rows for raw edges")
    parser.add_argument("--root", default=ROOT)
    args = parser.parse_args(argv)

    out_dir = os.path.join(args.root, "out", args.exp)
    entities = pd.read_parquet(os.path.join(out_dir, "entities.parquet"))
    triples = pd.read_parquet(os.path.join(out_dir, "triples.parquet"))

    if "display" not in entities:
        entities["display"] = entities["key"]
    if "n_rows" not in entities:
        entities["n_rows"] = 1
    if "paper_ids" not in entities:
        entities["paper_ids"] = ""
    entities = entities.sort_values("n_rows", ascending=False).head(args.nodes)
    selected = set(entities["key"])
    is_raw = triples["predicate"].astype(str).str.startswith("raw/")
    support = triples["n_rows"]
    if "n_rows" not in triples:
        triples["n_rows"] = 1
    if "paper_ids" not in triples:
        triples["paper_ids"] = ""
    if "raw_predicates" not in triples:
        triples["raw_predicates"] = triples["predicate"]
    keep = triples["subject_key"].isin(selected) & triples["object_key"].isin(selected)
    edges = triples[keep & (~is_raw | (support >= args.min_support))]

    graph = nx.MultiDiGraph(name=f"{args.exp}-small")
    for _, row in entities.iterrows():
        graph.add_node(
            row["key"],
            label=row["display"],
            type=row["type"],
            n_rows=int(row["n_rows"]),
            paper_ids="|".join(row["paper_ids"]),
        )
    for _, row in edges.iterrows():
        graph.add_edge(
            row["subject_key"],
            row["object_key"],
            key=f"{row['subject_key']}|{row['predicate']}|{row['object_key']}",
            label=row["predicate"],
            raw_predicates="|".join(row["raw_predicates"]),
            n_rows=int(row["n_rows"]),
            paper_ids="|".join(row["paper_ids"]),
        )

    os.makedirs(out_dir, exist_ok=True)
    target = graph_path(args.exp, args.root)
    nx.write_graphml(graph, target, prettyprint=True)
    degrees = sorted((d for _, d in graph.degree()), reverse=True)
    types = Counter(str(t) for t in entities["type"])
    print(
        f"{args.exp}: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges "
        f"-> {target} | top degrees {degrees[:5]} | types {dict(types)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
