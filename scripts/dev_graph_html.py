"""Interactive HTML explorer for one experiment's graph (plan step C4 helper).

Reads ``out/<exp>/entities.parquet`` and ``out/<exp>/triples.parquet`` and
writes a single self-contained ``out/<exp>/graph.html``: no server, no
external dependencies, opens in any browser. Node positions are computed
offline with networkx's spring layout and embedded as coordinates, so the
page only draws and handles clicks.

Click a node: a side panel shows its type, support, papers, and every edge
touching it with the supporting sentence. Search dims non-matching nodes.
Raw edges (OpenIE phrases) can be hidden with a checkbox.

Usage:
    .venv/bin/python scripts/dev_graph_html.py --exp s1
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

import networkx as nx
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TYPE_COLORS = {
    "Task": "#4e79a7",
    "Method": "#f28e2b",
    "Metric": "#59a14f",
    "Material": "#e15759",
    "OtherScientificTerm": "#b07aa1",
    "": "#999999",
}

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>__TITLE__</title>
<style>
  html, body { margin: 0; height: 100%; overflow: hidden;
               font-family: system-ui, sans-serif; }
  #bar { position: absolute; top: 0; left: 0; right: 0; height: 42px;
         background: #222; color: #eee; display: flex; align-items: center;
         gap: 14px; padding: 0 12px; font-size: 13px; }
  #bar input[type=text] { flex: 0 0 260px; padding: 4px 8px; }
  #bar label { white-space: nowrap; }
  #stats { margin-left: auto; color: #9ab; }
  canvas { position: absolute; top: 42px; left: 0; }
  #panel { position: absolute; top: 42px; right: 0; width: 380px; bottom: 0;
           background: #f4f4f4; border-left: 1px solid #bbb; padding: 12px;
           font-size: 13px; overflow-y: auto; display: none; }
  #panel h3 { margin: 4px 0; }
  #panel .row { margin: 6px 0; }
  #panel .sent { background: #fff; border-left: 3px solid #b07aa1;
                 padding: 4px 8px; margin: 4px 0; font-style: italic; }
  #panel table { border-collapse: collapse; width: 100%; }
  #panel td { padding: 2px 4px; vertical-align: top; }
  #panel tr:hover { background: #e8e8f4; }
</style>
</head>
<body>
<div id="bar">
  <b>__TITLE__</b>
  <input type="text" id="search" placeholder="search entities...">
  <label><input type="checkbox" id="hideraw"> hide raw edges</label>
  <label><input type="checkbox" id="labels"> labels</label>
  <button id="reset">reset view</button>
  <span id="stats"></span>
</div>
<canvas id="view"></canvas>
<div id="panel"></div>
<script type="application/json" id="data">__DATA__</script>
<script>
"use strict";
const DATA = JSON.parse(document.getElementById("data").textContent);
const TYPES = DATA.types, NODES = DATA.nodes, EDGES = DATA.edges;
const canvas = document.getElementById("view");
const ctx = canvas.getContext("2d");
const panel = document.getElementById("panel");
const byKey = new Map(NODES.map(n => [n.key, n]));
const colorOf = t => TYPES[t] || "#999";
const isRaw = e => e.pred.startsWith("raw/");

let view = { x: 0, y: 0, k: 1 };
let selected = null;
let query = "";
let hideRaw = false;
let showLabels = false;

function resize() { canvas.width = innerWidth; canvas.height = innerHeight - 42; }
addEventListener("resize", () => { resize(); draw(); }); resize();

function w2s(x, y) { return [x * view.k + view.x, y * view.k + view.y]; }
function s2w(x, y) { return [(x - view.x) / view.k, (y - view.y) / view.k]; }

function resetView() {
  let minX = 0, minY = 0, maxX = 1, maxY = 1;
  if (NODES.length) {
    minX = Math.min(...NODES.map(n => n.x)); maxX = Math.max(...NODES.map(n => n.x));
    minY = Math.min(...NODES.map(n => n.y)); maxY = Math.max(...NODES.map(n => n.y));
  }
  view.k = Math.min(canvas.width / (maxX - minX + 1),
                    canvas.height / (maxY - minY + 1)) * 0.9;
  view.x = (canvas.width - (maxX + minX) * view.k) / 2;
  view.y = (canvas.height - (maxY + minY) * view.k) / 2;
  selected = null; panel.style.display = "none"; draw();
}

const nodeColor = n => TYPES[n.type] || "#999";
const matches = n => !query || n.label.toLowerCase().includes(query);
const isDim = n => (query && !matches(n))
  || (selected && selected.kind === "node" && selected.id !== n.key);

function draw() {
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.lineWidth = 1 / view.k;
  for (const e of EDGES) {
    if (hideRaw && isRaw(e)) continue;
    const a = byKey.get(e.s), b = byKey.get(e.o);
    if (!a || !b) continue;
    const hot = selected && ((selected.kind === "node"
      && (e.s === selected.id || e.o === selected.id))
      || (selected.kind === "edge" && e.id === selected.id));
    ctx.strokeStyle = hot ? "#e07b00" : (isRaw(e) ? "#ddd" : "#9ab");
    ctx.globalAlpha = hot ? 1 : (isDim(a) || isDim(b) ? 0.15 : 0.55);
    const [ax, ay] = w2s(a.x, a.y), [bx, by] = w2s(b.x, b.y);
    ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
    ctx.globalAlpha = 1;
  }
  const base = 4 + 18 / Math.sqrt(NODES.length);
  for (const n of NODES) {
    const [sx, sy] = w2s(n.x, n.y);
    const r = base * (1 + Math.sqrt(n.n) / 6)
      * (selected && selected.kind === "node" && selected.id === n.key ? 1.4 : 1);
    ctx.globalAlpha = isDim(n) ? 0.15 : 1;
    ctx.fillStyle = nodeColor(n);
    ctx.beginPath(); ctx.arc(sx, sy, r, 0, 6.2832); ctx.fill();
    ctx.strokeStyle = (selected && selected.kind === "node"
                       && selected.id === n.key) ? "#e07b00" : "#333";
    ctx.stroke();
    if (showLabels || n.n >= DATA.labelCut) {
      ctx.fillStyle = "#222"; ctx.font = "11px system-ui";
      ctx.fillText(n.label, sx + r + 2, sy + 4);
    }
    ctx.globalAlpha = 1;
  }
  document.getElementById("stats").textContent =
    NODES.length + " nodes, " + EDGES.length + " edges ("
    + EDGES.filter(isRaw).length + " raw)";
}

function hit(x, y) {
  let best = null, bestD = 14 / view.k;
  for (const n of NODES) {
    const [sx, sy] = w2s(n.x, n.y);
    const d = Math.hypot(sx - x, sy - y);
    if (d < bestD) { best = n; bestD = d; }
  }
  return best;
}

function esc(v) {
  return String(v ?? "").replace(/[&<>"]/g,
    ch => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[ch]));
}

function edgesOf(key) {
  return EDGES.filter(e => e.s === key || e.o === key);
}

function showNode(n) {
  selected = {kind: "node", id: n.key};
  const rows = edgesOf(n.key).map(e => {
    const other = e.s === n.key ? e.o : e.s;
    return "<tr><td>" + esc(e.pred) + "</td><td>" + esc(other)
      + "</td><td>" + esc(e.papers) + "</td></tr>"
      + "<tr><td colspan=3><div class='sent'>" + esc(e.text) + "</div></td></tr>";
  }).join("");
  panel.innerHTML = "<h3>" + esc(n.label) + "</h3>"
    + "<div class='row'>type: <b>" + esc(n.type || "(untyped)") + "</b></div>"
    + "<div class='row'>support: <b>" + n.n + "</b>; papers: "
    + esc(n.papers) + "</div>"
    + "<div class='row'>" + rows.length + " edge(s):</div>"
    + "<table>" + rows + "</table>";
  panel.style.display = "block"; draw();
}

function showEdge(e) {
  selected = {kind: "edge", id: e.id};
  panel.innerHTML = "<h3>" + esc(e.pred) + "</h3>"
    + "<div class='row'>" + esc(e.s) + " &#8594; " + esc(e.o) + "</div>"
    + "<div class='row'>support: <b>" + e.n + "</b>; papers: "
    + esc(e.papers) + "</div>"
    + "<div class='sent'>" + esc(e.text) + "</div>";
  panel.style.display = "block"; draw();
}

let drag = null;
canvas.addEventListener("mousedown", ev => {
  const r = canvas.getBoundingClientRect();
  const n = hit(ev.clientX - r.left, ev.clientY - r.top);
  drag = n ? {kind: "node", n, lx: ev.clientX, ly: ev.clientY}
           : {kind: "pan", lx: ev.clientX, ly: ev.clientY};
});
canvas.addEventListener("mousemove", ev => {
  if (!drag) return;
  const dx = ev.clientX - drag.lx, dy = ev.clientY - drag.ly;
  if (drag.kind === "pan") { view.x += dx; view.y += dy; }
  else { drag.n.x += dx / view.k; drag.n.y += dy / view.k; }
  drag.lx = ev.clientX; drag.ly = ev.clientY; draw();
});
addEventListener("mouseup", () => {
  if (drag && drag.kind === "node") showNode(drag.n);
  drag = null;
});
canvas.addEventListener("click", ev => {
  const r = canvas.getBoundingClientRect();
  const n = hit(ev.clientX - r.left, ev.clientY - r.top);
  if (n) showNode(n);
  else { selected = null; panel.style.display = "none"; draw(); }
});
canvas.addEventListener("wheel", ev => {
  ev.preventDefault();
  const r = canvas.getBoundingClientRect();
  const f = ev.deltaY < 0 ? 1.15 : 1 / 1.15;
  const [wx, wy] = s2w(ev.clientX - r.left, ev.clientY - r.top);
  view.k *= f;
  view.x = ev.clientX - r.left - wx * view.k;
  view.y = ev.clientY - r.top - wy * view.k;
  draw();
}, {passive: false});

document.getElementById("search").addEventListener("input", ev => {
  query = ev.target.value.toLowerCase(); draw();
});
document.getElementById("hideraw").addEventListener("change", ev => {
  hideRaw = ev.target.checked; draw();
});
document.getElementById("labels").addEventListener("change", ev => {
  showLabels = ev.target.checked; draw();
});
document.getElementById("reset").addEventListener("click", resetView);

resize(); draw();
</script>
</body>
</html>
"""


def build(exp: str, root: str, top_labels: int) -> str:
    out_dir = os.path.join(root, "out", exp)
    entities = pd.read_parquet(os.path.join(out_dir, "entities.parquet"))
    triples = pd.read_parquet(os.path.join(out_dir, "triples.parquet"))

    if "display" not in entities:
        entities["display"] = entities["key"]
    if "n_rows" not in entities:
        entities["n_rows"] = 1
    if "paper_ids" not in entities:
        entities["paper_ids"] = ""
    if "sentence_text" not in triples:
        triples["sentence_text"] = ""
    if "n_rows" not in triples:
        triples["n_rows"] = 1
    if "paper_ids" not in triples:
        triples["paper_ids"] = ""

    graph = nx.MultiDiGraph()
    for _, row in entities.iterrows():
        graph.add_node(row["key"], n=int(row["n_rows"]))
    for _, row in triples.iterrows():
        graph.add_edge(row["subject_key"], row["object_key"], weight=int(row["n_rows"]))
    pos = nx.spring_layout(graph, weight="weight", iterations=40, seed=20261224)

    label_cut = 0
    if len(entities):
        counts = sorted((int(n) for n in entities["n_rows"]), reverse=True)
        label_cut = counts[min(len(counts), top_labels) - 1]

    nodes = [
        {
            "key": str(row["key"]),
            "label": str(row["display"]),
            "type": str(row["type"]),
            "n": int(row["n_rows"]),
            "papers": str(row["paper_ids"]),
            "x": round(float(pos[str(row["key"])][0]), 2),
            "y": round(float(pos[str(row["key"])][1]), 2),
        }
        for _, row in entities.iterrows()
    ]
    edges = [
        {
            "id": str(index),
            "s": str(row["subject_key"]),
            "o": str(row["object_key"]),
            "pred": str(row["predicate"]),
            "n": int(row["n_rows"]),
            "text": str(row["sentence_text"]),
            "papers": str(row["paper_ids"]),
        }
        for index, (_, row) in enumerate(triples.iterrows())
    ]

    counts = Counter(str(t) for t in entities["type"])
    data = {
        "experiment": exp,
        "types": dict(TYPE_COLORS),
        "labelCut": label_cut,
        "nodes": nodes,
        "edges": edges,
    }
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    title = f"kg-pilot: {exp} - {len(nodes)} entities, {len(edges)} claims"
    page = HTML.replace("__TITLE__", title).replace("__DATA__", payload)
    target = os.path.join(out_dir, "graph.html")
    with open(target, "w", encoding="utf-8") as handle:
        handle.write(page)
    return target


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", required=True)
    parser.add_argument("--root", default=ROOT)
    parser.add_argument("--top-labels", type=int, default=40)
    args = parser.parse_args(argv)
    target = build(args.exp, args.root, args.top_labels)
    print(f"{args.exp}: wrote {target} ({os.path.getsize(target) / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
