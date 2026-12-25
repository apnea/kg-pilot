# kg-pilot

Can a useful knowledge graph be built from scientific papers without
spending a single LLM token in the construction pipeline, on one GTX 1070?
This repository answers it by building the graph three ways and measuring
the result.

- **Input:** 10 papers on permutation entropy and ordinal patterns in
  time-series forecasting.
- **Three stacks**, one harness: GLiNER + RelEx (modern encoders), Stanford
  OpenIE (rule-based triples) and DyGIE++ (a trained scientific relation
  model).
- **Yardstick:** two gold papers marked against an LLM-drafted,
  human-corrected annotation sheet, plus a graded sample of each stack's
  facts. The construction pipeline itself is LLM-free.

## Documentation

| Document | Contents |
|---|---|
| [`docs/PLAN.md`](docs/PLAN.md) | the fixed decisions: scope, schema, yardstick, risks |
| [`docs/STEPS.md`](docs/STEPS.md) | every step A0-C7, with artifacts and commit references |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | diagrams: pipeline, the three stacks, packaging, contract, evaluation |
| [`docs/FINDINGS.md`](docs/FINDINGS.md) | the experiment's results, the methods' shortcomings, and the layered future-work plan |
| [`docs/PART_B.md`](docs/PART_B.md) | the human's workbook: correcting sheets and grading the sample |
| [`docs/LESSONS.md`](docs/LESSONS.md) | the deficiency log, L001-L017, append-only |
| [`contract/README.md`](contract/README.md) | the file formats every component speaks |
| [`schema/guidelines.md`](schema/guidelines.md) | the marking guide (rules, types, relations, worked examples) |
| [`schema/scierc.json`](schema/scierc.json) | the annotation schema: five SciERC types, six relations |

Also: [`AGENTS.md`](AGENTS.md) for the layout and commands, and
`docs/part-b/mark-sheet-template.csv` for the sheet's shape.

## Status (2026-12-25, branch `scierc-schema`)

- Part A (set-up), the SciERC schema swap and the stoplist cleanup: done.
- The bench ran on all ten papers, twice per stack, second run counting:
  no stage failures, peak VRAM 4.5 GiB. Numbers in
  `docs/FINDINGS.md` and `out/<exp>/run_report.json`.
- Scores are computed against the **LLM-drafted, uncorrected** gold sheets:
  strict relation F1 0.011 (s1), 0.000 (s2), 0.026 (s3) - provisional
  until the human correction pass.
- B3 (correct gold A and B) and B4 (grade the sampled facts): pending.
- C5-C7 (re-score after correction, decision, write-up): pending.
- The v1 schema option is preserved on `master` (tag
  `pre-scierc-schema-swap`).

## Interactive graphs

```bash
xdg-open out/s1/graph.html   # also s2, s3
```

Each page is self-contained: click a node to see its type, support count
and supporting sentences; search entities; hide the raw OpenIE edges.
`out/<exp>/graph_small.graphml` opens the filtered 200-node views in Gephi;
`graph.ttl` is the RDF form.

## Quick start

```bash
make setup        # Python 3.12 environment, Docker images, model weights
make services-up  # GROBID and CoreNLP
make smoke        # two public papers through every stack
make run EXP=s1   # one stack over the parsed corpus (GPUS=1 for the 1070)
make graph EXP=s1
make score EXP=s1
```

Full reproduction detail: `docs/STEPS.md`.
