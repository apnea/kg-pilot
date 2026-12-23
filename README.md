# kg-pilot

Can a useful knowledge graph be built from scientific papers without
spending a single LLM token, on one GTX 1070? This repository answers it by
building the graph three ways and measuring the result.

- **Input:** 10 papers on permutation entropy and ordinal patterns in
  time-series forecasting.
- **Three stacks**, one harness: GLiNER (modern encoders), Stanford OpenIE
  (rule-based triples) and DyGIE++ (a trained scientific relation model).
- **Yardstick:** two papers marked by hand, plus a graded list of every fact
  the stacks found.

Start with `AGENTS.md` for the layout and commands. The file formats every
component speaks are specified in `contract/README.md`.

## Status

Part A of the plan, set-up, is in progress. Nothing has been run on real
papers yet.

| Step | State |
|---|---|
| A0–A1 Repository and contract | done |
| A2–A7 Images, harness, scoring | in progress |
| A8–A9 Smoke test, schema | not started |

## Quick start

```bash
make setup        # Python 3.12 environment, Docker images, model weights
make services-up  # GROBID and CoreNLP
make smoke        # two public papers through every stack
```

Reproduction steps for the experiment itself are added when results exist.
