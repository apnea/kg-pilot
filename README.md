# kg-pilot

Can a useful knowledge graph be built from scientific papers without
spending a single LLM token, on one GTX 1070? This repository answers it by
building the graph three ways and measuring the result.

- **Input:** 10 papers on permutation entropy and ordinal patterns in
  time-series forecasting.
- **Three stacks**, one harness: GLiNER (modern encoders), Stanford OpenIE
  (rule-based triples) and DyGIE++ (a trained scientific relation model).
- **Yardstick:** two papers marked by hand, plus a graded sample of each
  stack's facts.

Start with `AGENTS.md` for the layout and commands. The file formats every
component speaks are specified in `contract/README.md`.

## Status

Part A of the plan, set-up, is complete (2026-12-24). Both stand-in papers
have been run through all three stacks, on CPU and on the GPU. Part B needs
you (see `docs/PART_B.md`); Part C runs on the real corpus afterwards.

| Step | State |
|---|---|
| A0–A1 Repository, contract | done |
| A2 Verification note | done |
| A3–A7 Images, services, harness, scoring | done |
| A8 Smoke test on two public papers | done |
| A9 Schema and marking guide | done |
| A10 GPU check | done |
| B1–B4 Your touches | pending |
| C1–C7 Real corpus, bench, scores, write-up | pending |

Step detail with every artifact path: `docs/STEPS.md`.

## Quick start

```bash
make setup        # Python 3.12 environment, Docker images, model weights
make services-up  # GROBID and CoreNLP
make smoke        # two public papers through every stack
```

Reproduction steps for the experiment itself are added when results exist.
