# kg-pilot

A knowledge graph from 10 papers on permutation entropy, built without
LLMs, and a measured comparison of three extraction stacks. Read, in
order: `docs/PLAN.md` (decisions), `docs/STEPS.md` (every step and its
artifacts), `docs/ARCHITECTURE.md` (diagrams), `docs/PART_B.md` (the
human's workbook), `contract/README.md` (the file formats).

## The one rule

`contract/README.md` is the interface. Every component reads
`sentences.json` and writes `assertions.jsonl` in exactly that shape, through
`kgp_contract`. Change the contract only with both the runner and the
components in view, and bump `contract/VERSION`.

## Layout

| Path | Holds |
|---|---|
| `contract/` | The file formats and `kgp_contract`, the stdlib-only library that implements them |
| `src/kgp/` | The harness: runner, components, graph building. `kgp.evaluation` holds scoring |
| `stacks/<name>/` | Code mounted into job containers. Dependencies live in the image; code lives here |
| `images/<name>/` | Dockerfiles for the images we build |
| `docker-compose.yml` | The two services: GROBID and CoreNLP |
| `experiments/<name>.yaml` | One stack per file |
| `schema/` | `schema_v1.json` (labels) and `aliases.csv` (spelling variants) |
| `gold/` | Scope files and human markings. `gold/sheets/` is working data |
| `corpus/`, `standin/` | PDFs. `standin/` holds the two public test papers |
| `text/`, `cache/`, `out/` | Parsed papers, stage cache, experiment outputs |

## Commands

`make help` lists them. The usual ones:

```bash
make setup            # environment, images, model weights
make services-up      # GROBID and CoreNLP
make smoke            # stand-in papers through every stack
make run EXP=s1       # one experiment end to end (GPUS=1 for the 1070)
make test && make lint
```

## Conventions

- No generative LLM anywhere in a construction pipeline. Small encoders are
  fine.
- Code is mounted into job containers, never baked into an image. Only a
  dependency change rebuilds an image, and that bumps the image tag.
- A new stack is a new file in `experiments/`. A new schema is an edit to
  `schema/`.
- Never commit paper text or weights: `corpus/`, `standin/*.pdf`, `text/`,
  `gold/sheets/`, `out/`, `cache/` stay out of git.
- Gold marking and grading are human work. Never pre-fill them with a model.
- No sudo. The services publish on the ports in `.env` (defaults 8070 and
  9000). Stop them when no experiment is running.
- When something goes wrong, record it the same day in `docs/LESSONS.md`:
  what went wrong, impact, how it was caught, what changed. Append-only.
- Run `make test` and `make lint` before you call something done. Commit one
  verified component at a time, by explicit path.
