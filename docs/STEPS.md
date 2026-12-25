# Steps A0–C7: what each step does and what it produces

Companion to `docs/PLAN.md` (the decisions) and `docs/ARCHITECTURE.md` (the
diagrams). Status as of 2026-12-24: **Part A complete.** Parts B and C are
pending and their sections say what *will* be produced.

Every path is relative to the repository root unless it starts with `/home`
or `~/`. Paths marked *gitignored* exist on disk only.

---

## Part A — set up once (done)

### A0. Repository scaffold

- **Goal:** a place for everything, with the rules written down before any
  code.
- **Done:** 2026-12-24, commit `856649f` (with A1). About two hours.
- **Artifacts:**
  - the git repository itself, branch `master`;
  - `Makefile` — every command of the project (`make help` lists them);
  - `AGENTS.md` — layout, commands, conventions (contract is the interface,
    code is mounted not baked, no LLMs, no sudo, paper text stays out of git);
  - `README.md` — what the project is, quick start;
  - `.gitignore` — `corpus/`, `standin/*.pdf`, `text/`, `cache/`, `out/`,
    `gold/sheets/`, model weights, `.venv`, `.env`;
  - `.python-version` (3.12), `.env.example` (service ports);
  - the directory layout: `contract/ src/kgp/ stacks/ images/ services/
    experiments/ schema/ docs/ corpus/ standin/ text/ cache/ out/ gold/`.

### A1. The contract

- **Goal:** one specification and one library for the two file formats every
  component speaks, so nothing downstream is edited to match a component.
- **Done:** 2026-12-24, commits `856649f`, `8e82f96` (in-scope rule, 1.1.0),
  `14f691a` (alias-chain fix, 1.1.1), `dd70fd9` (background sections kept,
  1.2.0).
- **Artifacts:**
  - `contract/README.md` — the normative text: `sentences.json`,
    `assertions.jsonl`, `schema.json`, `aliases.csv`, experiment files, job
    container layout, services, cache rule, stored forms, gold files;
  - `contract/VERSION` — 1.2.0;
  - `contract/kgp_contract/` — the library, stdlib only, imports on Python
    3.7, 3.8 and 3.12: `sentences.py`, `assertions.py`, `canon.py`,
    `schema.py`, `scope.py`, `cli.py`;
  - `contract/tests/` — 36 tests plus fixtures (`standin_00.sentences.json`,
    `standin_00.assertions.jsonl`, `schema_min.json`, `aliases.csv`): a
    synthetic paper and a valid example of all three row kinds.

### A2. Verification research

- **Goal:** versions, APIs, model ids and pins, checked against each
  project's own sources, before anything is installed.
- **Done:** 2026-12-24, commit `960e81a` in `~/src/research`.
- **Artifacts:**
  - `~/src/research/notes/2026-12-24-kg-pilot-component-verification.md` —
    go/no-go per component with citations and access dates. Six load-bearing
    facts were spot-checked independently (GROBID Docker Hub tags, gliner
    0.2.30, torch 2.14.1+cu126, AllenNLP 1.1.0 pins, RelEx parameter count,
    `nlp.stanford.edu` unreachable from this host).
- **Headlines:** GROBID 0.9.1; CoreNLP 4.6.0; RelEx ships inside gliner, not
  as a package; DyGIE++ pins torch 1.6 and transformers 3.0; torch 2.14.1 is
  the last CUDA 12 build.

### A3. The service containers

- **Goal:** GROBID (PDF to TEI) and CoreNLP (OpenIE triples) as long-lived
  containers that answer real requests.
- **Done:** 2026-12-24, commit `3ae9e00`. Build 144 s cold, 26 s cached.
- **Artifacts:**
  - `docker-compose.yml` — project `kgpilot`; both services publish on
    `127.0.0.1` only (neither server has authentication); health checks;
    GROBID heap pinned at `-Xmx8g`;
  - `images/corenlp/Dockerfile` + `images/corenlp/checksums.txt` — 18 Maven
    Central jars, each pinned by sha256; base image pinned by digest;
  - `services/check_services.py` — the acceptance script: real PDF in, TEI
    out; real sentences in, OpenIE triples out; PASS/FAIL and exit code;
  - `services/README.md` — endpoints, working `curl` examples, measured
    latencies, licences, and the facts a client must know;
  - running containers `kgpilot-grobid` and `kgpilot-corenlp`.
- **Measured facts:** GROBID needs `segmentSentences=1` for sentence
  elements; 15-page PDF in 1.6 s warm. CoreNLP OpenIE spans are token
  positions inside the sentence; character offsets come from the token list
  and count UTF-16 code units; the triple gloss is not the surface text; no
  confidence in JSON output; one sentence per request costs about 9 ms warm.

### A4. The GLiNER image

- **Goal:** one image with Python 3.12, PyTorch, GLiNER, RelEx, spaCy and
  coreferee, and three scripts that run inside it.
- **Done:** 2026-12-24, commit `1285fff`. Build 25 min with downloads.
- **Artifacts:**
  - `images/gliner/Dockerfile`, `Dockerfile.dockerignore`,
    `requirements.txt` (60 pins);
  - `stacks/gliner/` — `coref.py`, `ner.py`, `rel.py`, `warmup.py`,
    `common.py`, `gliner_io.py`, `README.md` (with the exact `docker run`
    lines), ruff config;
  - `tests/test_gliner_scripts.py` — 26 host tests of the pure logic;
  - image `kgp/gliner:0.1.0` (11.3 GB) and Docker volume `kgp_hf_cache`
    (3.3 GiB of weights);
  - model pins written into `experiments/s1.yaml` and `s2.yaml`:
    `gliner-community/gliner_medium-v2.5` (NER, deberta-v3-base,
    Apache-2.0) and `knowledgator/gliner-relex-large-v1.0` (relations,
    deberta-v3-large, 466.6M parameters).
- **Measured facts:** torch 2.14.1+cu126 runs on the 1070 (Pascal compiled
  as sm_60); torch 2.16.0+cu132 fails on it. RelEx on GPU: 0.015 s per
  sentence; peak 7.2 GiB of 8 on the busier paper. `finish` rejects any
  mention that is not an exact substring of its sentence.

### A5. The DyGIE++ image

- **Goal:** the trained SciERC model as one component that fills the `ner`
  and `rel` roles together. Time-boxed at 3 hours; a recorded failure was an
  acceptable outcome.
- **Done:** 2026-12-24, commit `7b0e817`. 54 minutes of the box.
- **Artifacts:**
  - `images/dygiepp/Dockerfile` — Python 3.8.20, torch 1.6.0+cpu, AllenNLP
    1.1.0, transformers 3.0.2, DyGIE++ at commit `271a3b7`, the SciERC
    checkpoint (434,598,982 B) and its base SciBERT files, every download
    pinned by sha256, and a build-time check that the model loads and
    predicts;
  - `images/dygiepp/ATTEMPT.md` — the log of every attempt, including the
    three upstream repairs (a dead `cdn.huggingface.co`, a vanished
    `tokenizers` release candidate, and the reversed `EVALUATE-FOR`
    direction);
  - `stacks/dygiepp/extract.py` — the component script, plus
    `label_map.json` (SciERC labels to schema labels, with the reversal and
    the Metric-first case), `README.md`, ruff config;
  - `tests/test_dygiepp_script.py` — 14 host tests;
  - image `kgp/dygiepp:0.1.0` (3.21 GB).
- **Note:** the repository pins demand Python ≥ 3.6.1, not 3.7 as its README
  says; the image uses 3.8.20 and the contract imports there.

### A6. The harness

- **Goal:** `make warmup`, `parse`, `run`, `graph` — one command per stage
  group, every stage cached, timed and logged, every failure recorded.
- **Done:** 2026-12-24, commit `74df40b`; follow-up `edc8c58` (copula drop,
  warm-up user). 226 harness tests; 547 in the whole repository.
- **Artifacts (all under `src/kgp/` unless noted):**
  - `cli.py` — the four commands; `paths.py`, `experiments.py` (experiment
    files to stages; one component filling `ner` and `rel` runs once);
  - `registry.py` — the five components: `coreferee`, `gliner-ner`,
    `gliner-relex` (image `kgp/gliner`), `dygiepp` (image `kgp/dygiepp`),
    `openie` (service client + rule table);
  - `docker.py` — job command lines: `--rm`, `--network none`, `--user`
    host, every mount with the `z` flag, 1-hour timeout;
  - `cache.py` — the stage cache: image id, code hash, parameter and schema
    hash, input and upstream hashes; `stage.py`, `report.py` — per stage and
    paper: seconds, rows, exit code, GPU memory, stderr tail;
  - `gpu.py` — the `nvidia-smi` sampler (baseline, peak, delta);
  - `services.py`, `tei.py`, `textsplit.py`, `parse.py` — the GROBID client
    and the TEI adapter by the contract's parse rules;
  - `rules.py`, `openie.py` — the OpenIE rule table (drop rules first),
    token spans to character offsets, UTF-16 to Python offsets;
  - `canonical.py`, `graph.py`, `tables.py` — canonical entities and
    triples, parquet, GraphML, RDF;
  - `warmup.py` — hands each cache volume to the host user, then runs the
    warm-up script and each component on the fixture with no network;
  - `stacks/openie/relation_rules.csv` — the rule table (drop rules first,
    then eight schema labels); `stacks/openie/README.md`;
  - `tests/conftest.py` and ten `tests/test_harness_*.py`;
  - `scripts/dev_parse_tei.py`, `scripts/dev_warmup_volume_check.py`.

### A7. The scoring code

- **Goal:** the whole yardstick written and tested before any result exists,
  so it cannot be tuned afterwards.
- **Done:** 2026-12-24, commits `9734657` (the commands), `dbd418d` (sanity
  speed), `6d9c424` (the seeded grading sample). 222 evaluation tests; 547
  in the whole repository.
- **Artifacts (all under `src/kgp/evaluation/`, plus `src/kgp/eval_cli.py`):**
  - `scope`, `gold-import` — the scope file and marking sheet for a paper;
    validation of a filled sheet;
  - `score` — entity and relation precision/recall/F1, strict and lenient,
    one-to-one matching inside a sentence, Wilson 95% intervals, per-label
    breakdown, graded precision from the filled grading sheet;
  - `stats` — graph statistics;
  - `sanity` — the three questions, SPARQL and pandas, agreeing;
  - `grading` — the seeded sample sheet (up to 80 labelled and 30 raw edges
    per stack, seed 20261224 by default), xlsx with drop-downs and a csv
    twin;
  - `decide` — the pre-registered rule as code: gate, strict relation F1,
    separability by non-overlapping intervals, then cost, then health;
  - `experiments/stack_health.yaml` — maintenance health and setup cost per
    stack, cited from the 2026-12-23 census.
- **Live check:** `kgp-eval sanity` on the real s3 graph went from 104.7 s
  to 0.8 s after the query planner was rewritten; a test now runs the three
  questions on a synthetic 8,000-triple graph inside 20 seconds.

### A8. Stand-in papers and the smoke test

- **Goal:** prove the whole chain before any real paper or human time is
  spent.
- **Done:** 2026-12-24, commit `5d40584` (the driver). The run itself:
  `make smoke`, then `GPUS=1 make smoke`; both exit 0.
- **Artifacts:**
  - `standin/2312.00964v3.pdf`, `standin/2612.14744v1.pdf` (gitignored) and
    `standin/MANIFEST.md` (tracked): two public arXiv papers on permutation
    entropy, 15 and 19 pages;
  - `scripts/smoke.sh` — services check, parse, all three stacks, graphs,
    one block per stack, exit 0 when s1 produced a graph;
  - `out/smoke/*.log`, `cpu_run_report_<exp>.json`, `cpu_triples_<exp>.parquet`
    (gitignored) — the CPU and GPU evidence;
  - identical row counts on CPU and GPU: s1 3,161 assertions and 1,059
    triples; s2 4,664 and 2,613; s3 1,652 and 335.
- **Recorded for the bench:** on the second paper RelEx peaked at 7,164 MiB
  of 8,192 (4,299 MiB baseline held by desktop applications). Touch B2
  frees about 0.6 GB.

### A9. Schema and marking guide

- **Goal:** eight entity types, eight relations, and a guide a human can
  mark from without asking questions.
- **Done:** 2026-12-24, commits `48eb6cd` (schema and aliases) and
  `538654b` (the guide). **Revised 2026-12-25:** the schema was replaced by
  SciERC's inventory adopted wholesale (`schema/scierc.json`) after the
  schema-lineage research round (lessons L002); the pilot's earlier
  Concept/Parameter/Domain refinement is deferred to a post-experiment
  schema revision, with the marking evidence as its input.
- **Artifacts:**
  - `schema/scierc.json` — five SciERC entity types (Task, Method, Metric,
    Material, OtherScientificTerm), six relations (used-for, evaluate-for,
    compare, hyponym-of, part-of, feature-of), definitions verbatim from
    SciERC's official annotation guideline, and a `sanity` block mapping
    the evaluation roles;
  - `schema/aliases.csv` — the seed alias table (10 rows);
  - `schema/guidelines.md` — the one-page marking guide: eight rules, the
    type and relation tables with direction, ten worked examples quoted
    from the stand-in paper as the parser returned it, including the
    parser's debris, and the `phrase=referent` notation for references.

### A10. GPU check

- **Done:** 2026-12-24. No model server holds the memory: `ollama` reports
  no loaded model. Ten desktop applications hold about 1.1 GiB (largest: a
  game under Bottles, 360 MiB; VSCodium's GPU process, 277 MiB). About
  2.7 GiB cannot be attributed without root. 4,354 MiB free, which is
  enough for every stack. This turned plan touch B2 into an optional
  headroom step.

---

## Part B — your touches (pending)

### B1. The real papers

- **Who:** you name the folder; the papers are copied into `corpus/`.
- **Will produce:** `corpus/*.pdf` (gitignored), one per paper.
- **Then (mine):** `make parse`, the parse quality check, and the gold and
  dev paper selection: the two papers with the most in-scope sentences
  become gold, a third becomes dev, unless you name them.

### B2. GPU headroom (optional)

- **Who:** you close the game and the editor.
- **Will produce:** about 0.6 GiB more free VRAM before the bench. The
  measured 4,354 MiB free is already enough.

### B3. Mark the two gold papers

- **Who:** you, three to four hours, splittable.
- **Inputs:** `gold/sheets/<paper>.xlsx` and its `.csv` twin, produced by
  `make scope PAPER=<id>`; `schema/guidelines.md` is the rule book.
- **Will produce:**
  - `gold/sheets/<paper>.xlsx` filled in — one row per relation, entity-only
    rows with the relation and object empty, references written as
    `phrase=referent`;
  - `gold/<paper>.scope.txt` — the marked sentences' ids;
  - `gold/<paper>.gold.csv` — the text-free gold file, written by
    `make gold-import SHEET=gold/sheets/<paper>.xlsx`, which refuses a bad
    row and lists it by line number.
- **See:** `docs/PART_B.md` for the column-by-column walkthrough, and
  `docs/part-b/mark-sheet-template.csv` for the shape of a filled sheet.

### B4. Grade the sample

- **Who:** you, one to two hours.
- **Inputs:** `out/grading/grading_sheet.xlsx` (+ `.csv`, `.md`, and a
  `sample` sheet stating the seed and frame sizes), produced by
  `make grading EXPS=s1,s2,s3`. 258 rows on the stand-ins; the size stays
  capped on ten papers because the draw is per stack.
- **You fill:** `verdict` (accept / reject / unsure) and `note`.
  Accept means the sentence states the fact. Reject means it does not, or
  the text is garbled. Unsure means you cannot tell.
- **Will produce:** the filled sheet, which `kgp-eval score` reads to
  compute graded precision per stack (mapped rows only; raw-edge precision
  reported separately, each with its interval, count and frame size).
- **See:** `docs/PART_B.md`, section "Grading".

---

## Part C — run per experiment (pending, no input from you)

### C1. Parse the real corpus and check the parse

- **Will produce:** `text/<paper_id>.sentences.json` for all ten papers; a
  parse quality report (`out/parse/parse_quality.md`): sections recovered,
  references stripped, share of real prose, and one page of two gold papers
  compared against the PDF. Known candidates for that report, seen on the
  stand-in: swallowed author names inside citations, a running header taken
  for a section title, footnote markers leaking into sentences.
- **Also:** the gold, dev and test role assignment (2 gold, 1 dev, 7 test),
  defaulting to the papers with the most in-scope sentences.

### C2. Scope files and marking sheets

- **Will produce:** `gold/<id>.scope.txt` and `gold/sheets/<id>.xlsx|.csv`
  for both gold papers (hand-off to B3).

### C3. The bench

- **Will produce:** for each stack, a timed full run over all ten papers
  with `--no-cache` (second run counts), peak GPU memory per stage, the
  failure log; `out/bench.md` summarising per-stage seconds and memory;
  `experiments/stack_health.yaml` `setup_minutes` filled from the build
  reports. S1's tuning (threshold, precision mode) uses only the dev paper.

### C4. Graphs and their statistics

- **Will produce:** `out/<exp>/triples.parquet`, `entities.parquet`,
  `graph.graphml`, `graph.ttl`, `sentences.parquet`; `out/<exp>/stats.md`
  and `stats.json`; `out/<exp>/sanity.md` answering the plan's three
  questions (datasets applied to; comparisons; metrics per paper).

### C5. Scores against the gold

- **Will produce:** `out/<exp>/scores.json` and `scores.md` — entity and
  relation precision/recall/F1, strict and lenient, Wilson intervals,
  per-label breakdown — plus `out/<exp>/gold_ambiguities.txt` (gold texts
  that occur more than once in a sentence).

### C6. The graded sample

- **Will produce:** `out/grading/grading_sheet.xlsx|.csv|.md` and the
  `sample` sheet (hand-off to B4); then graded precision per stack folded
  into the scores.

### C7. Decide and write up

- **Will produce:** `out/decision.md` (gate, primary metric, separability,
  cost and health tie-break, runner-up and its tradeoff); the results note
  in `~/src/research/notes/`; the reproduction section of `README.md`; and
  a "what breaks at 1,000 papers" section.
