# Knowledge graph from 10 papers without LLMs — plan

Status: Part A complete · Parts B and C pending · Step detail: `docs/STEPS.md` · Diagrams: `docs/ARCHITECTURE.md` · Your part: `docs/PART_B.md`

How to read this: "Decided" is fixed. "Steps" is the work in three parts —
set up once, your touches, run per experiment. Everything else is reference.
The per-step detail and every artifact path live in `docs/STEPS.md`.

## Your touches

Everything not listed here is done by me or sub-agents without asking you.

| # | Touch | Your time | When |
|---|---|---|---|
| 1 | Tell me the folder with the 10 PDFs (I copy them in) | 1 min | After set-up is proven |
| 2 | Optional: close the game and the editor before the bench, for about 0.6 GB more GPU memory | 1 min | Before the bench |
| 3 | Mark entities and relations in 2 papers | 3–4 h | After the sheets are prepared |
| 4 | Grade the sampled fact sheet: accept / reject / unsure (~300 rows, seeded sample) | 1–2 h | After all stacks have run |

Optional: veto the draft schema before step 3. No veto needed to proceed.

Touch 2 changed on 2026-12-24. The plan assumed a model server held the GPU
memory. It does not: `ollama` has no model loaded.

Revised 2026-12-25: the gold sheets ARE LLM-drafted (by the author's
assistant), then human-corrected row by row. The construction pipeline
itself stays LLM-free; the yardstick's provenance is stated in the
write-up, so the result can be judged with that caveat in mind.

## Decided

| Decision | Choice |
|---|---|
| Goal | A knowledge graph from 10 PDFs on permutation entropy / ordinal patterns in time-series forecasting, with zero LLM tokens spent |
| What counts as "no LLM" | Small encoders fine (BERT/DeBERTa class); generative LLMs out |
| In scope | PDF→text, coreference, entities, relations, cleanup, graph, evaluation |
| Out of scope at 10 papers | Schema induction (hand-made instead), entity linking to external KBs, completion / rule mining |
| Code | New repo `/home/pete/src/kg-pilot/`. PDFs in `corpus/`, gitignored |
| Notes | `/home/pete/src/research/notes/` |
| Licence | Personal research — all licences usable |
| Provenance | Every extracted fact records stack, paper, section, sentence |
| Stacks compared | 3: GLiNER, Stanford OpenIE, DyGIE++ (time-boxed) |
| Evaluation design | 2 hand-marked gold papers, 1 dev paper for tuning, 7 test-only |
| Packaging | Four Docker images + one host Python environment (see Infrastructure) |
| Contract | Every component reads `sentences.json`, writes `assertions.jsonl`. Spec and library in `kg-pilot/contract/` |
| Relation to `pdf-kb-experiment.md` | That plan is the LLM path over a similar corpus; this is the no-token path |

## Machine (measured 2026-12-23 and 2026-12-24)

| Item | Value | Consequence |
|---|---|---|
| OS | Fedora 45, x86_64, SELinux enforcing | Docker usable. Every bind mount needs the `z` flag |
| GPU in containers | NVIDIA Container Toolkit 1.20.2, `nvidia` runtime registered | Containers can use the 1070 |
| GPU | GTX 1070, 8 GB, driver 580.196.07. 3,752 MiB in use, 4,354 MiB free | 4.35 GB free is enough for all three stacks. About 1.1 GB belongs to desktop apps; about 2.7 GB cannot be attributed without root |
| System Python | 3.15.2 | Too new for ML wheels; harness uses a uv-managed 3.12 |
| RAM / CPU / disk | 62 GB / 16 cores / 652 GB free | No constraint; images cost 10–15 GB |

## Steps

### Part A — Set up once (no input from you)

A0 and A1 went first. A2–A7 ran as parallel sub-agents. Each component is
committed when its own check passes.

- **A0. Repo scaffold.** Done 2026-12-24: `git init`, layout, `.gitignore`,
  Makefile, `AGENTS.md`.
- **A1. Contract.** Done 2026-12-24: `contract/README.md` and the stdlib-only
  library `kgp_contract` (1.1.1), which imports on Python 3.7, 3.8 and 3.12.
  Two file formats plus the in-scope rule, with 34 tests.
- **A2. Verification research.** Done 2026-12-24:
  `notes/2026-12-24-kg-pilot-component-verification.md`. Headlines: GROBID
  0.9.1, CoreNLP 4.6.0, gliner 0.2.30 with RelEx inside it (no separate
  package), DyGIE++ pins demand Python 3.7 and torch 1.6, `nlp.stanford.edu`
  is unreachable from this host.
- **A3. Service containers.** GROBID and CoreNLP, each answering a real
  request.
- **A4. GLiNER image.** Python 3.12, PyTorch, gliner, spaCy, coreferee.
  Weights downloaded once into a Docker volume.
- **A5. DyGIE++ image.** Time-boxed at 3 hours. If it does not run, record
  why and drop stack S3.
- **A6. Harness.** uv environment (Python 3.12) with pandas, NetworkX, kglab.
  The runner: `make run EXP=<name>`, per-stage content-keyed cache, timed
  stages, peak GPU memory and failure log. Experiment files `s1`, `s2`, `s3`
  in YAML. Code is mounted into job containers, never baked in.
- **A7. Scoring code, written before any result exists.** Gold matcher
  (strict and lenient, entity and relation), Wilson intervals, per-type
  breakdown; graph statistics; the three sanity queries; the grading-sheet
  builder; the pre-registered decision rule as code.
- **A8. Stand-in corpus and smoke test.** Two arXiv papers downloaded
  2026-12-24 (`standin/MANIFEST.md`). Run all stacks end to end on them.
  Check: a graph file comes out of each, timings and GPU numbers are recorded.
  No scoring at this point.
- **A9. Schema v1 and guidelines.** Schema done 2026-12-24
  (`schema/schema_v1.json`). The one-page guide with ten worked examples from
  a stand-in paper needs the paper parsed first. Ready for your optional veto.
- **A10. GPU check.** Done 2026-12-24. No model server holds the memory:
  `ollama` reports no loaded model. Ten desktop apps hold about 1.1 GB, the
  largest a game under Bottles (360 MiB) and VSCodium's GPU process
  (277 MiB). About 2.7 GB cannot be attributed without root. 4,354 MiB free.

Exit condition for Part A: `make run EXP=s1` works on the stand-in papers
from a clean shell, and the same is true or recorded-as-failed for `s2`, `s3`.

### Part B — Your touches

- **B1.** You name the folder with the PDFs. I copy them into `corpus/`.
- **B2.** Optional. You close the game and the editor. 4.35 GB free is
  already enough, so this only adds headroom.
- **B3.** Correct the LLM-drafted marking sheets for papers A and B. The
  sheets are pre-filled: sentence IDs and text, plus a draft annotation from
  the schema-lineage and domain-adaptation context. You fix what is wrong,
  row by row; you use the entity text, not offsets; the scorer locates it
  and flags anything ambiguous. Provenance is recorded in the write-up: the
  gold is an LLM draft corrected by the author, and the construction
  pipeline itself remains LLM-free.
- **B4.** You grade one sheet: every distinct fact found by any stack, with its
  sentence, marked once. Found by three stacks, graded once.

### Part C — Run per experiment (no input from you)

- **C1. Parse.** GROBID on all 10 PDFs. Quality check: sections recovered,
  references stripped, share of real prose, one page of two papers compared
  with the PDF. Roles: 2 gold, 1 dev, 7 test. Default pick: the two papers
  with the most in-scope prose are gold, unless you name two.
- **C2. Prepare sheets.** Annotation sheet per gold paper, in-scope sentences
  only. Hand-off to B3.
- **C3. Bench.** Does not wait for B3. Per stack: full run on all 10 papers,
  timed per stage, run twice with the second counting, peak GPU memory,
  failure log. S1 tuning uses only the dev paper.
- **C4. Graphs.** Per stack and union: node and edge counts, type histograms,
  components, hubs, duplicate rate before and after cleanup, entities with no
  relations. Three sanity queries: which datasets permutation entropy is
  applied to; which baselines are compared with which methods; which metrics
  are reported.
- **C5. Score against gold.** Automatic, as soon as B3 lands: entity and
  relation precision/recall/F1, strict and lenient, intervals, per-type.
- **C6. Grading sheet.** Union of distinct triples with sentences. Hand-off
  to B4. Then corpus-wide precision per stack.
- **C7. Decide and write up.** Results note in the research repo, README with
  reproduction steps in `kg-pilot`, "what breaks at 1,000 papers".

## Infrastructure

Four Docker images and one host Python environment. All four containers read
`sentences.json` and write `assertions.jsonl`.

| # | Component | Packaging | Lifetime |
|---|---|---|---|
| 1 | GROBID | Upstream image | Long-lived service; PDF in over HTTP, XML out |
| 2 | Stanford CoreNLP (OpenIE) | Our image, pinned JDK | Long-lived service; sentences in over HTTP, triples out |
| 3 | GLiNER + RelEx + coreferee | Our image: Python 3.12, PyTorch; weights in a volume | Started per run with `docker run --rm` |
| 4 | DyGIE++ | Our image: Python 3.7, torch 1.6, AllenNLP 1.1 | Started per run with `docker run --rm` |
| 5 | Harness | uv environment on host: Python 3.12, pandas, NetworkX, kglab | Runs on the host; calls 1 and 2 over HTTP, launches 3 and 4 |

Rules:

- An experiment is a YAML file naming the image for each stage. A new stack
  is a new YAML file, not a rebuild.
- Each stage's output is cached on component version, config and input hash.
  Parsing happens once; changing one stage recomputes only that stage.
- Code is mounted into job containers read-only. Only dependency changes
  rebuild an image.
- GPU is a flag (`--gpus all`). Omitted, everything runs on CPU, which is
  enough for 10 papers.

What reuse buys: paper 11 or another field is the same images plus a new
config; a new schema is a config edit; the LLM-based paper-kb plan can share
the GROBID container.

## The three stacks

| Stage | S1 GLiNER | S2 OpenIE | S3 DyGIE++ |
|---|---|---|---|
| PDF→text (shared) | GROBID | GROBID | GROBID |
| Coreference | coreferee | none | built in |
| Entities | GLiNER, our types as zero-shot labels | GLiNER, typing only | SciERC model |
| Relations | RelEx, our labels | CoreNLP OpenIE → rule table maps phrases to labels | SciERC relations → label map |
| Cleanup + graph (shared) | normalize, alias table, merge → triple table → kglab + NetworkX | same | same |

S1 is the modern all-Python bet. S2 is schema-free and rule-based. S3 is a
trained scientific relation model, right genre but out of field, and
install-hostile.

## Schema

Adopted wholesale on 2026-12-25, after the schema-lineage research round:
SciERC's annotation inventory, definitions verbatim from its official
guideline (`schema/scierc.json`). The earlier draft's Concept/Parameter/
Domain refinement is deferred to a post-experiment schema revision, to be
decided on the marking evidence.

- Entities (5): Task, Method, Metric, Material, OtherScientificTerm.
- Relations (6): used-for, evaluate-for, compare, hyponym-of, part-of,
  feature-of. SciERC's Conjunction (coordination, not a claim) and the
  Generic placeholder class are excluded.

`uses` replaced the draft's `proposes`. Proposing needs a Paper entity that
nobody wants to mark. "A method uses a concept, method, metric, dataset or
software" is the most common relation in a methods section.

## How a winner is picked (fixed in advance)

1. Gate: runs end-to-end on the 1070.
2. Primary metric: strict relation F1 on the gold papers.
3. If confidence intervals overlap so much that stacks cannot be separated,
   the write-up says "no detectable difference" and the pick falls to setup +
   run cost and maintenance health.
4. The runner-up and its tradeoff are always recorded.

Reported for every stack: entity P/R/F1 strict and lenient, relation P/R/F1
strict and lenient, Wilson 95% intervals, per-type breakdown, graded
precision over the union, duplicate rate, graph statistics.

## Risks

| Risk | Mitigation |
|---|---|
| Current PyTorch wheels dropped Pascal kernels | torch 2.14.1+cu126 is the last CUDA 12 build; proven on the GPU in A4, else older build or CPU |
| About 4.35 GB VRAM free | Enough as measured; fp16, batch 1, base-size models if a stage does not fit |
| GROBID mangles equations and captions, common in physics papers | Measured in C1; fallback to docling or PyMuPDF |
| RelEx (467M parameters) is weak on out-of-domain scientific text | That is a finding, not a failure |
| OpenIE relation phrases do not map to the schema | Rule table; report the unmapped share |
| DyGIE++ does not install: its README says its own directions no longer work | Time-boxed in A5; recorded and dropped |
| Gold set too small to separate stacks | Intervals reported; "no detectable difference" verdict |
| PDFs or model weights end up in git | `.gitignore` in A0 |
| VRAM is tighter at bench time | C3 records free VRAM before each run; touch 2 adds about 0.6 GB |

## Time

You: about 5 hours — touches 3 and 4, plus a minute for 1.
Me: about six sessions — A (2–3, partly parallel), C1–C4 (1), C5–C7 (1–2).

## Open items

- Which two papers are gold. Default in C1 unless you name two.
- Whether yesterday's permutation-entropy research note should inform the
  schema terms. Not opened yet.
- Whether the output should later feed the `paper-kb` LLM plan as
  pre-extracted candidates. Deferred until results exist.
