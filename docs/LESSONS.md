# Lessons log

Things that went wrong during the pilot, in date order. Each entry: what went
wrong, how it was caught, what changed. Append-only: add an entry the same day
something goes wrong, with the mechanism that caught it. Never delete or
rewrite an entry.

---

## 2026-12-24

### L001 - Session anchored in the wrong repository
The session opened in `~/src/research` and stayed there while the work turned
from "research a topic" into "build a system". The project repository was only
created when the research repo's "no code lives here" rule forced it at A0.
Consequence: the A2 verification note lives outside the project, and
`experiments/stack_health.yaml` cites a personal `~/src/research` path that is
meaningless to anyone cloning the public repo.
**Caught by:** user review. **Changed:** project docs now live in the repo;
the citation fix (`docs/COMPONENTS.md`) is proposed and deferred by user
decision (2026-12-25).

### L002 - Schema designed without a provenance pass
`schema/schema_v1.json` was drafted from background knowledge of SciERC's
label inventory. The SciERC paper itself, its official annotation guidelines,
and any derived or competing schemas were never consulted; the label
adaptations (`uses`, `Domain`, `Parameter`, the Concept split) are unvalidated
judgment. **Caught by:** user challenge of the marking guide's provenance.
**Changed (round 1):** research round completed 2026-12-25
(`notes/2026-12-25-scierc-schema-lineage-and-alternatives.md` in
`~/src/research`): no schema in the SciERC lineage covers mathematical
quantities or their settings as first-class types, so the eight-type
structure stood; SciERC's official guideline PDF is fetchable and its
definitions quotable. Task, Method, Metric, Dataset and Software definitions
adopted verbatim; Concept, Parameter and Domain kept corpus-specific.
**Changed (round 2):** the user challenged the lineage search ("adaptations
surely exist") - correct. Second note:
`notes/2026-12-25-domain-adaptations-of-scholarly-entity-schemas.md`:
quantity types with published definitions DO exist in field adaptations
(astroECR Physical Properties, ClimateIE Variable, FIRE Quantity, FiNER-139,
MuLMS Num/Unit/Value, MPTC Condition-Unit), but none types method settings as
a first-class span entity. **Outcome:** the pilot schema was swapped
wholesale to SciERC's inventory on branch `scierc-schema` (five types, six
relations, guideline wording verbatim); the Concept/Parameter/Domain
refinement is deferred to a post-experiment schema revision, to be decided on
the marking evidence.

### L003 - The in-scope rule was wrong twice
It dropped every section named "background" - in this field that is where the
definitions live, so paper 1 lost 17 definition sentences - and it kept
scholarly boilerplate such as "Data availability". **Caught by:** reading the
real parses while working on contract 1.2.0. **Changed:**
`EXCLUDED_SECTION_RE` rewritten; in-scope counts moved from 195 to 212 and
from 275 to 269 on the stand-ins.

### L004 - Alias chains stopped on identity rows
A rule like `root-mean-square error -> root mean square error` normalises to
the same key on both sides, and `AliasTable.key()` took that for a cycle: the
chain stopped and `RMSE` stopped resolving. **Caught by:** validating the seed
alias table through `key()` while writing the schema seeds. **Changed:**
contract 1.1.1 - identity rows only set the display form; chains pass through.

### L005 - OpenIE produced a grading flood
1,022 unmapped triples on the first stand-in paper, led by bare copulas
("is" 196, "are" 110). Grading "every fact" would have been about 20,000 rows
over ten papers - ungradable by one human. **Caught by:** A6's live counts
and A7's union measurement (3,957 distinct facts on two papers). **Changed:**
reserved `drop` label (400 and 337 triples dropped in the re-run); the
grading sheet became a seeded sample (258 rows), and plan touch B4 was
amended from "every fact" to "the sample".

### L006 - The sanity queries hung on a real graph
`kgp-eval sanity` was killed at 300 s on an 8,043-triple graph. Cause: an
unconditional UNION branch for n-ary edge nodes - a shape nothing in this
project writes - costing 31 s per query. **Caught by:** A6's live run, then
A7's timing test (the old code took 110.8 s on a synthetic 8k graph; the new
code 0.31 s). **Fixed:** commit `dbd418d`; the graph's shape is decided
before any query runs.

### L007 - `--gpus` was not part of the cache key
The GPU smoke run silently replayed CPU-cached stages: a "GPU pass" that
never touched the GPU. **Caught by:** identical row counts and timings before
and after. **Workaround:** clean the cache for device runs. A device term in
the key remains a pending decision.

### L008 - VRAM headroom nearly exhausted
RelEx peaked at 7,164 of 8,192 MiB on the second paper, over a 4,299 MiB
baseline held by desktop applications. **Caught by:** the smoke run's GPU
sampler. **Mitigation pending:** touch B2 (close the game and the editor,
about 0.6 GiB) and an fp16 decision for RelEx during C3 dev-paper tuning.

### L009 - DyGIE++ needed three upstream repairs
The checkpoint fetches its base SciBERT files from `cdn.huggingface.co`,
which no longer resolves; AllenNLP 1.1.0 pins a tokenizers release candidate
that is gone from PyPI; and the model's EVALUATE-FOR points from the setting
to what is evaluated, reversed against our schema. **Caught by:** A5's
build-time checks and reading the raw SciERC annotations. **Handled:** files
shipped at pinned revisions, no-deps install, and a reversal rule in
`label_map.json`; recorded in `images/dygiepp/ATTEMPT.md`.

### L010 - GROBID parse debris on real papers
Author names are swallowed inside citation refs ("introduced in 1948 by to
measure"), a running header became a section title, footnote markers leak
into sentences, and dropped formulas leave empty parentheses. **Caught by:**
the C1 parse quality report (`scripts/dev_parse_quality.py`,
`out/parse/parse_quality.md`). **Accepted for now:** page-1 comparison
passes on all papers. To be quantified in C1's final check; the swallowed
citation names are a recall risk for "who proposed what" facts.

### L011 - Cross-agent review caught real bugs
A7's report flagged two harness defects: `experiments/stack_health.yaml` was
read as an experiment by `kgp warmup`, and `graph.serialize` returned a str
that `write_bytes` choked on. A6 had fixed both in its final code; verified
at integration. **Lesson:** each agent re-running the whole suite is what
made these visible before the smoke test.

### L012 - Orchestrator edit slips
During the alias fix, two `edit` calls deleted a function body and glued a
test file line; an acceptance re-run of the DyGIE++ image used fixture file
names instead of the contract's `/input/sentences.json` layout, and the
resulting "missing file" error nearly misdiagnosed a working image.
**Caught by:** lint, tests, and re-reading the error. **Lesson:** reproduce a
failure with the documented command before believing any interpretation of
it.

### L013 - A test model leaked into the user's cache
A6's first Hugging Face experiment set `HF_HOME` after importing the library,
so a 2.4 MB test model landed in the user's own `~/.cache/huggingface/hub`.
**Caught by:** A6's own audit. **Changed:** the four added entries were
removed (the user's four GGUF models untouched); HF_HOME is now set in the
image before anything imports the library.

### L014 - Documentation drift after a design change
After the grading sheet became a sample, the Makefile help text still said
"union of experiments" and the README still promised "a graded list of every
fact". **Caught by:** A7's final report. **Fixed** in the same commit as the
sample (`6d9c424`). **Lesson:** when a design change alters a promise, grep
the docs for the old promise in the same change.

### L015 - Upstream documentation disagrees with upstream reality
GROBID's docs say `consolidateHeader` defaults to 1; the 0.9.1 source says 0.
GROBID's docs advertise GPU tags that Docker Hub does not list. CoreNLP's
README says Python 3.7 for an install that no longer works.
**Caught by:** the A3/A5 empirical checks and A2's doc pass.
**Lesson:** pin what exists and verify defaults by observation, not by docs.

### L016 - The schema path was hard-coded, and the rename was gratuitous
Changing the schema's content required renaming the file
(`schema_v1.json` -> `scierc.json`), and the rename rippled through
`src/kgp/evaluation/paths.py`, three test files, two READMEs and the contract
example - none of which derive the path from the experiment file.
**Caught by:** the full-suite run after the swap and the user's review ("so
many changes just because the schema changed, which is a couple of lines").
**Changed:** paths and references updated (on `scierc-schema`).
**Standing fix:** make the experiment file the single source of the schema
path and derive every other reference from it; until then, prefer editing a
schema file's contents over renaming it, and grep the whole tree for the old
name before accepting a rename.

### L017 - Structural evaluation cannot see semantic garbage
The first graphs in Gephi were dominated by garbage nodes: bare pronouns
("they"), formula debris ("n", "t", "k", "1", "2") typed as entities, and
thousands of unlabelled OpenIE edges. Every mechanical check passed: each
row was contract-valid, a real span, correctly typed. The counts and
histograms never showed it, and the orchestrator reported the type
histogram without opening the graph or sampling the facts. **Caught by:**
the user opening the graph in Gephi. **Changed:** a stoplist in
`kgp.canonical.is_generic` drops pronouns, single characters and bare
numbers at canonicalization, so every downstream view inherits the
cleanup, with a test. **Standing fix:** structural statistics and
contract checks cannot substitute for reading the extracted facts; every
evaluation round must include a sampled content review (the grading
sheet is that review).

