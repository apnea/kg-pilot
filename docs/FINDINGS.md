# Findings: knowledge-graph construction without LLMs (10-paper pilot)

Status: experiment complete. Branch `scierc-schema`; the construction
pipeline, schema, harness, scoring and viewers all ran end to end. The gold
sheets are an LLM draft awaiting human correction - **every score below is
provisional against that uncorrected draft.** Method and per-step detail:
`docs/STEPS.md`; failures: `docs/LESSONS.md` (L001-L017).

## Result

The pipeline works mechanically and produces the raw material of a knowledge
graph - 30,000+ extracted claims across ten papers, cheaply, on a GTX 1070,
with zero LLM tokens in construction. It does **not** produce the
knowledge-emergent graph that was the goal: no cross-paper concept hubs, no
consolidated identity, near-zero cross-stack agreement, and relation
vocabularies that do not survive contact with the corpus. The missing layer
is concept identity and relation normalization - which is where LLM-based
approaches get their results almost for free.

## Evidence

| Measurement | s1 GLiNER+RelEx | s2 OpenIE | s3 DyGIE++ |
|---|---|---|---|
| Run, 10 papers (timed) | 20.8 min | 5.3 min | 4.6 min |
| Peak VRAM | 4,511 MiB | 3,626 MiB | 3,618 MiB |
| Distinct triples | 8,462 (all labelled) | 18,171 (685 labelled, rest raw) | 3,237 (2,902 labelled) |
| Relation F1 strict vs draft gold | 0.011 | 0.000 | 0.026 |
| Entity F1 strict / lenient | 0.205 / 0.426 | 0.205 / — | 0.279 / 0.453 |
| Gate (runs end to end) | passed | passed | passed |

- Cross-stack agreement: of 3,957 distinct facts on two papers, **one** was
  found by all three stacks and 50 by two.
- GraphML viewers: `out/s1|s2|s3/graph.html` (interactive) and
  `graph_small.graphml` (200-node filtered views).

## Shortcomings of the methods

1. **No concept identity layer.** Entity keys are surface forms, so "PE",
   "permutation entropy" and "permutation entropies" are separate nodes and
   papers connect only where spellings coincide. The alias table is a manual
   band-aid of 10 rows.
2. **Relation vocabularies do not transfer.** RelEx zero-shot labelled all
   8,462 triples into the six labels - including 2,575 `compare` claims that
   are mostly not comparisons. OpenIE produced ~17,500 raw phrases at support
   1-2. DyGIE++ emitted 1,350 `Conjunction` rows (coordination, not claims)
   that map to nothing.
3. **Settings have no first-class type.** Embedding dimension, window length
   and time delay - the corpus's most frequent entities - fall into
   OtherScientificTerm in any SciERC-derived schema; v1's Concept/Parameter
   split addressed this and was deferred when the schema moved to SciERC
   wholesale.
4. **Typing is inconsistent across stacks and unstable within them.** GLiNER
   zero-shot typed "permutation entropy" as Parameter, Metric and Method in
   different sentences; OpenIE left 29 of 200 small-graph nodes untyped.
5. **Parse debris propagates.** Citation author names swallowed, running
   headers became section titles, footnote markers leak into sentences
   (`out/parse/parse_quality.md`).
6. **Structural checks cannot see semantic garbage.** Pronoun and
   formula-debris entities passed every contract check; found only by
   opening the graph in Gephi (lessons L017).

## What worked

- GROBID parse (page-1 comparison passes on all papers).
- Contract validation: caught every malformed row across five writers.
- The comparison harness itself: deterministic caching, timed runs, per-stage
  GPU sampling, the seeded grading sheet, the pre-registered decision rule.
- Cost profile: 5-21 min per stack per ten papers, peak 4.5 GiB VRAM,
  CPU-only for two of three stacks.

## Future work: layered follow-up

The pilot failed at two layers, not everywhere: concept identity (mentions
never merge into canonical nodes) and relation normalization (thousands of
one-off OpenIE phrases). The follow-up is layered the same way: ontology and
deterministic methods first, LLM assistance only for the measured residual.
It also includes a research pass over the resource space the earlier rounds
covered only partially.

### 1. Entity linking and concept identity (the largest gap)

Ontology first. Adopt a pre-existing ontology as the node vocabulary, the
type inventory and the hierarchy source:

- CSO (Computer Science Ontology, cso.kmi.open.ac.uk): ~20k research topics
  with a broader/narrower hierarchy, API and SPARQL endpoint. Covers the
  machine-learning side of the corpus (forecasting, LSTM, volatility
  prediction) well.
- Lexical-semantic and general families for what CSO misses: WordNet,
  BabelNet, Wikidata, YAGO; UMLS if biomedical material appears.
- Domain inventories already surveyed with usable types: MatScholar and MPTC
  (materials science - the Condition-Unit precedent for settings), astroECR
  Physical Properties, ClimateIE Variable, FiNER-139 quantity tags.
  Recorded absence: no econophysics/permutation-entropy ontology was found.

Deterministic linking chain, measured before any LLM is considered:

1. Parenthetical-definition extraction ("permutation entropy (PE)") -
   classic, high-precision.
2. Normalized dictionary match against ontology preferred terms and
   synonyms.
3. Fuzzy match for misspellings (the corpus contains "pattern probabilties"
   and "pysionet").
4. Embedding similarity between mention and ontology class label (a
   SBERT-class encoder, not a generative LLM).

Report the unresolved residual per paper. An LLM is a fallback only for
that residual, if it justifies its cost.

Useful artifacts hidden inside implementations, some already in use, some
to chase: DyGIE++ checkpoint vocabulary files (a machine-readable SciERC
schema - extracted during the bench); the SciERC annotation guideline PDF;
SciREX annotation guidelines inside the allenai/SciREX repository; CSO's
Klink-2 ontology-learning implementation; MatScholar's type inventory and
examples (ACS supplementary information, currently inaccessible); the
Knowledgator HF model cards and label vocabularies; the WIESP2022-NER and
DEAL datasets (CC-BY, HuggingFace) from astronomy IE.

### 2. Relation normalization

The rule table maps 685 of s2's 18,171 edges; the tail is thousands of
one-off OpenIE phrases ("denotes", "serves as", "is measured by").
Deterministic first: cluster the distinct raw phrases by embedding
similarity, map each cluster representative once - by rule, then by an LLM
batch if needed - and propagate the label to the whole cluster. Measure
the phrases still unmapped after normalization; an LLM batch pass is
justified only for that residual.

### 3. Schema revision (v2)

Decide on the corrected gold and the marking evidence: whether the
Concept/Parameter split improves strict matching over
OtherScientificTerm-as-catch-all; whether `compare` needs opening to
Metric/Material endpoints (gold B's metric-vs-metric comparisons currently
have no relation); whether evaluate-for's endpoint constraints are right.

### 4. LLM-assisted steps and the guardrail

Where the deterministic chain leaves a residual: the entity-linking cases,
the cluster representatives no rule covers, and schema-induction proposals
for v2. The guardrail stays: provenance (prompt, model, cost) recorded per
step; extraction and caching stay deterministic and reproducible.

### 5. Follow-up research

- Ontologies for econophysics/quantitative finance: none found in the
  earlier round; a targeted second pass over quantitative-finance and
  digital-humanities vocabularies.
- SciERC-style schema adaptations in other fields since 2018: the domain
  survey answered the quantity-type question but not the full adaptation
  landscape.
- The lexical-semantic families beyond CSO: WordNet, BabelNet, Wikidata,
  YAGO, UMLS.

## Post-experiment note: GLiFormer (2026-12-25)

Read after the pilot closed (local PDF, `~/Documents/papers/gliformer.pdf`,
23 pp., Stepanov et al., Knowledgator Engineering — the same vendor as the
s1 stack). GLiFormer is a schema-conditioned encoder that unifies NER,
relation extraction, classification and hierarchical record structuring in
one model: runtime schema labels are matched against learned anchors, and
structured records are assembled deterministically, without autoregressive
generation. Base: 264M parameters (DeBERTa backbone, 100B-token continued
pretraining); large: 575.6M. On the paper's own benchmarks, large scores
91.10 F1 on a 500-example multilevel structuring test versus 91.96 for
"GPT-5.6-luna"; base runs at 69 ms GPU / 547 ms CPU per example. Relation
extraction stays the weaker area (base 18.94 / large 21.33 avg micro-F1 on
four benchmarks, versus 22.1 for GPT-5-mini).

Relevance to this pilot: a single-component successor to the s1 stack
(replaces gliner-ner plus gliner-relex), and the hierarchical-records mode
targets exactly the experiment-settings extraction that sentence-level
triples could not represent. Not evaluated here: the paper benchmarks AI
and news domains, not finance or econophysics; comparisons against GPT-5.6
are vendor-run; no licence is stated in the paper. A GLiFormer stack is
the natural first candidate for a v2 revision.

## Where everything is

- Branch `scierc-schema` (pushed): pipeline, SciERC schema, harness,
  scoring, lessons L001-L017. `master`: the v1 schema option, tagged.
- `out/`: graphs, HTML viewers, bench reports, scores, decision draft.
- `gold/sheets/`: the three LLM-drafted sheets awaiting human correction
  (gitignored); imported gold CSVs in `gold/` (tracked once corrected).

## Open questions

- Does the Concept/Parameter refinement (v2) improve strict matching, or is
  OtherScientificTerm adequate? Decidable on the corrected gold.
- Would an LLM-based construction (the `paper-kb` plan) score materially
  higher on the same ten papers? The comparison this pilot was built to
  enable.
- At what corpus size does the deterministic pipeline beat LLM construction
  on cost-adjusted quality? Unmeasured; the per-paper costs here are the
  baseline.
