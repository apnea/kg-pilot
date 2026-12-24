# The contract

Everything in this pilot passes through two file shapes. Every component
reads the first (`sentences.json`) and writes the second (`assertions.jsonl`).
`kgp_contract` in this directory is the reference implementation: stdlib only,
Python 3.8+. Use it. Do not re-implement it.

Version is in `VERSION`. Adding an optional field or a record type is a minor
bump. Changing or removing a field is a major bump. Nothing downstream is
edited to match a component: a component that cannot meet the contract is
fixed or dropped.

## 1. `sentences.json`: one parsed paper

```json
{
 "paper_id": "2312.00964v3",
 "title": "Permutation Entropy for Signal Analysis",
 "source_file": "2312.00964v3.pdf",
 "parser": {"name": "grobid", "version": "0.9.1+sentences"},
 "meta": {},
 "sections": [{"section_id": "ABS", "name": "Abstract", "number": null}],
 "sentences": [
  {"sent_id": "2312.00964v3-S0001", "section_id": "ABS", "kind": "title",
   "text": "Permutation Entropy for Signal Analysis"}
 ]
}
```

| Field | Rule |
|---|---|
| `paper_id` | `slugify()` of the PDF file stem. `[a-z0-9_.-]`, at most 64 characters |
| `title`, `source_file` | Strings. `source_file` is the file name, not a path |
| `parser` | `name` and `version` of what made this file |
| `meta` | Free object: doi, arXiv id, year, authors |
| `sections` | `section_id` unique in the paper; `name`; `number` or `null` |
| `sentences` | In reading order |

Each sentence has four fields:

| Field | Rule |
|---|---|
| `sent_id` | `<paper_id>-S<at least four digits>`, numbers increase down the file. Assigned by the parser, one per sentence, counting from 1 |
| `section_id` | A section of this paper, or `null` |
| `kind` | One of the kinds below |
| `text` | The sentence on one line. Line breaks are folded to spaces. No other change |

| `kind` | Used for |
|---|---|
| `title` | The paper's title. One sentence per paper |
| `abstract` | Sentences of the abstract |
| `prose` | Body paragraphs |
| `heading` | Section headings |
| `caption` | Table and figure captions |
| `reference` | Bibliography entries |
| `other` | Anything else with text |

**In scope** means the sentences extraction and annotation work on: `kind` is
`abstract` or `prose`, and the section name does not match the excluded
sections below (case-insensitive). `kgp_contract.scope_ids(doc)` computes
this, so the runner, the sheet builder and the scorer share one rule. A parser
may also reject a sentence as unusable by leaving it out, for example a line
that is only a number.

Excluded sections: related work, prior work, literature review, conclusion,
acknowledgements, appendix, supplementary material, data availability,
author contributions, conflicts of interest, funding, references. A section
named "background" is **not** excluded: in this field it holds definitions.

### Parse rules (GROBID TEI to this file)

- `<titleStmt><title>` gives the `title` sentence.
- `<abstract>` gives `abstract` sentences. Body `<p>` gives `prose`.
  `<head>` gives `heading`. Captions of `<figure>` and `<table>` give
  `caption`. `<listBibl>` entries give `reference`. Anything else with text
  gives `other`.
- Citation calls (`<ref type="bibr">`, like `[12]`) are removed.
- `<formula>` content is removed. A sentence left with fewer than four words
  is dropped. `<footnote>` is dropped.
- Sentence boundaries come from GROBID's own segmentation when the service
  returns them. Otherwise the adapter splits, and says so in `parser.version`.

## 2. `assertions.jsonl`: what a component writes

One JSON object per line. Every row has exactly these keys, in this order.

| Key | Type | Meaning |
|---|---|---|
| `record_type` | string | `entity`, `relation` or `coref` |
| `stack` | string | Experiment name. The runner fills it. A component writes `""` |
| `component` | string | Name of the component that made the row |
| `paper_id`, `sent_id` | string | Where the row comes from |
| `subject` | string | Surface text of the subject mention |
| `subject_type` | string | Schema entity label, or `""` when untyped |
| `subject_start`, `subject_end` | int or null | Character offsets of `subject` in its sentence, end exclusive |
| `subject_resolved` | string | What a coreference step resolved the subject to, or `""` |
| `predicate` | string | Schema relation label, or `""` when the component could not map its own label |
| `raw_predicate` | string | The component's own relation output, never empty on a `relation` row |
| `object` | string | Surface text of the object mention |
| `object_type` | string | Schema entity label, or `""` |
| `object_start`, `object_end` | int or null | Character offsets of `object` |
| `object_resolved` | string | Resolved object, or `""` |
| `object_sent_id` | string | The sentence `object` sits in. Equals `sent_id` except on `coref` rows |
| `score` | number or null | Confidence from 0 to 1 |

Three kinds of row:

- `entity`: one entity mention. `subject` and `subject_type` carry it.
- `relation`: one claim. The graph uses `graph_subject(row)` and
  `graph_object(row)`: the resolved mention when present, else the surface.
- `coref`: one link. `subject` is the mention, `object` the antecedent, which
  may sit in another sentence. Predicate fields and `score` are empty.

Rules the validator enforces:

- Surface text is an exact substring of its sentence. A component that
  tokenises must map back to character offsets; it may not emit its own
  token strings as mentions.
- Offsets are optional. When present they are checked against the sentence.
- Labels come from the schema file. A label that is not in the schema is an
  error. `""` is always allowed.
- `stack` must be filled on rows the runner stores.

`contract/tests/fixtures/standin_00.assertions.jsonl` is a valid example of
all three kinds.

## 3. `schema.json`: the labels

```json
{
 "schema_id": "v1",
 "entities": {"Method": "A named technique, algorithm or model."},
 "relations": {
  "used-for": {"description": "A method is applied to a task.",
               "subject": ["Method"], "object": ["Task"]}
 }
}
```

Entity labels are PascalCase. Relation labels are lower-case with hyphens.
`subject` and `object` lists say which entity types a relation expects. The
harness reports rows that break them. It does not drop them. An empty list
means any type.

## 4. `aliases.csv`: spelling variants

Two columns with the header `alias,canonical`. Matching uses `normalize()`:
NFKC, case fold, non-alphanumerics to one space. `AliasTable.key(mention)`
gives the identity of a mention and follows chains. Cleanup and scoring both
use it, so a gold entity and a system entity are reduced the same way.

## 5. Experiment file: `experiments/<name>.yaml`

```yaml
experiment: s1
title: "GLiNER stack: coreferee + GLiNER NER + gliner-relex"
schema: schema/schema_v1.json
coref: coreferee
ner:
  component: gliner-ner
  params: {model: "urchade/gliner_base", threshold: 0.5}
rel:
  component: gliner-relex
cleanup:
  aliases: schema/aliases.csv
```

`coref`, `ner` and `rel` are roles. A role names a component, either as a
plain name or as `component` plus `params`. `coref: null` means none. `ner`
and `rel` must be set. One component may fill both, as DyGIE++ does. Paths
are relative to the repository root. A new stack is a new file.

## 6. Job containers

A job container handles one paper per invocation. The runner mounts this
layout and the component reads nothing outside it:

| Path in container | Content | Mode |
|---|---|---|
| `/input/sentences.json` | One paper | read-only |
| `/input/schema.json` | The labels | read-only |
| `/input/upstream/` | `<role>.assertions.jsonl` from the roles this component needs | read-only |
| `/output/` | Empty directory for the component's `assertions.jsonl` | write |
| `/work/` | The component's code from `stacks/<name>/` | read-only |

Command: `python /work/<script>.py --input /input/sentences.json --schema
/input/schema.json --upstream /input/upstream --output
/output/assertions.jsonl`, plus the experiment's `params` as `--key value`.

Exit code 0 means success. Exit code 2 means the rows broke the contract
(`kgp_contract.cli.finish` does this). Any other code is a crash. The runner
records all three.

Images contain dependencies only. Code is mounted from `stacks/`. Changing
code never rebuilds an image. Changing a dependency does.

This host runs SELinux enforcing. Every bind mount carries the `z` flag, or
the container sees an empty directory:
`-v "$PWD/stacks/gliner:/work:ro,z"`.

## 7. Services

Two containers stay up while experiments run. The harness is the only client.

| Service | Request | Answer |
|---|---|---|
| GROBID | One PDF over HTTP, with `segmentSentences=1` | TEI XML, which the harness turns into `sentences.json` |
| CoreNLP | One sentence over HTTP | OpenIE triples, which the harness turns into `relation` rows |

Two facts a client must know; `services/README.md` has the measurements.
GROBID returns no sentence elements unless `segmentSentences=1` is sent.
CoreNLP's spans are token positions inside the sentence, so the harness takes
character offsets from the token list, and its JSON output carries no
confidence, so OpenIE rows have `score` null.

Downstream stages see rows from a service and rows from a job in the same
shape.

## 8. Cache rule

A stage's output is stored under `cache/<component>/<version>/<config-hash>/<input-hash>/`.
`version` is the image id plus a hash of the component's mounted code.
`config-hash` covers the component's parameters and the schema file.
`input-hash` covers the input sentence file and every upstream file the
component reads. Parsing runs once. Changing one stage recomputes that stage
and the ones after it.

## 9. Stored forms

| File | Content |
|---|---|
| `text/<paper_id>.sentences.json` | Parsed paper. Shared by every experiment |
| `cache/<component>/<version>/<config-hash>/<input-hash>/assertions.jsonl` | One component's rows for one paper |
| `out/<exp>/assertions.parquet` | All rows of one experiment, `stack` filled |
| `out/<exp>/triples.parquet` | Distinct canonical relations, each with its provenance |
| `out/<exp>/entities.parquet` | Distinct canonical entities |
| `out/<exp>/graph.graphml`, `out/<exp>/graph.ttl` | NetworkX and RDF exports |
| `out/<exp>/run_report.json` | Per stage and paper: seconds, peak GPU memory, failures |
| `out/<exp>/sentences.parquet` | One row per parsed sentence: whether it is in scope, and how many rows it received |

The parquet columns are the row keys of section 2: strings, with integer
offsets and a float `score`, all nullable.

The RDF namespace is `https://kgp.local/<exp>/`. Entities are `e/<key>`,
relations `r/<label>`, papers `paper/<paper_id>`.

## 10. Gold files

| File | Content | In git |
|---|---|---|
| `gold/<paper_id>.scope.txt` | One `sent_id` per line: the sentences the human was asked to mark | yes |
| `gold/<paper_id>.gold.csv` | The marking, without sentence text | yes |
| `gold/sheets/<paper_id>.xlsx` | The working sheet the human fills: scope sentences with their text | no |

The gold CSV has the columns `paper_id, sent_id, subject, subject_type,
relation, object, object_type, note`. One row is one relation. An entity with
no relation gets its own row with `relation` and `object` empty. Every entity
appears at least once. The human types the entity as the sentence spells it.

Precision and recall are computed over the scope sentences only. A scope
sentence with no row means "marked, nothing found".
