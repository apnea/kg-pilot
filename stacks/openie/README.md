# openie

Host side of the `openie` component (contract/README.md, section 7). The
component itself is `src/kgp/openie.py`: it sends each in-scope sentence to
CoreNLP and turns the OpenIE triples into `relation` rows. This directory
holds the one file an experiment can point at.

| File | Content |
|---|---|
| `relation_rules.csv` | Which schema label an OpenIE relation phrase gets |

## The rule table

Two columns, `pattern` and `label`. The pattern is a case-insensitive regular
expression, searched (not anchored) in the normalised relation phrase
(`kgp_contract.normalize`). The first rule that matches wins. Lines that start
with `#` are comments.

CoreNLP 4.6.0 returns the relation phrase as the sentence spells it: `was
evaluated on`, `is based on`, `compared with`. The patterns also match lemma
forms (`be evaluate on`), should a server send those.

A phrase no rule matches, or whose label the experiment's schema does not
have, gives `predicate: ""`. The row keeps its `raw_predicate`, and the graph
gives it a `raw/<slug>` edge. The run report counts both cases.

Three things the table cannot do:

- **Direction.** A rule names a label, not a direction. Most phrases that
  mention a parameter run the other way from the schema's `parameter-of`
  (Parameter, Method): "PE has embedding dimension m", "PE depends on m",
  "h is controlled by n", "the embedding dimension of PE". Those stay unmapped
  on purpose, so no row carries `parameter-of` backwards. Only forward
  phrases are listed: "a parameter of", "the settings of", "parameterizes".
- **Copulas.** OpenIE emits `(It; was; evaluated on ...)` beside
  `(It; was evaluated on; logistic maps)`. The first becomes a `raw/was` edge.
- `proposes` is in the plan's eight labels but not in `schema/schema_v1.json`,
  which has `uses` instead. Both have rules; the schema decides which are
  written.

## Parameters

| Param | Meaning |
|---|---|
| `rules` | The rule table, relative to the repository root (default: this file) |
| `workers` | Requests in parallel (default: 4) |
