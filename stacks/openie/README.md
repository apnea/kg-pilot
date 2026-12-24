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
gives it a `raw/<slug>` edge. The run report counts both cases, and lists the
ten most frequent unmapped phrases.

One label is reserved: `drop`. A rule with that label makes the component
discard the triple and count it as dropped, so drop rules stand first in the
file. The first rule drops a bare copula with at most one function word: `is`,
`are`, `was`, `is in`, `has`, `does not`. Such a phrase states no relation in
any schema, and each one was a `raw/` edge and a row for a human to grade: on
paper 2312.00964v3 the rule drops 400 of the 1,621 triples. "is a variant of"
has two more words and still maps to `variant-of`.

Two things the table cannot do:

- **Direction.** A rule names a label, not a direction. Most phrases that
  mention a parameter run the other way from the schema's `parameter-of`
  (Parameter, Method): "PE has embedding dimension m", "PE depends on m",
  "h is controlled by n", "the embedding dimension of PE". Those stay unmapped
  on purpose, so no row carries `parameter-of` backwards. Only forward
  phrases are listed: "a parameter of", "the settings of", "parameterizes".
- **Empty phrases that are not copulas.** "shows", "denotes" and "is intended"
  state no relation either, but no rule can list them all. They stay unmapped
  and become `raw/` edges.

The plan's `proposes` label is not in `schema/schema_v1.json`, which replaced
it with `uses`, so the table has no rule for it.

## Parameters

| Param | Meaning |
|---|---|
| `rules` | The rule table, relative to the repository root (default: this file) |
| `workers` | Requests in parallel (default: 4) |
