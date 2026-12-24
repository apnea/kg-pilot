# DyGIE++ stack (component `dygiepp`)

One trained model does named entity recognition and relation extraction, so this
component fills the `ner` and the `rel` role of an experiment and writes
`entity` rows and `relation` rows to one file. The model is the SciERC model of
[dygiepp](https://github.com/dwadden/dygiepp). The contract is
`contract/README.md`, sections 2 and 6.

## Image

| Item | Value |
|---|---|
| Image | `kgp/dygiepp:0.1.0` |
| Image id | `67bc813cda00` |
| Size | 3.21 GB as `docker images` reports it |
| Size of the files inside | about 1.8 GB: `/opt/venv` 913 MB, `/opt/models` 836 MB |
| Python | 3.8.20 |
| Build | `docker build -f images/dygiepp/Dockerfile -t kgp/dygiepp:0.1.0 .` from the repository root |

The build needs the repository root as its context, because the Dockerfile
copies `contract/` in. The first build took 9 min 06 s, most of it downloads
at about 1 MB/s. The SciBERT files added 4 min 05 s of download. A rebuild
with everything in the build cache took 1 min 12 s.

The image is self-contained. The last step of its build loads the model and
predicts on two sentences.

## Run

This is the line of the acceptance check, with the paths of section 6 of the
contract:

```bash
docker run --rm --network none --user "$(id -u):$(id -g)" \
  -v "$PWD/text/<paper_id>:/input:ro,z" \
  -v "$PWD/out/s3/<paper_id>:/output:z" \
  -v "$PWD/stacks/dygiepp:/work:ro,z" \
  kgp/dygiepp:0.1.0 \
  python /work/extract.py --input /input/sentences.json \
    --schema /input/schema.json --output /output/assertions.jsonl
```

- `/input` holds `sentences.json` and `schema.json`, as section 6 of the
  contract lays it out. `/output` is empty and writable.
- `--network none` works: every file the model needs is in the image.
- `--user` makes the output file belong to the calling user. Docker on this
  host is not rootless; without it the file is owned by root.
- Every bind mount carries `z`. This host runs SELinux enforcing.
- Exit 0 is success, also when the paper yields no row. Exit 2 means a row broke
  the contract (`kgp_contract.finish`). Exit 1 means the model failed.

Options after the standard ones:

| Option | Default | Meaning |
|---|---|---|
| `--max-tokens N` | 500 | Cut the in-scope sentences, in order, into documents of at most N tokens. `0` sends the whole paper as one document |
| `--scibert DIR` | `/opt/models/scibert_scivocab_cased` | Where the archive finds the base SciBERT files |
| `--model FILE` | `/opt/models/scierc.tar.gz` | The model archive |
| `--label-map FILE` | `label_map.json` next to the script | SciERC labels mapped to schema labels |
| `--dataset NAME` | `scierc` | The dataset name the model was trained on |

The script writes one line to stderr with the timings and the peak memory.

## What the script does

1. Takes the in-scope sentences (`kgp_contract.is_in_scope`), in file order. A
   sentence with one token is skipped with a warning: the model cannot take it.
2. Tokenises them with spaCy's English tokenizer, keeping character offsets. A
   hyphen that touches both its neighbours is left inside its word
   (`real-world`), as in the SciERC data.
3. Cuts the sentences into documents of at most 500 tokens. See "Memory".
4. Runs the model on each document and maps its token spans back to character
   offsets. A surface form is always a slice of its sentence.
5. Maps the labels with `label_map.json` and ends with `kgp_contract.finish`.

It writes no `coref` rows. The model does predict coreference clusters
(`predicted_clusters`); nothing uses them yet.

## Pinned versions

| Package | Version | Why |
|---|---|---|
| dygiepp | commit `271a3b71c7c9d01a8c30dfaeae2f5e37d4337779`, 2026-07-05 | latest commit of the default branch |
| python | 3.8.20 | AllenNLP 1.1.0 asks for `>=3.6.1`. The README of dygiepp says 3.7 |
| torch | 1.6.0+cpu | AllenNLP 1.1.0 asks for `>=1.6.0,<1.7.0` |
| allennlp, allennlp-models | 1.1.0 | `requirements.txt` of dygiepp |
| transformers | 3.0.2 | AllenNLP 1.1.0 asks for `>=3.0,<3.1` |
| tokenizers | 0.8.1 | transformers 3.0.2 asks for `0.8.1.rc1`, which is not on PyPI |
| overrides | 3.1.0 | AllenNLP 1.1.0 pins it |
| spacy | 2.3.9 | AllenNLP 1.1.0 asks for `>=2.1.0,<2.4` |
| numpy | 1.19.5 | loads with every wheel above |
| scipy, scikit-learn, h5py | 1.5.4, 0.24.2, 3.1.0 | of the same time as the rest |
| jsonnet | 0.20.0 | AllenNLP 1.1.0 asks for `>=0.10.0`; compiled from source |
| kgp-contract | 1.1.1 | `contract/`, installed with `--no-deps` |

`pip freeze` inside the image lists 58 packages. The Dockerfile pins each of
them.

pandas, beautifulsoup4, lxml, python-Levenshtein and optuna from
`requirements.txt` are not installed. `dygie/` imports none of them.

## Model files

| File in the image | Source | sha256 |
|---|---|---|
| `/opt/models/scierc.tar.gz` (414 MB) | `https://s3-us-west-2.amazonaws.com/ai2-s2-research/dygiepp/master/scierc.tar.gz`, HTTP 200 on 2026-12-23 | `a39b8eca438587fa17b102c47be9b128698e597686789986eb5a816e66b660c2` |
| `/opt/models/scibert_scivocab_cased/config.json` | `huggingface.co/allenai/scibert_scivocab_cased`, revision `ddf0be025f8e432a1870e34811997ba6725bf04a` | `4746671d7cc7c9f50702c468575161745a5225707d75f4f73fb754eff9b8227a` |
| `.../vocab.txt` | same | `f99aae27d5a572628760968078207b9d79ff241cc75de4b9e4323feabc61fd6b` |
| `.../pytorch_model.bin` (442 MB) | same | `4311e231db1e463e673732800285f0851de2c84be50c13ba0fdd26229a7a3c5f` |

The SciBERT files are in the image because the archive names the model by hub
name and AllenNLP 1.1.0 downloads its base weights from
`cdn.huggingface.co`, a host that no longer exists. `weights.th` in the archive
overwrites every weight of the base model when it loads.

## Label map

The labels are those of the checkpoint's vocabulary. A mapped label that the
schema file given to the job does not have is left empty, so a job with a
smaller schema still passes the contract.

| SciERC label | Kind | Schema label | Subject of the row | Reason |
|---|---|---|---|---|
| Task | entity | Task | | same meaning |
| Method | entity | Method | | same meaning |
| Metric | entity | Metric | | same meaning |
| Material | entity | Dataset | | "Data, datasets, resources, Corpus, Knowledge base" |
| OtherScientificTerm | entity | Concept | | scientific term that fits no other class |
| Generic | entity | "" | | "not themselves informative" |
| USED-FOR | relation | used-for | first span | the model reports "first span USED-FOR second span" |
| EVALUATE-FOR | relation | evaluated-on | second span | in SciERC the first span is the setting and the second is what is evaluated: `accuracy` EVALUATE-FOR `parser` |
| EVALUATE-FOR, first span typed Metric | relation | measured-by | second span | the setting is a metric |
| COMPARE | relation | compared-with | first span | symmetric |
| HYPONYM-OF | relation | "" | | "first is a type of second". `variant-of` may be meant for it; not decided here |
| FEATURE-OF | relation | "" | | "first is a feature of second". Too broad for `parameter-of` |
| PART-OF | relation | "" | | no whole-part relation in the schema |
| CONJUNCTION | relation | "" | | coordination, not a claim |

Definitions: SciERC annotation guideline,
<https://nlp.cs.washington.edu/sciIE/annotation_guideline.pdf>. Directions: the
brat annotations in `sciERC_raw.tar.gz` from the same site.

`raw_predicate` always holds the SciERC label, for the mapped and the unmapped
rows alike. The relation labels are upper case (`USED-FOR`).

The schema fixture `schema_min.json` has no `measured-by`, so there a
Metric-first `EVALUATE-FOR` comes out with an empty `predicate`.

## Measurements

Inside the image, `--network none`, 16 CPUs of which torch used 10 threads,
2026-12-24. "Load" is the model load, paid once per paper. Peak RSS is what the
script reports for itself. Other agents were building on the machine at the
time; the ranges are that load.

| Input | Documents | Rows | Load | Predict | Per sentence | Peak RSS | Wall |
|---|---|---|---|---|---|---|---|
| `standin_00.sentences.json`: 6 in-scope sentences, 75 tokens | 1 | 23 | 5.0 to 5.6 s | 0.1 to 0.2 s | 0.019 to 0.032 s | 1,555 MB | 6.5 to 7.2 s |
| 200 sentences, 2,498 tokens, `--max-tokens 0` | 1 | 769 | 5.1 to 6.1 s | 4.4 to 6.2 s | 0.022 to 0.031 s | 8,362 to 8,470 MB | 10.8 to 13.8 s |
| same, `--max-tokens 1000` | 3 | 769 | 5.1 s | 4.2 s | 0.021 s | 3,428 MB | 10.6 s |
| same, `--max-tokens 500` (default), three runs | 6 | 769 | 5.1 to 5.6 s | 4.0 to 5.3 s | 0.020 to 0.027 s | 2,109 to 2,127 MB | 10.5 to 12.4 s |
| same, `--max-tokens 250` | 11 | 769 | 5.1 s | 3.6 s | 0.018 s | 1,556 MB | 9.9 s |

The 200-sentence input is the fixture's six in-scope sentences repeated to 200.
All four budgets gave the same 769 rows with the same scores to four decimals,
and the two default runs were byte-identical.

### Memory

Peak memory grows faster than the document length: doubling the token budget
from 500 to 1000 raised the part above the fixed 1.5 GB from 0.6 GB to 1.9 GB.
The coreference module of the model compares every kept span of a document with
every other one. That is why the default cuts a paper into documents of at most
500 tokens, which is close to the length of the SciERC training documents
(abstracts). The README of dygiepp says the same and suggests five sentences.

On this input the document context changed nothing measurable: each of the 23
distinct rows has the same score at all 33 or 34 places its sentence occurs.
So the cut changed no row here. Whether it changes rows on a real paper was not
measured.

### Acceptance check

On the fixture, with `schema_min.json`:

```
dygiepp: 6 sentences in 1 document(s), 23 rows, model load 5.6s, prediction 0.2s (0.032s per sentence), 6.4s in total, peak RSS 1555 MB
wrote 23 rows to /output/assertions.jsonl (14 entity, 9 relation, 0 coref)
exit=0
```

On the host, `kgp_contract.read_assertions` accepted the file with the
sentences and the schema, and every surface form equalled the text at its
offsets.

## What surprised us

- The checkpoint does not load as published. It needs the base SciBERT files,
  and the host they came from is gone (section "Model files").
- `pip install allennlp==1.1.0` cannot resolve today: `tokenizers==0.8.1.rc1`
  is not on PyPI.
- The documented command only works because of `--use-dataset-reader`. The
  predictor's `predict_json` raises `NotImplementedError` in AllenNLP 1.1.0.
- DyGIE++ repeats relations. When a sentence keeps fewer spans than the longest
  sentence of its document, its pruner fills the spare slots with a copy of one
  span, and the relation decode does not mask them. On the fixture this gave
  four identical rows. The script drops exact repeats.
- `EVALUATE-FOR` points from the setting to the thing evaluated, the opposite
  of what the label suggests. Mapping it straight wrote `evaluated-on` rows
  backwards.
- The predictor runs the model with gradient tracking on. Switching it off
  took the peak memory of the whole 200-sentence input from 13.1 GB to 8.4 GB.
- The fixture has six in-scope sentences, not eight.

## Not verified

- Behaviour on a parsed paper. No `sentences.json` from GROBID existed when
  this was written. A hand-written page with Greek letters, an 80-word sentence
  and formula-like strings gave 38 valid rows.
- Quality of the rows: nothing here compares them with gold.
- SciSpaCy as the tokenizer, which the README of dygiepp suggests for
  scientific text. spaCy's plain English tokenizer is used instead.
- The entity definitions were read as quoted in a search result. The guideline
  PDF itself was not opened.
