# DyGIE++ image: what was tried

Log for `images/dygiepp/Dockerfile` (`kgp/dygiepp:0.1.0`). Written as the work
happened, on 2026-12-23 and 2026-12-24 (UTC). Each entry says what was run and
what came back.

Time box: 3 h, started 2026-12-23T23:32:17Z, due 2026-12-24T02:32:17Z. The
acceptance check passed at 2026-12-24T00:12:51Z with the map of that moment, and
again at 00:19Z with the final script.

## 1. What the sources say

### 1.1 Latest commit

- Repository: <https://github.com/dwadden/dygiepp>
- Latest commit on the default branch: `271a3b71c7c9d01a8c30dfaeae2f5e37d4337779`,
  committer date 2026-07-05T12:25:19-07:00, "Merge pull request #129 from
  Jah-yee/master". The commit before it is a typo fix (2026-06-30); before
  that, 2024-06-18.
- Evidence: `git clone https://github.com/dwadden/dygiepp.git` then
  `git log -1 --format='%H %cI %s'` printed
  `271a3b71c7c9d01a8c30dfaeae2f5e37d4337779 2026-07-05T12:25:19-07:00 Merge pull request #129 from Jah-yee/master`.
- 714 commits in total.
- Source archive used in the image:
  `https://github.com/dwadden/dygiepp/archive/271a3b71c7c9d01a8c30dfaeae2f5e37d4337779.tar.gz`,
  HTTP 200, 268,830 bytes, sha256
  `b465797c53b0f0200215faabbcadd30122e2a7b9ee403085d7ebe4a8a7fb9344`.
  `diff -rq` of its `dygie/` directory against the git checkout at that commit
  printed nothing.

### 1.2 What it pins

There is no `setup.py` at that commit. The pins are in `requirements.txt`:

```
allennlp==1.1.0
allennlp_models==1.1.0
pandas==0.25.2
beautifulsoup4==4.8.1
lxml
python-Levenshtein
optuna>=2.1.0
```

Python, PyTorch, transformers, spaCy and numpy are not named there. The README
says `conda create --name dygiepp python=3.7`. The rest comes from AllenNLP's
own metadata on PyPI (`https://pypi.org/pypi/allennlp/1.1.0/json`,
`.../allennlp-models/1.1.0/json`, read 2026-12-23):

| Package | Constraint | Who declares it |
|---|---|---|
| python | `>=3.6.1` | allennlp 1.1.0 |
| torch | `>=1.6.0,<1.7.0` | allennlp 1.1.0 |
| overrides | `==3.1.0` | allennlp 1.1.0 |
| spacy | `>=2.1.0,<2.4` | allennlp 1.1.0 |
| transformers | `>=3.0,<3.1` | allennlp 1.1.0 |
| numpy | unpinned | allennlp 1.1.0 |
| jsonnet | `>=0.10.0`, not on Windows | allennlp 1.1.0 |
| filelock | `>=3.0,<3.1` | allennlp 1.1.0 |
| tokenizers | `==0.8.1.rc1` | transformers 3.0.2 |

allennlp-models 1.1.0 declares `conllu==4.1`, `word2number>=1.1`,
`py-rouge==1.1`, `nltk`, `ftfy`.

The package itself (`dygie/`) imports none of pandas, beautifulsoup4, lxml,
python-Levenshtein or optuna; those serve the scripts in `scripts/data/`. A
grep of the `import` lines in `dygie/` is the evidence. So the image leaves
them out.

### 1.3 Installation instructions and known problems

- README, "Dependencies": `conda create --name dygiepp python=3.7`,
  `pip install -r requirements.txt`, `conda develop .` (puts the repo root on
  `PYTHONPATH`).
- README, "Updates", October 2023, by the author: "AllenNLP ... has been
  archived and is not actively maintained. Due to changes to various software
  packages, the unavailability of older versions, following the instructions
  under dependencies now raises errors when trying to install DyGIE++."
- README links jsonnet trouble to <https://github.com/allenai/allennlp/issues/2779>.
- README, "Caveat" under "Making predictions": models trained with
  coreference "need to make predictions on a whole document at once. This can
  cause memory issues." It suggests documents of five sentences.
- README, training section: "The coreference code will break on sentences with
  only a single token."
- Issues whose title says "install"
  (`https://api.github.com/search/issues?q=repo:dwadden/dygiepp+install+in:title`):
  total count 2.
  - [#112](https://github.com/dwadden/dygiepp/issues/112), closed, 2023-05-24,
    "Dependency conflicts cause broken environment when installing by
    instructions in README".
  - [#76](https://github.com/dwadden/dygiepp/issues/76), closed, 2021-10-18,
    "Installing Spacy model manually".
  Their bodies were not read; the titles and dates come from the API result.
- The repository's own `Dockerfile` starts from
  `pytorch/pytorch:1.6.0-cuda10.1-cudnn7-devel`, uses conda and Python 3.7,
  and the README calls it "not officially supported".

### 1.4 Pretrained SciERC model

Both answer as of 2026-12-23 (`curl -I`):

| URL | Status | Bytes | Last-Modified |
|---|---|---|---|
| `https://s3-us-west-2.amazonaws.com/ai2-s2-research/dygiepp/master/scierc.tar.gz` | 200 OK | 434,598,982 | 2020-09-20 |
| `https://s3-us-west-2.amazonaws.com/ai2-s2-research/dygiepp/master/scierc-lightweight.tar.gz` | 200 OK | 434,593,528 | 2020-09-20 |

The full model is the one this step uses: `experiments/s3.yaml` says
DyGIE++ resolves coreference internally, and the full SciERC model is the one
trained with coreference propagation on.

sha256 of `scierc.tar.gz`:
`a39b8eca438587fa17b102c47be9b128698e597686789986eb5a816e66b660c2`.

### 1.5 Prediction command, input, output

README, "Making predictions":

```
allennlp predict pretrained/scierc.tar.gz <input.jsonl> \
    --predictor dygie --include-package dygie --use-dataset-reader \
    --output-file <output.jsonl> --cuda-device 0 --silent
```

Input: one JSON object per line, one document per object
(`dygie/data/dataset_readers/dygie.py`, `document.py`):

```
{"doc_key": "paper-id", "dataset": "scierc", "sentences": [["Token", ...], [...]]}
```

`sentences` holds tokens, not text. The reader does not tokenize. `dataset`
must equal the dataset name the model was trained on, which selects the label
namespaces `scierc__ner_labels` and `scierc__relation_labels`.

Output, one JSON object per line (`Document.to_json` in `document.py`):

- `predicted_ner`, per sentence: `[start, end, label, raw_score, softmax_score]`
- `predicted_relations`, per sentence: `[start1, end1, start2, end2, label, raw_score, softmax_score]`
- `predicted_clusters`: lists of `[start, end]`

`start` and `end` are token offsets into the whole document, `end` inclusive.
On a `RuntimeError` the predictor does not fail; it writes the document with
`"_FAILED_PREDICTION": true` instead.

### 1.6 SciERC labels

The repository code does not define them; they live in the checkpoint's
vocabulary. Section 3.5 has them.

## 2. Attempts

### Attempt 1: python:3.8-slim, wheels except jsonnet

- Run: `docker build --progress=plain -f images/dygiepp/Dockerfile -t kgp/dygiepp:0.1.0 .`
  from the repository root, 2026-12-23T23:47:32Z to 23:56:38Z (9 min 06 s).
- Result: `build exit=1`. The build got through every install and failed in the
  last step, the import test:
  `ModuleNotFoundError: No module named 'dygie'`.
- Cause: a mistake in the Dockerfile. It moved the package directory to
  `/opt/dygiepp/dygiepp`, so its name was `dygiepp`, not `dygie`. The next
  attempt moves it to `/opt/dygiepp/dygie`.
- What worked, from the build log:
  - Three downloads in parallel: the torch wheel in 322.5 s, the SciERC
    checkpoint in 374.6 s, the source archive in 3.3 s. The network gave about
    1 MB/s per download.
  - The sha256 checks printed `OK` for all three.
  - `jsonnet==0.20.0` compiled from source in 38 s.
  - `cymem`, `murmurhash` and `preshed` had no cp38 wheel at the versions pip
    picked and compiled from source in 2 s, 1 s and 7 s.
  - pip printed the expected conflict and nothing else:
    `transformers 3.0.2 requires tokenizers==0.8.1.rc1, but you have tokenizers 0.8.1 which is incompatible.`
  - `kgp-contract` installed with `--no-deps`.

### Attempt 2: the SciBERT files, the path fix, a version freeze, a load test

- Run: same command, 2026-12-23T23:58Z to 2026-12-24T00:03Z. Changes to the
  Dockerfile:
  - A second stage `scibert` with `config.json`, `vocab.txt` and
    `pytorch_model.bin` of `allenai/scibert_scivocab_cased`, at hub revision
    `ddf0be025f8e432a1870e34811997ba6725bf04a`, checked by sha256.
  - The package directory moved to `/opt/dygiepp/dygie`.
  - A constraints file with every version of attempt 1.
  - The import test replaced by a test that loads the model and predicts.
- Result: `build exit=1`, in the last step:

  ```
  File "/opt/venv/lib/python3.8/site-packages/allennlp/predictors/predictor.py", line 208, in _json_to_instance
      raise NotImplementedError
  ```

- Everything before it worked. The SciBERT download took 245.3 s and its three
  sha256 checks printed `OK`. pip re-ran from its cache in 69.8 s. The model
  loaded.
- Cause: `Predictor.predict_json` of AllenNLP 1.1.0 goes through
  `_json_to_instance`, which the base class leaves as `NotImplementedError`.
  `DyGIEPredictor` does not override it. The documented command works because
  `--use-dataset-reader` makes `allennlp predict` read instances with the
  dataset reader and call `predict_instance` on them.
- Fix: the job script and the build test build the instance with the dataset
  reader and call `predict_instance`, as the command does.

### Attempt 3: the fix of attempt 2

- Run: same command, 2026-12-24T00:04:20Z to 00:05:32Z (1 min 12 s, all
  downloads from the build cache).
- Result: `build exit=0`. The load test printed
  `smoke prediction: 6 entities: ['Generic', 'Generic', 'Task', 'Generic', 'Metric', 'Material']`
  and `kgp_contract 1.1.1 imports in the image`.
- Image: `kgp/dygiepp:0.1.0`, id `67bc813cda00`, 3.21 GB as `docker images`
  reports it.

This is the Dockerfile in the repository. It builds.

## 3. Findings made while building

### 3.1 The checkpoint does not load as published

`config.json` inside `scierc.tar.gz` names
`allenai/scibert_scivocab_cased` in two places: the dataset reader's
`token_indexers.bert` and the model's `embedder.token_embedders.bert`, both of
type `pretrained_transformer_mismatched` with `max_length: 512`. The archive
holds `weights.th` (468,140,201 bytes) and `vocabulary/`, and no tokenizer or
base-model files.

AllenNLP 1.1.0 loads the base model by that name: `cached_transformers.get`
calls `AutoModel.from_pretrained(model_name)`, then `Model._load` overwrites
every parameter with `weights.th` through `load_state_dict`, which is strict.
transformers 3.0.2 fetches the weights from `https://cdn.huggingface.co/allenai/scibert_scivocab_cased/pytorch_model.bin`.
On 2026-12-23 that host does not resolve (`curl: (6) Could not resolve host:
cdn.huggingface.co`). The `config.json` and `vocab.txt` addresses under
`s3.amazonaws.com/models.huggingface.co` still answer 200.

So the base files have to be in the image and the archive has to be pointed at
them. `Params.from_file` accepts dotted keys in its `overrides` string, so the
job script passes

```
{"dataset_reader.token_indexers.bert.model_name": "/opt/models/scibert_scivocab_cased",
 "model.embedder.token_embedders.bert.model_name": "/opt/models/scibert_scivocab_cased"}
```

A local directory without `pytorch_model.bin` is not an option: transformers
3.0.2 raises `EnvironmentError: Error no file named ['pytorch_model.bin', ...]
found in directory` (read in its `modeling_utils.py`). The base weights are
therefore in the image although `weights.th` replaces all of them.

The hub files, read 2026-12-23:

| File | Bytes | sha256 |
|---|---|---|
| `config.json` | 385 | `4746671d7cc7c9f50702c468575161745a5225707d75f4f73fb754eff9b8227a` |
| `vocab.txt` | 222,296 | `f99aae27d5a572628760968078207b9d79ff241cc75de4b9e4323feabc61fd6b` |
| `pytorch_model.bin` | 442,301,670 | `4311e231db1e463e673732800285f0851de2c84be50c13ba0fdd26229a7a3c5f` |

The hub revision has no `tokenizer.json`. AllenNLP asks for a fast tokenizer.
The load test of attempts 2 and 3 shows that transformers 3.0.2 builds one from
`vocab.txt` alone.

### 3.2 transformers 3.0.2 cannot be installed with resolution

Its pin `tokenizers==0.8.1.rc1` is not on PyPI. PyPI lists `0.8.0` and `0.8.1`
and nothing else in the 0.8 line, so `pip install allennlp==1.1.0` cannot
resolve. The image installs `transformers==3.0.2`, `allennlp==1.1.0` and
`allennlp-models==1.1.0` with `--no-deps` and lists what they declare in
`requirements.txt`, with `tokenizers==0.8.1`.

### 3.3 The CPU wheel of PyTorch

`download.pytorch.org` answers `403` for the wheel; `download-r2.pytorch.org`
answers 200. The PyPI wheel of `torch==1.6.0` is 748,809,200 bytes and carries
CUDA; the CPU wheel is 154,593,116 bytes, sha256
`d78bdb0762b4821f8bbb25c5bedad9893a519436c80725ee760b204c0db75548`.

### 3.4 The other items from the brief

- `overrides`: AllenNLP 1.1.0 pins `overrides==3.1.0` itself. Installed as such.
- numpy: `1.19.5` loads with spacy 2.3.9, thinc 7.4.6, scipy 1.5.4,
  scikit-learn 0.24.2, h5py 3.1.0 and torch 1.6.0. `h5py 3.1.0` is the last
  version that declares `numpy>=1.17.5` for Python 3.8; later ones want a newer
  numpy than the spaCy 2.3 wheels were built against.
- pandas: not installed. `dygie/` does not import it.
- Python 3.8, not the 3.7 of the README: AllenNLP 1.1.0 declares
  `requires_python >=3.6.1`; the cp38 torch wheel exists; pip resolved the
  whole set on 3.8.20. In `python:3.8-slim`, `python -m compileall -q` on a
  copy of `contract/kgp_contract` printed nothing, and `import extract,
  kgp_contract` printed `kgp_contract 1.1.0 imports on 3.8.20`. The build test
  imports the contract in the image too.
- Long inputs: the archive sets `max_length: 512` on the indexer and the
  embedder. In AllenNLP 1.1.0 the indexer cuts a long sentence into segments
  of that many wordpieces and the embedder runs each segment and joins the
  representations (`_fold_long_sequences`, `_unfold_long_sequences`). No
  sentence splitting is needed in the job script.
- Failed predictions: `DyGIEPredictor.predict_instance` catches `RuntimeError`
  and returns the document with `"_FAILED_PREDICTION": true`. The job script
  checks that flag and exits 1.

### 3.5 SciERC labels, read from the checkpoint

`vocabulary/scierc__ner_labels.txt`, in order; the empty first line is the
null label:

```
(empty)
OtherScientificTerm
Method
Generic
Task
Material
Metric
```

`vocabulary/scierc__relation_labels.txt`:

```
(empty)
USED-FOR
CONJUNCTION
EVALUATE-FOR
HYPONYM-OF
FEATURE-OF
PART-OF
COMPARE
```

The relation labels are upper case. sha256 of the two files:
`b3cbdd5983f8da668c45704124590a9e06fa05dc3ad0984aa2c02e85530c173e`
(ner) and `e00eb5567d029c528596ec82d7384428d6c32ce7ea388fcd5a3953445d291600`
(relation).

What the labels mean comes from the SciERC annotation guideline
(<https://nlp.cs.washington.edu/sciIE/annotation_guideline.pdf>, also Appendix
A of <https://aclanthology.org/D18-1360.pdf>). Both were read as quoted in a
web search result on 2026-12-23, not fetched directly.

- Task: "Applications, problems to solve, systems to construct."
- Method: "Methods, models, systems to use, or tools, components of a system, frameworks."
- Metric: "Metrics, measures, or entities that can express quality of a system/method."
- Material: "Data, datasets, resources, Corpus, Knowledge base."
- OtherScientificTerm: "Phrases that are a scientific term but do not fall into any of the above classes."
- Generic: "General terms or pronouns that may refer to a entity but are not themselves informative".
- Relations: "4 asymmetric relation types (Used-for, Feature-of, Hyponym-of,
  Part-of), together with 2 symmetric relation types (Compare, Conjunction)".

Which span is which was read from two places.

1. The gold fixture of the repository,
   `dygie/tests/fixtures/scierc_article.json`, stores
   `[start1, end1, start2, end2, label]` with token offsets into the document:
   - `dimensionality reduction and density estimation algorithm` USED-FOR
     `unsupervised learning of object intrinsic representation`
   - `low dimensional manifold` FEATURE-OF `parameterized object state`
   - `method` USED-FOR `intrinsic object structure`

   The brat file of that abstract (`raw_data/CVPR_2003_18_abs.ann`, see 2)
   has `Arg1='method'`, `Arg2='intrinsic object structure'`. So the first span
   of the JSON is `Arg1`, the second is `Arg2`.
2. The raw annotations, `http://nlp.cs.washington.edu/sciIE/data/sciERC_raw.tar.gz`,
   HTTP 200, 3,369,626 bytes, 500 `.ann` files. Relation counts: USED-FOR
   2,437; COREF 1,675; CONJUNCTION 583; HYPONYM-OF 477; EVALUATE-FOR 454;
   PART-OF 270; FEATURE-OF 264; COMPARE 234. Directions, `Arg1` to `Arg2`:
   - USED-FOR: Method to Task in 354 cases, of a sample of 400.
     `approach` [Generic] USED-FOR `statistical generation` [Task].
   - EVALUATE-FOR: the first span is the setting, the second is what is
     evaluated. `accuracy` [Metric] EVALUATE-FOR `parser` [Method]; `run time`
     [Metric] EVALUATE-FOR `full unification` [Task]; `live closed captions`
     [Material] EVALUATE-FOR `system` [Generic]. In the first 400 relations of
     that label, Metric is the first span in at least 173 and Material in at
     least 87 (the five most common type pairs; pairs beyond them were not
     counted).
   - HYPONYM-OF: `Lucy` [Method] HYPONYM-OF `English understanding system`
     [Method]: the first is a type of the second.
   - FEATURE-OF: `feedback` FEATURE-OF `discourse`: the first is a feature of
     the second.
   - PART-OF: `component` PART-OF `multi-component architecture`.
   - COMPARE: symmetric.

That gives the map in `stacks/dygiepp/label_map.json`:

| SciERC label | Schema label | Subject of the row | Why |
|---|---|---|---|
| Task | Task | | same meaning |
| Method | Method | | same meaning |
| Metric | Metric | | same meaning |
| Material | Dataset | | "Data, datasets, resources" |
| OtherScientificTerm | Concept | | the catch-all for scientific terms |
| Generic | "" | | "not themselves informative" |
| USED-FOR | used-for | first span | first is used for second |
| EVALUATE-FOR | evaluated-on | second span | first is the setting, second is what is evaluated |
| EVALUATE-FOR, first span typed Metric | measured-by | second span | the setting is a metric |
| COMPARE | compared-with | first span | symmetric |
| HYPONYM-OF | "" | | "first is a type of second". The schema's `variant-of` may be meant for it; not decided here |
| FEATURE-OF | "" | | "first is a feature of second". Too broad for `parameter-of` |
| PART-OF | "" | | no whole-part relation in the schema |
| CONJUNCTION | "" | | coordination, not a claim |

The first version of the map sent `EVALUATE-FOR` straight to `evaluated-on`
with the first span as subject. The fixture then came out as `synthetic
datasets` evaluated-on `sample entropy`, the reverse of the schema's meaning.
The raw data settled it. A mapped label that the schema file handed to the job
does not know is left empty, so the job passes the contract with a smaller
schema.

### 3.6 DyGIE++ repeats relations

On the fixture the model returned `[20, 21, 14, 14, 'EVALUATE-FOR', 26.4083, 1.0]`
three times, and `[20, 21, 16, 17, 'EVALUATE-FOR', 19.0186, 1.0]` three times.
The cause is in `dygie/models/entity_beam_pruner.py`: when a sentence keeps
fewer spans than the longest sentence of the document, the pruner fills the
spare slots with a copy of one span ("Fill all masked indices with largest top
index"). `_predict_sentence` in `dygie/models/relation.py` masks only the
second index, so each spare slot emits the relations of that span once more.
The copies are exact. The job script drops exact repeats. That took the fixture
from 27 rows to 23.

### 3.7 Memory grows with the document length

The coreference module compares every kept span of a document with every other
one. On the 200-sentence input (2,498 tokens), peak RSS of the script:

| `--max-tokens` | Documents | Peak RSS | Prediction |
|---|---|---|---|
| 0 (whole paper) | 1 | 8,362 MB | 4.4 s |
| 1000 | 3 | 3,428 MB | 4.2 s |
| 500 | 6 | 2,109 and 2,127 MB | 4.0 s |
| 250 | 11 | 1,556 MB | 3.6 s |

The model load is 5.1 s in each case. All four gave the same 769 rows with the
same scores to four decimals.

So the script cuts the in-scope sentences, in order, into documents of at most
500 tokens by default. `--max-tokens 0` sends the whole paper. The README of
dygiepp suggests five sentences for the same reason.

On this input the document context changed nothing measurable: each of the 23
distinct rows has the same score at all 33 or 34 places its sentence occurs,
in the whole-paper run as well.

### 3.8 The predictor keeps gradients on

`DyGIEPredictor.predict_instance` calls the model without `torch.no_grad()`.
With gradients switched off in the job script, peak RSS on the whole 200-sentence
input went from 13,115 and 13,805 MB to 8,362 MB, and on the default budget
from 3,179 MB to 2,109 MB. The rows did not change. The realistic page of
section 5.4 went from 3,967 MB to 2,476 MB, but the hyphen join of section 3.9
went in between those two runs, so the two changes cannot be told apart there.

### 3.9 spaCy splits hyphenated words, SciERC does not

spaCy 2.3 splits `real-world` into `real - world`. The model then produced
mentions such as `-world data` and `-II error rate`. The SciERC data keeps
such words whole: the gold fixture has `non-rigid` and `particle-filter` as
single tokens. The job script joins a hyphen that touches both its neighbours.
After that the realistic page gave `Type-II error rate` and `real-world data`,
and no surface form started or ended with a hyphen.

### 3.10 Docker on this host

`docker info` shows `/var/lib/docker` as root and no `rootless` option, and
`name=selinux` is on. A file written by container root came out owned by root;
with `--user "$(id -u):$(id -g)"` it came out owned by the user. So the run
line carries `--user`, and every bind mount carries `z`.

## 4. Wheel check before building

Script: `curl https://pypi.org/pypi/<name>/<version>/json`, filter file names
for `cp38` and `x86_64`. Run 2026-12-23.

| Package | cp38 Linux wheel | Note |
|---|---|---|
| torch 1.6.0 (PyPI) | yes | but 748,809,200 bytes: the CUDA build |
| torch 1.6.0+cpu | yes | `download-r2.pytorch.org`, 154,593,116 bytes |
| numpy 1.19.5 | yes | |
| spacy 2.3.9 | yes | |
| thinc 7.4.1 | yes | pip resolved to 7.4.6, also a wheel |
| blis 0.4.1 | yes | blis 0.2.4 has none; spaCy 2.3.9 needs `blis>=0.4.0`; pip resolved to 0.7.11 |
| preshed 3.0.9 | yes | pip resolved to 3.0.12, no wheel, built in 7 s |
| transformers 3.0.2 | pure | |
| tokenizers 0.8.1 | yes | `tokenizers==0.8.1.rc1` does not exist on PyPI; only 0.8.0 and 0.8.1 do |
| jsonnet 0.16.0, 0.17.0, 0.18.0, 0.20.0 | none | compiles from source, 38 s |
| scipy 1.5.4, scikit-learn 0.24.2, h5py 3.1.0 | yes | |
| pandas 0.25.2 | yes | not needed |

The PyTorch CPU index (`https://download.pytorch.org/whl/torch_stable.html`,
HTTP 200) lists the wheel, but its own path
`https://download.pytorch.org/whl/torch-1.6.0%2Bcpu-cp38-cp38-linux_x86_64.whl`
answers `403`. The `href` in the index points at `download-r2.pytorch.org`,
which answers 200.

## 5. Checks

All run on 2026-12-24. "Host" is the harness environment, `.venv/bin/python`
of Python 3.12.16, called directly so that nothing was synced.

### 5.1 Build

`docker build --progress=plain -f images/dygiepp/Dockerfile -t kgp/dygiepp:0.1.0 .`
from the repository root: `build exit=0` (attempt 3).

### 5.2 Acceptance check: the fixture, `--network none`

```
docker run --rm --network none --user "$(id -u):$(id -g)" \
  -v /tmp/opencode/kgp/a5/run/in:/input:ro,z -v /tmp/opencode/kgp/a5/run/out:/output:z \
  -v "$PWD/stacks/dygiepp:/work:ro,z" kgp/dygiepp:0.1.0 \
  python /work/extract.py --input /input/sentences.json --schema /input/schema.json \
    --output /output/assertions.jsonl
```

`run/in` holds copies of `contract/tests/fixtures/standin_00.sentences.json`
and `schema_min.json`. It printed:

```
dygiepp: 6 sentences in 1 document(s), 23 rows, model load 5.0s, prediction 0.1s (0.019s per sentence), 5.8s in total, peak RSS 1555 MB
wrote 23 rows to /output/assertions.jsonl (14 entity, 9 relation, 0 coref)
exit=0
```

`wall 6.54 s`. The fixture has six in-scope sentences by
`kgp_contract.scope_ids`, not eight.

A last run at 00:25Z, after every edit and with other agents loading the
machine, gave `model load 5.6s, prediction 0.2s (0.032s per sentence)`, `peak
RSS 1555 MB`, `wall 7.20 s`, `exit=0`, and the same 23 rows.

On the host, `kgp_contract.read_assertions(path, sentences=sentence_index(doc),
schema=schema)` accepted the file, every row had the keys of `ROW_KEYS` in
order, `validate_rows` returned `[]`, all 23 rows were distinct, and every
surface form equalled the sentence text at its offsets.

### 5.3 The larger input

The fixture's six in-scope sentences repeated to 200 sentences (2,265 words,
2,498 tokens with the image's tokenizer), same command with `big/in`. Two runs
at the default budget:

```
dygiepp: 200 sentences in 6 document(s), 769 rows, model load 5.1s, prediction 4.0s (0.020s per sentence), 9.8s in total, peak RSS 2109 MB
dygiepp: 200 sentences in 6 document(s), 769 rows, model load 5.1s, prediction 4.0s (0.020s per sentence), 9.7s in total, peak RSS 2127 MB
```

`wall 10.46 s` and `10.47 s`. The two output files were byte-identical. The
host check accepted all four budgets. Section 3.7 has the other budgets.

A third run at 00:25Z, after every edit, gave `prediction 5.3s (0.027s per
sentence)`, `peak RSS 2118 MB`, `wall 12.36 s`, and a file byte-identical to
the two above. The whole-paper run of the same minute gave `prediction 6.2s`,
`peak RSS 8470 MB`, `wall 13.80 s`.

`docker run ... python -c "import torch, os; ..."` in the image printed
`torch 1.6.0+cpu | threads 10 | cuda False | cpus visible 16`.

### 5.4 A realistic page

No `sentences.json` from GROBID existed. A hand-written page of 11 in-scope
sentences (295 tokens) with Greek letters, an 80-word sentence, formula-like
strings, abbreviations and typographic quotes, same command with `real/in`:

```
WARNING dygiepp: robust_00-S0007 has 1 token(s) and is skipped: DyGIE++ needs at least 2
dygiepp: 10 sentences in 1 document(s), 38 rows, model load 5.1s, prediction 1.3s (0.132s per sentence), 7.0s in total, peak RSS 2476 MB
exit=0
```

The host check accepted it. No row came from its out-of-scope section. Five
rows had non-ASCII surface text.

### 5.5 Tests and lint on the host

- `.venv/bin/python -m pytest contract/tests tests/test_dygiepp_script.py -q`:
  48 passed, 14 of them in `tests/test_dygiepp_script.py`.
- `.venv/bin/ruff check stacks/dygiepp tests/test_dygiepp_script.py`:
  `All checks passed!`
- `.venv/bin/ruff format --check` on the same paths: already formatted.
- `ruff check .` over the whole repository reported errors in other agents'
  files at the time (`stacks/gliner/warmup.py` among them), none in mine.
- `python -m compileall -q` and one import of `kgp_contract` on Python 3.8.20
  inside `python:3.8-slim`: section 3.4.

### 5.6 The image carries what it claims

`sha256sum` inside the image printed the four hashes of section 1.4 and 3.1.
`pip freeze` inside the image lists 58 packages; each version is pinned in the
Dockerfile. `python -V` printed `Python 3.8.20`.

## 6. What was not verified

- Behaviour on a parsed paper. Nothing from GROBID ran through the image.
- Quality of the rows. Nothing here compares them with gold, and the SciERC
  model is out of its field on these papers.
- The entity definitions were read as quoted in a search result. The guideline
  PDF was not opened.
- The type counts of section 3.5 come from the first 400 relations of each
  label, not from all of them.
- `docker images` says 3.21 GB; `du` inside the image sums to about 1.8 GB.
  Why they differ was not looked into.
- Whether `--max-tokens` changes any row on a real paper. On the synthetic
  input it changes none.
- SciSpaCy as the tokenizer, which the README of dygiepp suggests for
  scientific text.
- Whether the image builds from an empty build cache in one go. The three
  builds above shared one cache mount.

## 7. What to try with more time

- Run a GROBID-parsed paper through the image and look at the rows.
- Try SciSpaCy 0.2.5 with `en_core_sci_sm`; check that it coexists with
  spaCy 2.3.9 before adding it.
- Decide `HYPONYM-OF` and `FEATURE-OF` once `schema/schema_v1.json` has
  definitions for `variant-of` and `parameter-of`.
- Write `coref` rows from `predicted_clusters`, or fill `subject_resolved`,
  if the graph should use the model's coreference.
- Strip a leading or trailing quotation mark from a predicted span. The
  realistic page gave `“fill-and-diamond” variant`.
- A root `.dockerignore`, so that a root-context build does not send `.venv`
  (801 MB) to the builder.
