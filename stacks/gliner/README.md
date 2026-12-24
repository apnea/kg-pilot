# stacks/gliner: coreferee, GLiNER NER, GLiNER-RelEx

Code mounted into job containers at `/work`. The dependencies live in the image
`kgp/gliner:0.1.0` (built from `images/gliner/Dockerfile`), the GLiNER weights
in the named volume `kgp_hf_cache`, the coreferee and spaCy weights in the
image. Contract version baked into the image: 1.2.0.

## What runs

| Role in the experiment file | Component name | Script | Writes |
|---|---|---|---|
| `coref` | `coreferee` | `coref.py` | `coref` rows |
| `ner` | `gliner-ner` | `ner.py` | `entity` rows |
| `rel` | `gliner-relex` | `rel.py` | `relation` rows |

**The split of work for RelEx.** There is no separate gliner-relex package: the
model class ships inside `gliner` (`UniEncoderSpanRelexGLiNER`, loaded with
`GLiNER.from_pretrained`), and it finds entities and relations together in one
forward pass. So `rel.py` uses the same package as `ner.py`, keeps the component
name `gliner-relex`, and emits only `relation` rows: the entity rows of the
stack come from `gliner-ner`. RelEx types each relation argument itself.
Upstream `ner` rows only supply a type when RelEx's own type is not a schema
label; with `--entities ner` the arguments are restricted to the upstream
`ner` spans and take their type from them.

## Build, warm up, run

Build from the repository root, because the contract is copied in. The
Makefile's `docker build -t kgp/gliner:0.1.0 images/gliner` cannot reach it;
the line has to become `-f images/gliner/Dockerfile .` (as it already is for
DyGIE++):

```bash
docker build -t kgp/gliner:0.1.0 -f images/gliner/Dockerfile .
docker volume create kgp_hf_cache
# once, with network access; downloads about 3.3 GiB into the volume
docker run --rm --user "$(id -u):$(id -g)" -v kgp_hf_cache:/hf_cache \
  -v "$PWD/stacks/gliner:/work:ro,z" kgp/gliner:0.1.0 python /work/warmup.py
```

`make warmup` (`kgp warmup`) does the second part. It first hands the cache
volume to the host user with a root one-shot, then runs `/work/warmup.py` as
the host user with a network, adding `--extra-model <id>` for every model an
experiment file names. Last it runs each component on the contract fixture
with no network. Jobs read the volume as the same user, so nothing in it is
root-owned.

One job container per paper, in the layout of contract README section 6. The
harness passes `--upstream` to every job and runs with `--network none`:

```bash
U="$(id -u):$(id -g)"; S="$PWD/schema/schema_v1.json"
P="$PWD/text/<paper_id>.sentences.json"

docker run --rm --user "$U" \
  -v "$PWD/stacks/gliner:/work:ro,z" -v "$P:/input/sentences.json:ro,z" \
  -v "$S:/input/schema.json:ro,z" -v "$PWD/out/job:/output:z" \
  kgp/gliner:0.1.0 python /work/coref.py --input /input/sentences.json \
  --schema /input/schema.json --output /output/assertions.jsonl

docker run --rm --user "$U" --gpus all \
  -v "$PWD/stacks/gliner:/work:ro,z" -v "$P:/input/sentences.json:ro,z" \
  -v "$S:/input/schema.json:ro,z" -v "$PWD/out/job:/output:z" \
  -v kgp_hf_cache:/hf_cache \
  kgp/gliner:0.1.0 python /work/ner.py --input /input/sentences.json \
  --schema /input/schema.json --output /output/assertions.jsonl \
  --model gliner-community/gliner_medium-v2.5 --threshold 0.5 --batch-size 8

docker run --rm --user "$U" --gpus all \
  -v "$PWD/stacks/gliner:/work:ro,z" -v "$P:/input/sentences.json:ro,z" \
  -v "$S:/input/schema.json:ro,z" -v "$PWD/out/job:/output:z" \
  -v "$PWD/out/upstream:/input/upstream:ro,z" -v kgp_hf_cache:/hf_cache \
  kgp/gliner:0.1.0 python /work/rel.py --input /input/sentences.json \
  --schema /input/schema.json --upstream /input/upstream \
  --output /output/assertions.jsonl
```

`--gpus all` is optional on both GLiNER scripts; without it they run on CPU.
`/input/upstream` holds `ner.assertions.jsonl` and `coref.assertions.jsonl` from
the two jobs before. `--user` keeps the output owned by the caller; the image
needs no root (`/hf_cache` is mode 1777, `HOME=/tmp`).

## Parameters

All three take the job arguments of `kgp_contract.job_parser` (`--input`,
`--output`, `--schema`, `--upstream DIR`, repeatable).

| Script | Parameter | Default | Meaning |
|---|---|---|---|
| `coref.py` | `--spacy-model` | `en_core_web_sm` | installed spaCy pipeline |
| | `--max-block-chars` | 400000 | prose is processed in blocks of this size; chains do not cross a block |
| `ner.py` | `--model` | `gliner-community/gliner_medium-v2.5` | any GLiNER NER model |
| | `--threshold` | 0.5 | minimum entity score |
| | `--batch-size` | 8 | sentences per model call (`--batch_size` also accepted) |
| `rel.py` | `--model` | `knowledgator/gliner-relex-large-v1.0` | a GLiNER RelEx model |
| | `--threshold` | 0.5 | minimum score for an entity to take part in a relation |
| | `--adjacency-threshold` | same as `--threshold` | minimum score for an entity pair to be scored |
| | `--relation-threshold` | 0.7 | minimum relation score |
| | `--batch-size` | 8 | sentences per model call |
| | `--entities` | `model` | `model`: RelEx finds its own spans; `ner`: only the upstream `ner` spans |
| | `--flat-entities` | off | drop overlapping entity spans, as `ner.py` does |
| both | `--device` | `auto` | `auto`, `cpu` or `cuda` |
| | `--dtype` | `fp32` | `fp32` or `fp16` weights |
| | `--download` | off | allow Hugging Face downloads; a job reads only the warmed cache |
| | `--with-descriptions` | off | prompt with each schema label's description instead of its name |

A switch takes a bare flag or a value (`--flat-entities`, `--flat-entities true`),
and every flag with a hyphen also accepts the underscore the runner makes of a
YAML key (`--relation_threshold`).

Thresholds: 0.5 is the library default and the model card's usage. On the
contract fixture `gliner_medium-v2.5` gives 17, 16, 13 and 11 entities at 0.3,
0.4, 0.5 and 0.6; below 0.5 the extra rows are noise ("counts", "evaluated",
"Forecast"), above it two plausible mentions are lost. RelEx's card recommends
an entity threshold of 0.3 to 0.5 and a relation threshold of 0.7 to 0.9; the
defaults sit at the ends of those ranges. Tuning on the dev paper decides.

## How the rows are made

- `coref.py`: every `abstract` and `prose` sentence goes into one spaCy
  document in file order, so a pronoun can look back (coreferee looks up to
  five sentences back). A row is written for each pronoun token
  (`pos_ == "PRON"`) in an in-scope sentence that has a full noun phrase before
  it in one of its chains: the chain's most specific mention, else the nearest
  earlier non-pronoun mention. coreferee names the head noun ("entropy"); the
  row takes the noun chunk around it ("Permutation entropy") without a leading
  determiner ("the method" becomes "method"). A pronoun in several chains gets
  one row, from the first chain that qualifies.
- `ner.py`: GLiNER scores whole words (split on whitespace by the library) and
  `inference()` returns character offsets; the row quotes
  `sentence[start:end]`, never a token string of its own. Edge punctuation,
  quotes and a wrapping bracket pair are trimmed off a span.
- `rel.py`: `predicate` is the schema label when the model's label is one, else
  `""`; `raw_predicate` is always the model's label. When upstream `coref` rows
  are present, an argument whose span matches a coref mention gets that row's
  antecedent in `subject_resolved` or `object_resolved`; `subject` and `object`
  stay as the sentence spells them.

On a CUDA out-of-memory error both GLiNER scripts halve the batch and retry
down to one sentence per call; the rows are the same. No run here ran out of
memory, so that path was exercised with a simulated error only.

## Weights

| Weights | Where | Size |
|---|---|---|
| GLiNER NER and RelEx models, plus the tokenizer and config files the loader reads (`microsoft/deberta-v3-base`) | named volume `kgp_hf_cache`, mounted at `/hf_cache` (`HF_HOME=/hf_cache`) | 3.31 GiB on disk |
| coreferee model `coreferee_model_en` 1.5.0 (commit `588bdb4` of its repository, SHA-256 pinned in the Dockerfile) | in the image: `site-packages/coreferee_model_en` | 102 MB |
| spaCy `en_core_web_sm` 3.8.0 (SHA-256 pinned in the Dockerfile) | in the image: `site-packages/en_core_web_sm` | 15 MB |

coreferee and spaCy are Python packages in `site-packages`; neither has a
setting that points at a cache directory, so their weights are baked in (the
accepted deviation). coreferee's own installer pip-installs a zip from the
`master` branch of its repository, which is why the Dockerfile pins the commit
and the hash instead. A job loads with `local_files_only=True`, so it never
downloads; after warm-up all three scripts run with `--network none`.

Models, pinned to these commits:

| Id | Backbone | Parameters | Size on disk | Licence |
|---|---|---|---|---|
| `gliner-community/gliner_medium-v2.5` at `88c3b98` | `microsoft/deberta-v3-base` | 209M | 1.56 GiB | Apache-2.0 |
| `knowledgator/gliner-relex-large-v1.0` at `4aedc92` | `microsoft/deberta-v3-large` | 467M | 1.75 GiB | Apache-2.0 |

Other ids: the base English NER model is `urchade/gliner_base` (209M,
`microsoft/deberta-v3-base`, CC-BY-NC-4.0, the v0 release named in the
experiment files before); the current large English NER model is
`gliner-community/gliner_large-v2.5` (459M, `microsoft/deberta-v3-large`);
`urchade/gliner_large-v2.1` is the previous large one. The smaller relation
model is `knowledgator/gliner-relex-base-v1.0` (`microsoft/deberta-v3-base`,
0.9 GB). Only the two pinned ids were downloaded and run.

## PyTorch, and why 2.14.1 from the CUDA 12.6 index

The card is a GTX 1070: Pascal, compute capability 6.1. Inside the image with
`--gpus all`:

```
torch.__version__ = 2.14.1+cu126
torch.version.cuda = 12.6
torch.cuda.get_arch_list() = ['sm_50', 'sm_60', 'sm_70', 'sm_75', 'sm_80', 'sm_86', 'sm_90']
device_name(0) = NVIDIA GeForce GTX 1070
device_capability(0) = (6, 1)
matmul ok: a 1024x1024 product ran on the card
```

Pascal is compiled as `sm_60`; a 6.1 card runs those binaries. 2.14 is the
last release with a CUDA 12.6 wheel (PyTorch 2.15 release notes: from 2.15
only CUDA 13.2 and 13.4 wheels are published, and they need Turing, `sm_75`,
or newer; "Maxwell, Pascal and Volta GPUs ... should stay on 2.14"). A CUDA
build also runs on CPU when no GPU is passed, so one image serves both.

The newest wheel was tried too, under Python 3.12 on the same card: `torch`
2.16.0 from PyPI is `2.16.0+cu132`, lists
`['sm_75', 'sm_80', 'sm_86', 'sm_90', 'sm_100', 'sm_120']`, warns that "NVIDIA
GeForce GTX 1070 with CUDA capability sm_61 is not compatible", and a matmul
on the card fails with "CUDA error: no kernel image is available for execution
on the device".

## Measured

All on `kgp/gliner:0.1.0` (id `3a14f4f2aa28`, contract 1.2.0), 2026-12-24, with
other agents using the machine. Image: 11.35 GB by `docker image inspect`
(PyTorch with its CUDA libraries 6.73 GB, the other packages 381 MB, coreferee
and spaCy weights 122 MB). Build: 24 min 57 s with the downloads (about 3.4 GB
at 3 to 4.6 MB/s, then 6 min to export the layers), 12 to 13 min with a warm
pip cache, 7 s when only the contract changed. Warm-up from an empty volume:
14 min 35 s wall (14 min 18 s of downloads, 3.3 GiB at about 3.9 MB/s, then
16 s of checks), exit 0, no partial file left.

The tables hold two runs of the throughput check: the first with 3404 MiB of
the card already taken by other processes, the second with about 4230 MiB
taken, so the GPU columns show both baselines.

Contract fixture (6 in-scope sentences). Rows were read back on the host with
`kgp_contract.read_assertions` against the fixture and `schema_min.json`:

| Script | Device | Load s | Inference s | Rows |
|---|---|---|---|---|
| `coref.py` | CPU | 0.5 | 0.02 | 2 `coref` |
| `ner.py` | CPU | 4.3 | 0.26 | 13 `entity` |
| `ner.py` | GPU | 4.1 | 0.14 | 13 `entity` |
| `rel.py` | CPU | 7.2 | 0.85 | 18 `relation` |
| `rel.py` | GPU | 6.4 | 0.23 | 18 `relation` |

CPU and GPU give the same rows; scores differ by less than 5e-6. What they
found: `coref.py` links "it" (S0003) to "Permutation entropy" (S0002) and "It"
(S0007) to "method" (S0006). `ner.py` at 0.5: 13 entities, among them "time
series" (Dataset), "logistic maps", "noisy sinusoids", "sunspot counts"
(Dataset), "delay tau" (Parameter); "Permutation entropy" comes out as
Parameter. `rel.py`: 18 relations, among them "embedding dimension" --
parameter-of --> "permutation entropy" (0.95) and "It" -- evaluated-on -->
"logistic maps" (1.00) with `subject_resolved` "method"; also nested
duplicates ("Permutation entropy" and "entropy") and "We" as an argument.
`--flat-entities` gives 12 rows, `--entities ner` 3, `--with-descriptions` 12.

Throughput: a copy of the fixture with its in-scope sentences repeated, 199
sentences of which 194 in scope, run as the s1 chain (RelEx with both upstream
files). GPU memory is `nvidia-smi --query-gpu=memory.used` sampled every
0.2 s on the host; the card has 8192 MiB.

| Script | Device | Inference s | s per sentence | Rows | GPU MiB, baseline -> peak | PyTorch peak allocated |
|---|---|---|---|---|---|---|
| `coref.py` | CPU | 0.70 | 0.0036 | 72 `coref` | (no GPU) | |
| `coref.py` | `--gpus all` | 0.71 | 0.0036 | 72 `coref` | 3404 -> 3406, 4230 -> 4239 | |
| `ner.py` | CPU | 6.69, 7.08 | 0.035 | 437 `entity` | (no GPU) | |
| `ner.py` | GPU | 1.19, 1.71 | 0.006, 0.009 | 437 `entity` | 3404 -> 4476, 4237 -> 5315 | 859 MiB |
| `rel.py` | CPU | 26.52, 26.57 | 0.137 | 681 `relation` | (no GPU) | |
| `rel.py` | GPU | 2.91, 4.06 | 0.015, 0.021 | 681 `relation` | 3404 -> 5458, 4237 -> 6296 | 1881 MiB |

Model load adds 0.5 to 7 s per container. No run ran out of memory: the
largest peak leaves about 1.9 GiB of the 8192 MiB card even on the busier
second run. With `--dtype fp16` on the GPU: `ner.py` peak 4562 MiB (no lower),
`rel.py` peak 4480 MiB (PyTorch peak 942 MiB), same row counts. For ten papers
the CPU is enough: a 200-sentence paper costs about 34 s of CPU inference.

Offline: after warm-up every script exits 0 with `--network none`, on CPU
(fixture) and with `--gpus all` (199-sentence copy), with the same rows.

## What surprised me

- `jackboyla/gliner-relex` is gone (PyPI and GitHub return 404). RelEx now
  lives in the `gliner` package with `knowledgator/gliner-relex-*` weights.
- Hugging Face's Xet chunk downloader stalled on this link: 1.2 GB fetched, 67
  MB written, in four minutes. With `HF_HUB_DISABLE_XET=1` the plain CDN path
  ran at 3.8 MB/s per file. The image and `warmup.py` both set it.
- `gliner_medium-v2.5` stores its weights three times (`pytorch_model.bin`,
  `model.fp16.safetensors`, `model.bf16.safetensors`). The hub library refuses
  a partial snapshot when loading offline, so warm-up fetches all three.
- With label descriptions (`--with-descriptions`) RelEx's typing on the
  fixture looked better than with bare label names (12 rows, "Permutation
  entropy" a Concept, no "We" or "m" as an argument). One synthetic sentence is
  no evidence; try it on the dev paper.
