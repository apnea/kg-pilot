# kgp/dygiepp:0.1.0
#
# DyGIE++ at github.com/dwadden/dygiepp commit
# 271a3b71c7c9d01a8c30dfaeae2f5e37d4337779 (2026-07-05), the pretrained SciERC
# model, and kgp_contract. Python 3.8.20, CPU-only PyTorch 1.6.0, AllenNLP 1.1.0.
#
# The image holds dependencies only. The component code is mounted at run time
# from stacks/dygiepp/ (contract/README.md, section 6).
#
# Build from the repository root, because the contract is copied in:
#   docker build -f images/dygiepp/Dockerfile -t kgp/dygiepp:0.1.0 .
#
# Why each version is what it is: ATTEMPT.md next to this file.

# ---------------------------------------------------------------------------
# The base SciBERT files the SciERC archive needs.
#
# The archive names allenai/scibert_scivocab_cased by hub name and AllenNLP
# 1.1.0 with transformers 3.0.2 fetches its config, vocabulary and weights from
# cdn.huggingface.co, a host that no longer resolves. The three files are kept
# here, at one hub revision, and the job script points the archive at them.
# weights.th of the archive overwrites every weight of this base model.
# ---------------------------------------------------------------------------
FROM python:3.8-slim AS scibert

ARG SCIBERT_REVISION=ddf0be025f8e432a1870e34811997ba6725bf04a
ADD --chmod=644 https://huggingface.co/allenai/scibert_scivocab_cased/resolve/${SCIBERT_REVISION}/config.json \
    /opt/models/scibert_scivocab_cased/config.json
ADD --chmod=644 https://huggingface.co/allenai/scibert_scivocab_cased/resolve/${SCIBERT_REVISION}/vocab.txt \
    /opt/models/scibert_scivocab_cased/vocab.txt
ADD --chmod=644 https://huggingface.co/allenai/scibert_scivocab_cased/resolve/${SCIBERT_REVISION}/pytorch_model.bin \
    /opt/models/scibert_scivocab_cased/pytorch_model.bin
RUN printf '%s\n' \
      "4746671d7cc7c9f50702c468575161745a5225707d75f4f73fb754eff9b8227a  /opt/models/scibert_scivocab_cased/config.json" \
      "f99aae27d5a572628760968078207b9d79ff241cc75de4b9e4323feabc61fd6b  /opt/models/scibert_scivocab_cased/vocab.txt" \
      "4311e231db1e463e673732800285f0851de2c84be50c13ba0fdd26229a7a3c5f  /opt/models/scibert_scivocab_cased/pytorch_model.bin" \
    | sha256sum -c -

# ---------------------------------------------------------------------------
# The model stack, in a virtual environment.
# ---------------------------------------------------------------------------
FROM python:3.8-slim AS build

# jsonnet is a declared dependency of AllenNLP 1.1.0. It ships no wheel for
# CPython 3.8, so it compiles from source.
RUN apt-get update \
    && apt-get install --yes --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

# Fetched at build time so that job containers run with --network none.
# download-r2.pytorch.org is where the PyTorch index now points; the wheel on
# PyPI is the 749 MB CUDA build.
ADD --chmod=644 https://download-r2.pytorch.org/whl/cpu/torch-1.6.0%2Bcpu-cp38-cp38-linux_x86_64.whl \
    /tmp/wheels/torch-1.6.0+cpu-cp38-cp38-linux_x86_64.whl
ADD --chmod=644 https://s3-us-west-2.amazonaws.com/ai2-s2-research/dygiepp/master/scierc.tar.gz \
    /opt/models/scierc.tar.gz
ADD --chmod=644 https://github.com/dwadden/dygiepp/archive/271a3b71c7c9d01a8c30dfaeae2f5e37d4337779.tar.gz \
    /tmp/dygiepp.tar.gz

# Checked against the sha256 sums recorded in ATTEMPT.md, so a replaced
# upstream file fails the build instead of silently changing the model.
RUN printf '%s\n' \
      "d78bdb0762b4821f8bbb25c5bedad9893a519436c80725ee760b204c0db75548  /tmp/wheels/torch-1.6.0+cpu-cp38-cp38-linux_x86_64.whl" \
      "a39b8eca438587fa17b102c47be9b128698e597686789986eb5a816e66b660c2  /opt/models/scierc.tar.gz" \
      "b465797c53b0f0200215faabbcadd30122e2a7b9ee403085d7ebe4a8a7fb9344  /tmp/dygiepp.tar.gz" \
    | sha256sum -c -

# DyGIE++ has no setup.py. The repository says to put its root on PYTHONPATH,
# so the package directory is copied as it is. dygie/tests is left out: it
# imports scripts/ that are not here.
RUN mkdir -p /opt/dygiepp \
    && tar -xzf /tmp/dygiepp.tar.gz -C /tmp --exclude='*/dygie/tests' \
    && mv /tmp/dygiepp-271a3b71c7c9d01a8c30dfaeae2f5e37d4337779/dygie /opt/dygiepp/dygie \
    && mv /tmp/dygiepp-271a3b71c7c9d01a8c30dfaeae2f5e37d4337779/LICENSE /opt/dygiepp/LICENSE.dygiepp \
    && rm -rf /tmp/dygiepp.tar.gz /tmp/dygiepp-271a3b71c7c9d01a8c30dfaeae2f5e37d4337779

ENV PIP_DISABLE_PIP_VERSION_CHECK=1

# What allennlp 1.1.0, allennlp-models 1.1.0 and transformers 3.0.2 declare as
# dependencies. Those three are installed without resolution below, so what
# they need is spelled out here. Pinned where a newer build would not load
# against numpy 1.19, or where only one version fits the stack.
COPY <<'EOF' /tmp/requirements.txt
# --- AllenNLP 1.1.0 declares ---
overrides==3.1.0
nltk==3.5
spacy==2.3.9
numpy==1.19.5
tensorboardX>=1.2
boto3>=1.14,<2.0
requests>=2.18
tqdm>=4.19
h5py==3.1.0
scikit-learn==0.24.2
scipy==1.5.4
pytest
jsonpickle
filelock>=3.0,<3.1
jsonnet==0.20.0

# --- allennlp-models 1.1.0 declares ---
conllu==4.1
word2number>=1.1
py-rouge==1.1
ftfy

# --- transformers 3.0.2 declares ---
# Its own pin, tokenizers==0.8.1.rc1, is no longer on PyPI. 0.8.1 final is.
tokenizers==0.8.1
packaging
regex==2020.11.13
sentencepiece!=0.1.92
sacremoses
EOF

# Everything else, at the versions of the first build that worked (2026-12-23).
# A freeze keeps a rebuild from picking up whatever PyPI has that day.
COPY <<'EOF' /tmp/constraints.txt
blis==0.7.11
boto3==1.37.38
botocore==1.37.38
catalogue==1.0.2
certifi==2026.11.20
charset_normalizer==3.5.3
click==8.1.8
conllu==4.1
cymem==2.0.11
exceptiongroup==1.3.2
filelock==3.0.12
ftfy==6.2.3
future==1.0.0
h5py==3.1.0
idna==3.15
iniconfig==2.1.0
jmespath==1.0.1
joblib==1.4.2
jsonpickle==4.1.4
murmurhash==1.0.15
nltk==3.5
numpy==1.19.5
overrides==3.1.0
packaging==26.2
plac==1.1.3
pluggy==1.5.0
preshed==3.0.12
protobuf==5.29.6
py-rouge==1.1
pytest==8.3.5
python-dateutil==2.9.0.post0
regex==2020.11.13
requests==2.32.4
s3transfer==0.11.5
sacremoses==0.1.1
scikit-learn==0.24.2
scipy==1.5.4
sentencepiece==0.2.0
six==1.17.0
spacy==2.3.9
srsly==1.0.7
tensorboardX==2.6.2.2
thinc==7.4.6
threadpoolctl==3.5.0
tokenizers==0.8.1
tomli==2.5.0
tqdm==4.70.1
typing-extensions==4.13.2
urllib3==1.26.20
wasabi==0.10.1
wcwidth==0.2.14
word2number==1.1
EOF

RUN --mount=type=cache,target=/root/.cache/pip \
    python -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-deps \
        transformers==3.0.2 allennlp==1.1.0 allennlp-models==1.1.0 \
    && /opt/venv/bin/pip install --constraint /tmp/constraints.txt \
        /tmp/wheels/torch-1.6.0+cpu-cp38-cp38-linux_x86_64.whl -r /tmp/requirements.txt \
    && rm -rf /tmp/requirements.txt /tmp/constraints.txt /tmp/wheels

# The contract library. stdlib only, so no dependencies.
COPY contract/ /opt/kgp/contract/
RUN --mount=type=cache,target=/root/.cache/pip \
    /opt/venv/bin/pip install --no-deps /opt/kgp/contract

# Fail the build here, not in a job, when the stack does not import or the
# model does not load and predict.
COPY <<'EOF' /tmp/smoke.py
import json

import dygie.data  # noqa: F401  registers the dataset reader
import dygie.models  # noqa: F401  registers the model
import dygie.predictors  # noqa: F401  registers the predictor
import kgp_contract
from allennlp.data import DatasetReader
from allennlp.models.archival import load_archive
from allennlp.predictors.predictor import Predictor

scibert = "/opt/models/scibert_scivocab_cased"
overrides = json.dumps(
    {
        "dataset_reader.token_indexers.bert.model_name": scibert,
        "model.embedder.token_embedders.bert.model_name": scibert,
    }
)
archive = load_archive("/opt/models/scierc.tar.gz", cuda_device=-1, overrides=overrides)
reader = DatasetReader.from_params(archive.config.duplicate()["dataset_reader"])
archive.model.eval()
predictor = Predictor.by_name("dygie")(archive.model, reader)
document = {
    "doc_key": "smoke",
    "dataset": "scierc",
    "sentences": [
        "We compare our method with baseline methods on the task of named entity recognition .".split(),
        "The method achieves an F1 score of 90 on the CoNLL dataset .".split(),
    ],
}
result = predictor.predict_instance(reader.text_to_instance(document))
assert not result.get("_FAILED_PREDICTION"), result
entities = [entity for sentence in result["predicted_ner"] for entity in sentence]
print("smoke prediction:", len(entities), "entities:", [entry[2] for entry in entities])
assert entities, "the SciERC model found no entity in two sentences about NER"
print("kgp_contract", kgp_contract.__version__, "imports in the image")
EOF
COPY --from=scibert /opt/models/scibert_scivocab_cased /opt/models/scibert_scivocab_cased
RUN PYTHONPATH=/opt/dygiepp /opt/venv/bin/python /tmp/smoke.py \
    && rm /tmp/smoke.py

# ---------------------------------------------------------------------------
# The image that runs.
# ---------------------------------------------------------------------------
FROM python:3.8-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/opt/dygiepp \
    PATH=/opt/venv/bin:$PATH \
    DYGIEPP_MODEL=/opt/models/scierc.tar.gz \
    TOKENIZERS_PARALLELISM=false \
    HOME=/tmp

COPY --from=build /opt/venv /opt/venv
COPY --from=build /opt/dygiepp /opt/dygiepp
COPY --from=build /opt/models/scierc.tar.gz /opt/models/scierc.tar.gz
COPY --from=scibert /opt/models/scibert_scivocab_cased /opt/models/scibert_scivocab_cased

# The runner passes the whole command line, which replaces CMD.
CMD ["python", "/work/extract.py", "--input", "/input/sentences.json", "--schema", "/input/schema.json", \
     "--output", "/output/assertions.jsonl"]
