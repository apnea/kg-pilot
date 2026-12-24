# kg-pilot harness. `make help` lists targets. Recipe tabs are required.

EXP           ?= s1
PAPERS        ?=
EXPS          ?= s1,s2,s3
GPUS          ?=
COMPOSE_ENV   := $(if $(wildcard .env),--env-file .env,)
PAPERS_ARG    := $(if $(PAPERS),--papers $(PAPERS),)
GPUS_ARG      := $(if $(GPUS),--gpus,)
EXPS_ARG      := $(if $(EXPS),--exp $(EXPS),)
PAPER         ?=
SHEET         ?=
PAPER_ARG     := $(if $(PAPER),--paper $(PAPER),)

# Images we build. Bump the tag when the Dockerfile or its pins change.
CORENLP_IMAGE ?= kgp/corenlp:4.6.0
GLINER_IMAGE  ?= kgp/gliner:0.1.0
DYGIEPP_IMAGE ?= kgp/dygiepp:0.1.0

.PHONY: help env test lint format setup services-up services-down services-ps images \
        warmup parse run graph stats score grading sanity decide smoke clean-cache \
        scope gold-import

help: ## List targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  %-16s %s\n", $$1, $$2}'

env: ## Create the host Python environment (uv, Python 3.12)
	uv sync

setup: env images warmup ## Environment, images and model weights

test: ## Run every test
	uv run pytest

lint: ## ruff check, then ruff format --check
	uv run ruff check .
	uv run ruff format --check .

format: ## Apply ruff format and safe fixes
	uv run ruff format .
	uv run ruff check --fix .

services-up: ## Start the GROBID and CoreNLP containers
	docker compose $(COMPOSE_ENV) up -d

services-down: ## Stop the service containers
	docker compose $(COMPOSE_ENV) down

services-ps: ## Show the service containers
	docker compose $(COMPOSE_ENV) ps

images: ## Build the three images we own (GROBID is pulled, not built)
	docker build -t $(CORENLP_IMAGE) images/corenlp
	docker build -t $(GLINER_IMAGE) -f images/gliner/Dockerfile .
	docker build -t $(DYGIEPP_IMAGE) -f images/dygiepp/Dockerfile .

warmup: ## Download model weights once into their volume
	uv run kgp warmup

parse: ## PDFs in corpus/ and standin/ to sentences in text/
	uv run kgp parse

run: ## One experiment end to end: make run EXP=s1 [PAPERS=a,b] [GPUS=1]
	uv run kgp run --exp $(EXP) $(PAPERS_ARG) $(GPUS_ARG)

graph: ## Build the graph files for an experiment
	uv run kgp graph --exp $(EXP) $(PAPERS_ARG)

scope: ## Scope file and marking sheet for one paper (PAPER=<id>)
	uv run kgp-eval scope $(PAPER_ARG)

gold-import: ## Check a filled sheet and write gold/<id>.gold.csv (SHEET=path)
	uv run kgp-eval gold-import --sheet $(SHEET)

stats: ## Graph statistics for an experiment
	uv run kgp-eval stats --exp $(EXP)

score: ## Score an experiment against the gold files in gold/
	uv run kgp-eval score --exp $(EXP)

grading: ## A seeded sample of each stack's facts, one sheet to grade (EXPS=s1,s2,s3)
	uv run kgp-eval grading $(EXPS_ARG)

sanity: ## The three sanity queries on an experiment's graph
	uv run kgp-eval sanity --exp $(EXP)

decide: ## Apply the pre-registered decision rule
	uv run kgp-eval decide $(EXPS_ARG)

smoke: ## Stand-in papers through every stack; prints a pass/fail table
	bash scripts/smoke.sh

clean-cache: ## Drop the per-stage cache (text/ and out/ stay)
	rm -rf cache
