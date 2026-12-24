# Architecture

How the pilot is wired: the pipeline, the three stacks, the packaging, the
contract that every component speaks, and the evaluation flow. The normative
text for every file format is `contract/README.md`; this document shows the
shapes.

---

## 1. End to end

One paper goes in; canonical triples and two graph files come out. Every box
is either a long-lived service container, a job container that runs once per
paper, or a function in the host harness.

```mermaid
flowchart TB
    PDF["corpus/ and standin/<br>PDF files"]

    subgraph SVC["long-lived service containers, 127.0.0.1 only"]
        GROBID["GROBID 0.9.1-crf<br>POST /api/processFulltextDocument<br>segmentSentences=1"]
        CORENLP["CoreNLP 4.6.0<br>OpenIE, one sentence per request"]
    end

    subgraph JOBS["job containers, one paper per run, --rm, --network none"]
        COREF["coreferee<br>coref rows"]
        NER["gliner-ner<br>entity rows"]
        RELEX["gliner-relex<br>relation rows"]
        DYGIE["dygiepp<br>entity + relation rows"]
        OIE["openie host component<br>OpenIE triples + rule table + NER typing"]
    end

    subgraph CLEANUP["host harness"]
        CANON["kgp.canonical<br>normalize, alias table, merge"]
        GRAPH["kgp.graph<br>triples, entities, GraphML, RDF"]
    end

    PDF --> GROBID
    GROBID -->|"TEI XML"| TEI["kgp.parse + kgp.tei<br>parse rules, kinds, sentence ids"]
    TEI --> SENT["text/&lt;paper_id&gt;.sentences.json"]
    SENT --> COREF
    SENT --> NER
    SENT --> RELEX
    SENT --> DYGIE
    SENT -->|"HTTP"| OIE
    OIE <-->|"HTTP"| CORENLP
    COREF --> CRO
    NER --> ERO
    RELEX --> RRO
    DYGIE --> DRO
    OIE --> ORO
    CRO["coref rows"] --> CANON
    ERO["entity rows"] --> CANON
    RRO["relation rows"] --> CANON
    DRO["entity + relation rows"] --> CANON
    ORO["relation rows"] --> CANON
    CANON --> OUT["out/&lt;exp&gt;/triples.parquet<br>entities.parquet<br>graph.graphml, graph.ttl"]
    GRAPH --> OUT
```

## 2. The three stacks, stage by stage

One experiment file (`experiments/<name>.yaml`) names the component for each
role. A component that fills two roles runs once.

```mermaid
flowchart TB
    IN["in-scope sentences of one paper"]

    subgraph S1["s1: GLiNER + RelEx, all Python"]
        C1["coreferee<br>coref rows"] --> N1["gliner-ner<br>entity rows"] --> R1["gliner-relex<br>relation rows<br>(needs ner, coref)"]
    end
    subgraph S2["s2: Stanford OpenIE, rule-based"]
        N2["gliner-ner<br>typing only"] --> O2["CoreNLP OpenIE<br>token spans to characters,<br>rule table, unmapped kept as raw"]
    end
    subgraph S3["s3: DyGIE++, trained on SciERC"]
        D3["dygiepp<br>entity + relation rows in one pass"]
    end

    IN --> C1
    IN --> N2
    IN --> D3
    N1["gliner-ner"] --> R1
    R1 --> UNION["out/&lt;exp&gt;/assertions.parquet"]
    O2 --> UNION
    D3 --> UNION
    N2 -.->|"typing"| O2
```

## 3. Packaging and runtime

Four images and one host environment. Job images hold dependencies only;
component code is mounted read-only from `stacks/<name>/`, so editing code
never rebuilds an image. All mounts carry the `z` flag (SELinux enforcing).

```mermaid
flowchart TB
    subgraph HOST["host: Fedora 45, Python 3.12 in .venv (uv)"]
        KGPK["kgp: warmup, parse, run, graph"]
        KGPE["kgp-eval: scope, gold-import, score,<br>stats, sanity, grading, decide"]
    end

    subgraph DKR["docker"]
        subgraph SVC["services, 127.0.0.1, restart unless-stopped"]
            G["kgpilot-grobid<br>grobid/grobid:0.9.1-crf, 1.72 GB<br>:8070"]
            C["kgpilot-corenlp<br>kgp/corenlp:4.6.0, 1.38 GB<br>:9000"]
        end
        subgraph JOB["job containers"]
            J1["kgp/gliner:0.1.0, 11.3 GB<br>torch 2.14.1+cu126 (sm_60)"]
            J2["kgp/dygiepp:0.1.0, 3.21 GB<br>torch 1.6 cpu"]
        end
        V["volume kgp_hf_cache<br>3.3 GiB of weights"]
    end

    KGPK -->|"HTTP, ports from .env"| G
    KGPK -->|"HTTP"| C
    KGPK -->|"docker run --rm --network none<br>--user host, mounts :z"| J1
    KGPK -->|"docker run"| J2
    V -->|"read at job time"| J1
    KGPK --> J1V["writes: warm-up hands the<br>volume to the host user"]
    J1V --> V
```

## 4. The contract: one interface, three row kinds

Every component reads the same three inputs and writes the same output
through `kgp_contract`. The library validates every row against the sentence
text and the schema before the file is written; exit code 2 means a broken
row, any other non-zero code means a crash.

```mermaid
flowchart LR
    subgraph INP["/input, read-only"]
        S["sentences.json<br>paper, sections, sentences"]
        SCH["schema.json<br>8 entity labels, 8 relation labels"]
        UP["upstream/<br>role.assertions.jsonl"]
    end
    COMP["component script<br>kgp_contract.job_parser<br>load_job_inputs"]
    OUTP["/output/assertions.jsonl"]
    S --> COMP
    SCH --> COMP
    UP --> COMP
    COMP --> OUTP
    OUTP --> VAL["runner validates, stamps stack,<br>stores parquet in the stage cache"]
```

An assertions row has exactly nineteen keys. Three kinds of row:

| `record_type` | Carries | Written by |
|---|---|---|
| `entity` | `subject` surface text + type, optional character offsets | NER components |
| `relation` | subject, predicate (schema label or `""`), `raw_predicate` (always the component's own label), object, types, score, optional resolved mentions | relation components |
| `coref` | mention, antecedent, `object_sent_id` | the coreference component |

Rules a row cannot break: surface text is an exact substring of its
sentence; offsets, when present, are checked against the sentence; labels
come from the schema; `raw_predicate` is never empty on a relation row.

## 5. Cache key and stored forms

A stage's output is stored at
`cache/<component>/<version>/<config-hash>/<input-hash>/`, where `version`
is the image id plus a hash of the mounted code, `config-hash` covers the
component's parameters and the schema file, and `input-hash` covers the
input file and every upstream file the component read. Parsing happens once.
Changing one stage recomputes that stage and everything after it.

The harness writes, per experiment: `assertions.parquet` (all rows, stack
stamped), `sentences.parquet` (per-sentence scope and row counts),
`triples.parquet` and `entities.parquet` (canonical), `graph.graphml`,
`graph.ttl`, and `run_report.json` (per stage and paper: seconds, GPU peak,
exit code, stderr tail).

## 6. Evaluation flow

```mermaid
flowchart TB
    subgraph GOLD["gold: two papers, human-marked"]
        SCOPE["gold/&lt;id&gt;.scope.txt"]
        GC["gold/&lt;id&gt;.gold.csv"]
    end
    subgraph SYS["system: per stack"]
        TR["out/&lt;exp&gt;/triples.parquet"]
        EN["out/&lt;exp&gt;/entities.parquet"]
        RR["out/&lt;exp&gt;/run_report.json"]
    end
    SCOPE --> SHEET["kgp-eval scope<br>gold/sheets/&lt;id&gt;.xlsx with drop-downs"]
    SHEET -->|"human marks"| GI["make gold-import<br>validates, strips sentence text"] --> GC
    TR --> GRADE["kgp-eval grading<br>seeded sample sheet"]
    GRADE -->|"human grades"| SC["kgp-eval score<br>strict and lenient P/R/F1,<br>Wilson intervals, graded precision"]
    GC --> SC
    EN --> ST["kgp-eval stats"]
    TR --> ST
    TR --> SA["kgp-eval sanity<br>SPARQL checked against pandas"]
    SC --> DE["kgp-eval decide<br>gate, strict relation F1,<br>non-overlapping intervals,<br>else cost then health"]
    RR --> DE
```

Decisions already fixed in code: matching is one to one inside a sentence,
greedy on token overlap; every precision, recall and F1 carries a 95% Wilson
interval; two stacks are separable only when their intervals for strict
relation F1 do not overlap; otherwise the report says "no detectable
difference" and the choice falls to cost, then maintenance health. The
grading sheet is a seeded sample (up to 80 labelled and 30 raw edges per
stack), because the union of everything is about 20,000 rows over ten
papers.

## 7. What runs where, in one table

| Component | Kind | Image / process | Script | Reads | Writes |
|---|---|---|---|---|---|
| `coreferee` | job | `kgp/gliner:0.1.0` | `/work/coref.py` | sentences | coref rows |
| `gliner-ner` | job | `kgp/gliner:0.1.0` | `/work/ner.py` | sentences, schema, `model`, `threshold` | entity rows |
| `gliner-relex` | job | `kgp/gliner:0.1.0` | `/work/rel.py` | sentences, schema, upstream `ner`, `coref` | relation rows |
| `dygiepp` | job | `kgp/dygiepp:0.1.0` | `/work/extract.py` | sentences, schema | entity + relation rows |
| `openie` | host | CoreNLP service + `stacks/openie/relation_rules.csv` | — | sentences, upstream `ner` | relation rows (mapped or `raw/`) |
| cleanup, graph | host function | — | — | relation and entity rows | triples, entities, GraphML, RDF |
