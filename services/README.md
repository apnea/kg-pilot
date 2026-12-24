# Services

Two long-lived containers the harness calls over HTTP (contract/README.md, section 7).
GROBID turns a PDF into TEI XML. Stanford CoreNLP turns sentences into OpenIE triples.
Everything below was measured on this host on 2026-12-24.

## Start and stop

From the repository root:

```bash
make services-up      # docker compose up -d
make services-down    # docker compose down
make services-ps
```

Build the CoreNLP image once, before the first start. Compose does not build it:

```bash
docker build -t kgp/corenlp:4.6.0 images/corenlp   # make images builds the other images too
```

Ports come from `GROBID_PORT` (8070) and `CORENLP_PORT` (9000) in `.env`. Both are
published on 127.0.0.1 only. `http://localhost:<port>` works.

Check both services with a real request each:

```bash
python3 services/check_services.py   # one PASS or FAIL line per service; exit 0 only if both pass
```

| | GROBID | CoreNLP |
|---|---|---|
| Image | `grobid/grobid:0.9.1-crf` | `kgp/corenlp:4.6.0` (ours, `images/corenlp/`) |
| Size in `docker images` | 1.72 GB | 1.38 GB |
| Start-up to first 200 | 14 to 15 s | 4 to 5 s |
| Heap | `-Xmx8g`, from `JAVA_OPTS` in compose | `-Xmx8g`, in the image command |
| Licence | Apache-2.0 | GPL-3.0 |

## GROBID

```bash
curl -s http://127.0.0.1:8070/api/version
curl -s --form input=@standin/2312.00964v3.pdf --form segmentSentences=1 \
    http://127.0.0.1:8070/api/processFulltextDocument -o paper.tei.xml
```

- `POST /api/processFulltextDocument` takes `multipart/form-data` with one PDF part named
  `input`. The answer is TEI XML. `PUT` gives the same answer as `POST`. `GET` gives 405.
  A request with no file gives 400. A part with another name gives 500 with a Java
  null-pointer message.
- `GET /api/version` answers `{"version":"0.9.1","revision":"0.9.1"}`.
- `GET /api/isalive` answers 200 `true` once the models are loaded, 503 before that.
  It is the compose health check. `GET /api/health` adds the list of loaded models.
- The documentation lists 204 for a PDF with nothing to extract and 503 when all ten
  engines are busy (retry after a few seconds). Neither was provoked here.

### Sentence segmentation

Sentence elements are off by default. `segmentSentences=1` turns them on. Counts for
`standin/2312.00964v3.pdf` (15 pages):

| Request | `<p>` | `<s>` | `<figure>` | `<formula>` | `<ref type="bibr">` | `<listBibl>` |
|---|---|---|---|---|---|---|
| no parameter | 64 | 0 | 6 | 12 | 44 | 1 |
| `segmentSentences=1` | 70 | 241 | 6 | 12 | 44 | 1 |

With `segmentSentences=1`:

- Every `<p>` contains `<s>` elements and nothing else. The paragraph text is its
  sentences joined with a space. No text sits outside the sentences.
- Of the 241 sentences, 216 are body prose, 9 are the abstract, 15 are figure captions
  and 1 is the acknowledgement.
- The 44 citation calls stay inside their sentence. A client removes them.
- No `<formula>` is inside a sentence. The 12 sit outside paragraphs.
- Figure captions get a `<p>` inside `<figDesc>` only with this flag. That is the
  difference between 64 and 70 paragraphs.

Other parameters, measured on the same PDF:

- `teiCoordinates=<element>`, repeatable, adds `@coords="page,x,y,w,h;..."`. Off by
  default. `teiCoordinates=s` puts coordinates on all 241 sentences.
- `generateIDs=1` adds `xml:id` to 423 elements. The ids are random on every request.
  Without the flag 48 elements already carry random ids. The rest of the document is the
  same from request to request. Do not use a GROBID id as a key.
- `consolidateHeader` defaults to 0, not to 1 as the documentation says. The TEI header
  records the request in `<label type="parameters">`, and a request without the parameter
  shows `consolidateHeader=0`. With `=1` only that label changed.
- `consolidateCitations=1` (default 0) queries Crossref. On this paper, which has 30
  references, two runs took 101 s and 152 s and returned different files. Leave it off.
- `includeRawCitations=1` and `includeRawAffiliations=1` add the raw strings and no
  paragraph. `includeRawCopyrights=1` adds one `<p>`, in `teiHeader`, not in the body.
- `includeDiscardedText=1` is not in the documentation, only in the source. It brings back
  text the layout model threw away: 14 extra paragraphs, 12 of them inside `<figure>`.
- `start` and `end` select pages. The first page is 1 and both are included.
  `start=3&end=5` gave 24 paragraphs and 70 sentences.

### Latency

| | |
|---|---|
| `make services-up` to `/api/isalive` 200 | 13.9 s, 15.1 s |
| First request after start-up | 13.3 s |
| Same PDF, warm, median of 5 | 1.56 s |
| Resident memory, idle and during the request | 3.2 GiB, 4.1 GiB |

The image sets no heap size. Its start script has an empty `DEFAULT_JVM_OPTS` and reads
`JAVA_OPTS`, so compose sets `JAVA_OPTS=-Xmx8g`. With nothing set, the JVM reported a
maximum heap of 16 GB, a quarter of the host RAM. The GROBID documentation recommends
4 GB for full-text requests and 6 to 8 GB for parallel batches.

The first request after start-up is slow because the models warm up. Send one small PDF
first, or allow for it.

## CoreNLP

```bash
curl -s -H 'Content-Type: text/plain; charset=utf-8' \
    --data-binary 'The method was evaluated on sunspot data.' \
    'http://127.0.0.1:9000/?annotators=tokenize,ssplit,pos,lemma,depparse,natlog,openie&outputFormat=json'
```

- `POST /` with the text as the body and the properties in the query string: single
  parameters as above, or one URL-encoded JSON object in `properties=`. Braces written raw
  in the URL give HTTP 400.
- Send the body as raw UTF-8 with `Content-Type: text/plain; charset=utf-8`. With
  `application/x-www-form-urlencoded` the server decodes the body, so it must be
  percent-encoded. An unencoded body in that form is changed in silence: `x+y` comes back
  as `x y` and `a%20b` as `a b`.
- The image preloads `tokenize,ssplit,pos,lemma,depparse,natlog,openie`. A request that
  names no annotators gets these.
- `GET /ready` answers 200 `ready` once they are loaded. It is the compose health check.
  `/live` and `/ping` exist too.
- A wrong property value can come back as HTTP 200 with a Java exception as the body, not
  as JSON. `openie.resolve_coref=true` without the `coref` annotator did. Check that the
  body parses.

### Response

The triples are at `sentences[i].openie[j]`. A triple has six fields and no confidence:

```json
{"subject": "method", "subjectSpan": [1, 2], "relation": "was evaluated on",
 "relationSpan": [2, 5], "object": "sunspot data", "objectSpan": [5, 7]}
```

`relation` is the value for `raw_predicate`. Nothing in this output can fill `score`.

Each sentence has `index` (0, 1, 2, in order) and `tokens`. Each token has `index`
(1-based, within its sentence), `word`, `originalText`, `characterOffsetBegin`,
`characterOffsetEnd`, `pos` and `lemma`.

### Span format

A span is `[begin, end)` of token positions within the sentence. It starts at 0 and the
end is exclusive. It is not a character offset and not a position in the whole request.

Proof. One request held two sentences: "Permutation entropy was introduced by Bandt and
Pompe in 2002. The method was evaluated on sunspot data." The triple above came from
`sentences[1]`, with `subjectSpan = [1, 2]`:

| Reading of 1 | Gives | |
|---|---|---|
| Token position in sentence 1 | `tokens[1].word` is `method` | right |
| Token position in the whole text | token 1 is `entropy`; `method` is token 12 | wrong |
| Character offset | `text[1:2]` is `e` | wrong |

For the contract, go through the tokens: `start = tokens[begin].characterOffsetBegin`
and `end = tokens[end - 1].characterOffsetEnd`. Those two offsets count from the start of
the text that was sent. Here they are 67 and 73.

They count UTF-16 code units, as Java does. A Python string counts code points. The two
agree until a character outside the Basic Multilingual Plane, such as a mathematical
italic `𝑥`: two UTF-16 units, one Python position. In "The signal 𝑥 was evaluated on
sunspot data." the token `sunspot` reports 31:38, and the Python slice `text[31:38]` is
`unspot `. Convert an offset with
`len(text.encode("utf-16-le")[: 2 * offset].decode("utf-16-le"))`. The tokens carry no
code point offsets.

Take the surface text from those offsets, not from `subject` and `object`. The gloss joins
words with single spaces and leaves out tokens that are not on a dependency path. For
"...introduced by Bandt and Pompe (2002)." the object gloss is `Bandt 2002` and the span
covers `Bandt and Pompe (2002`. Over 100 sentences of the stand-in paper, 47 of 782
subject glosses differed from the text at the span, and 259 of 782 relation glosses
differed from the text at `relationSpan`.

### Matching responses to sentences

The response has one entry per CoreNLP sentence, which is not always one per sentence sent.
"We follow the method of Bandt et al. Permutation patterns are counted next." comes back
as two entries.

- One request per sentence: take the triples of every entry that comes back. The offsets
  count from the sentence as sent, whichever way CoreNLP split it.
- Many sentences in one request: join them with a newline and add `ssplit.eolonly=true`.
  Then every line is one entry, in order. Without it, 100 GROBID sentences came back as
  87 entries, because CoreNLP split them differently.
- Leading and trailing spaces are kept and shift every offset.

### Options

The OpenIE page lists these. The counts are for four test sentences, 9 triples by default.

| Property | Default | Measured |
|---|---|---|
| `openie.triple.strict` | `true` | `false`: 8 triples |
| `openie.triple.all_nominals` | `false` | `true`: 10 triples |
| `openie.affinity_probability_cap` | 1/3 | `0`: no change |
| `openie.max_entailments_per_clause` | 1000 | `20`: no change |
| `openie.splitter.disable` | `false` | `true`: 0 triples |
| `openie.splitter.nomodel` | `false` | no change |
| `openie.resolve_coref` | `false` | needs `ner,coref` in the annotators |

`openie.resolve_coref=true` loads two more models: 9.4 s for the first request, 0.17 s
after that. "Obama was born in Hawaii. He is our president." then gives `Obama; is; our
president`.

Every new property set builds a new pipeline. Its first request took 1.4 to 1.7 s.

### Limits and latency

The 100 test sentences are the first 100 prose sentences of the stand-in paper, with the
citations removed. The median length is 114 characters.

| | |
|---|---|
| `make services-up` to `/ready` 200 | 4.3 s, 4.7 s |
| First request after start-up | 0.21 s |
| 100 sentences, one request each, first pass | 2.29 s in total, median 13.7 ms |
| Same, three warm passes | 1.39 to 1.46 s in total, median 9.0 to 9.3 ms, p95 44 to 47 ms |
| Same 100 sentences as one request, warm | 1.36 to 1.44 s |
| 4 parallel workers, one request each | 0.49 s |
| 600, 1200, 2400 sentences in one request | 9.4 s, 18.9 s, 42.5 s |
| 6000 sentences in one request | HTTP 500 after 63.6 s |

The server stops a request at 60 s ("CoreNLP request timed out. Your document may be too
long."). A request can set its own limit with the `timeout` property in milliseconds:
`5000` cut a 9.4 s request off at 5.0 s. The image removes the default limit of 100 000
characters per request. Keep one request to a few hundred sentences.

Resident memory: 1.8 to 2.0 GiB after start-up, 3.8 GiB after the 100-sentence request,
8.8 GiB during the 6000-sentence request.

## What surprised us

- Docker Hub has `0.9.1-full` (14.8 GB compressed) and `0.9.1-crf` for GROBID 0.9.1. The
  tags the documentation names, `-full-gpu`, `-full-gpu-cu126` and `-full-cpu`, do not
  exist. We use `-crf` as instructed and did not measure `-full`.
- `nlp.stanford.edu` refuses connections from this host, on ports 80 and 443. The image is
  built from 18 Maven Central artifacts instead. Stanford also mirrors the release zip on
  Hugging Face. Its 18 runtime jars are the same 18, four of them rebuilt or repacked
  (`images/corenlp/checksums.txt`).
- Maven Central publishes a sha1 per artifact and no sha256. The Dockerfile pins sha256
  values computed here; each file's sha1 was equal to the published one.
- GROBID gives HTTP 500, not 400, when the file part has the wrong name.
- GROBID's `xml:id` values are random per request, with or without `generateIDs`.
- CoreNLP's JSON is always pretty-printed. `prettyPrint=false` changes nothing.
- The CoreNLP documentation's Python example posts the text as a form field named `data`.
  The server then annotates the literal string `data=...`.
- `ADD` from a URL in a Dockerfile leaves the file readable by root only. The Dockerfile
  passes `--chmod=644`.
- The `eclipse-temurin` tag our image builds on is also the base tag in GROBID's
  Dockerfile. The two images share no layer, because the tag was rebuilt on 2026-08-18 and
  the GROBID image was built on 2026-08-04. Our base image is therefore pinned by digest.
- A wrong value for a property, such as `openie.resolve_coref=true` without `coref`, is
  HTTP 200 with an exception text as the body.

## Sources

All read on 2026-12-24.

- GROBID release 0.9.1: https://github.com/grobidOrg/grobid/releases/tag/0.9.1
- GROBID image tags: https://hub.docker.com/r/grobid/grobid/tags
- GROBID service, docker and coordinates pages: https://grobid.readthedocs.io/en/latest/Grobid-service/,
  https://grobid.readthedocs.io/en/latest/Grobid-docker/, https://grobid.readthedocs.io/en/latest/Coordinates-in-PDF/
- GROBID request defaults, tag 0.9.1: https://github.com/grobidOrg/grobid/blob/0.9.1/grobid-service/src/main/java/org/grobid/service/GrobidRestService.java
- CoreNLP release 4.6.0: https://github.com/stanfordnlp/CoreNLP/releases/tag/v4.6.0
- CoreNLP download, server and OpenIE pages: https://stanfordnlp.github.io/CoreNLP/download,
  https://stanfordnlp.github.io/CoreNLP/corenlp-server.html, https://stanfordnlp.github.io/CoreNLP/openie.html
- CoreNLP on Maven Central: https://repo1.maven.org/maven2/edu/stanford/nlp/stanford-corenlp/4.6.0/
- CoreNLP mirror on Hugging Face: https://huggingface.co/stanfordnlp/CoreNLP
