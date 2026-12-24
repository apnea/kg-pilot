#!/usr/bin/env python3
"""Check that the two service containers answer real requests.

    python3 services/check_services.py [--pdf PATH] [--timeout SECONDS]

GROBID gets a PDF and must answer TEI XML with sentence elements. CoreNLP gets
two sentences and must answer OpenIE triples whose spans point at the right
tokens. The script prints one PASS or FAIL line per service with the measured
time and exits 0 only when both pass. Standard library only.

Ports come from GROBID_PORT (8070) and CORENLP_PORT (9000). The services are
waited for up to --timeout seconds, because the first model load is slow.
"""

import argparse
import contextlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PDF = ROOT / "standin" / "2312.00964v3.pdf"
TEI = "{http://www.tei-c.org/ns/1.0}"
CORENLP_ANNOTATORS = "tokenize,ssplit,pos,lemma,depparse,natlog,openie"
CORENLP_SENTENCES = (
    "Permutation entropy was introduced by Bandt and Pompe in 2002.",
    "The method was evaluated on sunspot data.",
)
TRIPLE_KEYS = {"subject", "subjectSpan", "relation", "relationSpan", "object", "objectSpan"}
COUNTED = ("p", "s", "figure", "formula", "listBibl")  # reported TEI elements, counted under <text>

# The services are local; a proxy setting in the environment must not stand between.
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http(method, url, body=None, headers=None, timeout=300.0):
    """Return (status, body). HTTP errors are returned; socket errors raise."""
    request = urllib.request.Request(url, data=body, method=method, headers=headers or {})
    try:
        with OPENER.open(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def wait_ready(url, deadline):
    """Poll url until it answers 200. Return (ok, seconds waited, last error)."""
    started = time.perf_counter()
    last = "not tried"
    while True:
        try:
            status, _ = http("GET", url, timeout=10.0)
            if status == 200:
                return True, time.perf_counter() - started, ""
            last = f"HTTP {status}"
        except (OSError, ValueError) as error:
            last = f"{type(error).__name__}: {error}"
        if time.perf_counter() - started >= deadline:
            return False, time.perf_counter() - started, last
        time.sleep(2.0)


def multipart(pdf_bytes, filename, fields):
    """Encode fields (name, value pairs) and one PDF file part named "input"."""
    boundary = "kgp" + uuid.uuid4().hex
    body = bytearray()
    for name, value in fields:
        head = f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n'
        body += head.encode() + value.encode() + b"\r\n"
    head = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="input"; '
        f'filename="{filename}"\r\nContent-Type: application/pdf\r\n\r\n'
    )
    body += head.encode() + pdf_bytes + f"\r\n--{boundary}--\r\n".encode()
    return bytes(body), {"Content-Type": f"multipart/form-data; boundary={boundary}"}


def count(element, name):
    return len(list(element.iter(f"{TEI}{name}")))


def check_grobid(base, pdf, timeout):
    """POST the PDF with segmentSentences=1 and check the shape of the TEI."""
    started = time.perf_counter()
    status, body = http("GET", f"{base}/api/version", timeout=30.0)
    if status != 200:
        return False, 0.0, f"/api/version answered HTTP {status}: {body[:120]!r}"
    version = body.decode("utf-8", "replace").strip()
    with contextlib.suppress(ValueError, KeyError, TypeError):
        version = "grobid {version} (revision {revision})".format(**json.loads(version))
    form, headers = multipart(pdf.read_bytes(), pdf.name, [("segmentSentences", "1")])
    status, body = http("POST", f"{base}/api/processFulltextDocument", form, headers, timeout)
    seconds = time.perf_counter() - started
    if status != 200:
        return False, seconds, f"processFulltextDocument answered HTTP {status}: {body[:120]!r}"
    try:
        root = ET.fromstring(body)
    except ET.ParseError as error:
        return False, seconds, f"answer is not XML: {error}"
    if root.tag != f"{TEI}TEI":
        return False, seconds, f"root element is {root.tag}, not TEI"
    title = root.find(f"./{TEI}teiHeader/{TEI}fileDesc/{TEI}titleStmt/{TEI}title")
    title_text = "" if title is None else "".join(title.itertext()).strip()
    if not title_text:
        return False, seconds, "teiHeader has no title"
    text = root.find(f"./{TEI}text")
    sentences = 0 if text is None else sum(count(p, "s") for p in text.iter(f"{TEI}p"))
    if not sentences:
        return False, seconds, "segmentSentences=1 gave no <s> element inside a <p>"
    counts = " ".join(f"{name}={count(text, name)}" for name in COUNTED)
    detail = (
        f"version {version} | {pdf.name} ({pdf.stat().st_size} B) -> TEI in {seconds:.2f} s | "
        f"{counts} | title: {title_text[:60]!r}"
    )
    return True, seconds, detail


def check_corenlp(base, _argument, timeout):
    """POST two sentences in one request and check the OpenIE triples."""
    properties = quote(
        json.dumps({"annotators": CORENLP_ANNOTATORS, "outputFormat": "json"}), safe=""
    )
    started = time.perf_counter()
    status, body = http(
        "POST",
        f"{base}/?properties={properties}",
        " ".join(CORENLP_SENTENCES).encode("utf-8"),
        {"Content-Type": "text/plain; charset=utf-8"},
        timeout,
    )
    seconds = time.perf_counter() - started
    if status != 200:
        return False, seconds, f"POST / answered HTTP {status}: {body[:120]!r}"
    try:
        answer = json.loads(body)
    except ValueError as error:
        return False, seconds, f"answer is not JSON: {error}"
    sentences = answer.get("sentences")
    if not isinstance(sentences, list) or len(sentences) != len(CORENLP_SENTENCES):
        return (
            False,
            seconds,
            f"expected {len(CORENLP_SENTENCES)} sentences, got {sentences!r}"[:200],
        )
    for sentence in sentences:
        tokens = sentence.get("tokens")
        if not isinstance(tokens, list) or not tokens:
            return False, seconds, f"sentence {sentence.get('index')} has no tokens"
        if not isinstance(sentence.get("openie"), list):
            return False, seconds, f"sentence {sentence.get('index')} has no openie list"
        for triple in sentence["openie"]:
            if set(triple) != TRIPLE_KEYS:
                return False, seconds, f"triple keys are {sorted(triple)}"
            for key in ("subjectSpan", "relationSpan", "objectSpan"):
                begin, end = triple[key]
                if not 0 <= begin < end <= len(tokens):
                    return False, seconds, f"{key} {triple[key]} is outside 0..{len(tokens)}"
    second = sentences[1]
    found = [
        triple
        for triple in second["openie"]
        if triple["subject"] == "method" and triple["object"] == "sunspot data"
    ]
    if not found:
        return False, seconds, f"no (method; ...; sunspot data) triple: {second['openie']}"[:200]
    # The subject sits at token 1 of the SECOND sentence: spans count within the sentence.
    if second["tokens"][found[0]["subjectSpan"][0]]["word"] != "method":
        return False, seconds, f"subjectSpan {found[0]['subjectSpan']} does not point at 'method'"
    triples = sum(len(sentence["openie"]) for sentence in sentences)
    detail = (
        f"{len(sentences)} sentences -> {triples} openie triples in {seconds:.2f} s | "
        f"({found[0]['subject']}; {found[0]['relation']}; {found[0]['object']}) "
        f"subjectSpan={found[0]['subjectSpan']}"
    )
    return True, seconds, detail


def run(name, base, ready_path, check, argument, timeout):
    """Wait for the service, run its check, print one line. Return True on PASS."""
    ready, waited, reason = wait_ready(base + ready_path, timeout)
    if not ready:
        ok, detail = False, f"not ready after {waited:.0f} s ({reason})"
    else:
        try:
            ok, _, detail = check(base, argument, timeout)
        except (OSError, KeyError, TypeError, ValueError) as error:
            ok, detail = False, f"{type(error).__name__}: {error}"
    waited_note = f" [ready after {waited:.1f} s]" if waited >= 2.0 else ""
    print(f"{'PASS' if ok else 'FAIL'} {name:<8} {base}  {detail}{waited_note}")
    return ok


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF, help="PDF to send to GROBID")
    parser.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help="seconds to wait for a service and per request (default 300)",
    )
    args = parser.parse_args(argv)
    if not args.pdf.is_file():
        print(f"FAIL grobid   PDF not found: {args.pdf} (pass --pdf PATH)")
        return 1
    grobid_ok = run(
        "grobid",
        f"http://127.0.0.1:{os.environ.get('GROBID_PORT', '8070')}",
        "/api/isalive",
        check_grobid,
        args.pdf,
        args.timeout,
    )
    corenlp_ok = run(
        "corenlp",
        f"http://127.0.0.1:{os.environ.get('CORENLP_PORT', '9000')}",
        "/ready",
        check_corenlp,
        None,  # this check takes no file
        args.timeout,
    )
    return 0 if grobid_ok and corenlp_ok else 1


if __name__ == "__main__":
    sys.exit(main())
