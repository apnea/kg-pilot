"""``kgp parse``: PDFs through GROBID to ``text/<paper_id>.sentences.json``."""

from __future__ import annotations

import json
from pathlib import Path

import kgp_contract as kc
import pytest
import requests
import responses
from test_harness_tei import SAMPLE

from kgp.cli import main
from kgp.errors import HarnessError
from kgp.parse import find_pdfs, parse_one, parse_pdfs
from kgp.paths import Repo
from kgp.services import CoreNlpClient, GrobidClient, new_session

VERSION = "http://localhost:8070/api/version"
PROCESS = "http://localhost:8070/api/processFulltextDocument"
PDF_BYTES = b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n1 0 obj\n<<>>\nendobj\n%%EOF\n"


def pdf(repo: Repo, directory: str, name: str) -> Path:
    path = repo.path(directory, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(PDF_BYTES)
    return path


def grobid(mock, body: str = SAMPLE, status: int = 200) -> list[bytes]:
    """Make ``mock`` answer like GROBID. Returns the bodies it received."""
    seen = []

    def callback(request):
        seen.append(request.body)
        return status, {}, body

    mock.get(VERSION, body=json.dumps({"version": "0.9.1", "revision": "0.9.1"}))
    mock.add_callback(responses.POST, PROCESS, callback=callback)
    return seen


def test_find_pdfs(repo):
    assert find_pdfs(repo, ["corpus", "standin"]) == []  # neither directory exists yet
    in_corpus = pdf(repo, "corpus", "b-paper.pdf")
    in_standin = pdf(repo, "standin", "A Great Paper (final).pdf")
    assert find_pdfs(repo, ["corpus", "standin"]) == [
        in_corpus,
        in_standin,
    ]  # by directory, then name
    assert find_pdfs(repo, ["standin"]) == [in_standin]
    pdf(repo, "standin", "A Great Paper final.pdf")
    with pytest.raises(HarnessError, match="a-great-paper-final"):
        find_pdfs(repo, ["corpus", "standin"])


def test_parse_writes_the_sentences_and_keeps_the_tei(fake_docker, docker, repo, lines):
    source = pdf(repo, "standin", "2312.00964v3.pdf")
    with responses.RequestsMock() as mock:
        seen = grobid(mock)
        assert parse_pdfs(repo, None, False, 60.0, lines.append) == 0
    assert len(seen) == 1
    body = seen[0]
    assert b'name="input"' in body and b'filename="2312.00964v3.pdf"' in body
    assert (
        b'name="segmentSentences"' in body and b"1\r\n" in body
    )  # GROBID's own sentence boundaries
    target = repo.sentences_path("2312.00964v3")
    doc = kc.load_sentences(str(target))
    assert doc["title"] == "Ordinal patterns in short noise series: a worked example"
    assert doc["parser"] == {"name": "grobid", "version": "0.9.1+mixed"}
    assert doc["source_file"] == source.name and len(doc["sentences"]) == 31
    assert target.with_name("2312.00964v3.tei.xml").read_text(encoding="utf-8") == SAMPLE
    assert any("ok     2312.00964v3" in line and "31 sentences" in line for line in lines)
    assert lines[-1] == "parse: 1 of 1 paper(s) in text, 0 failed"


def test_a_parsed_paper_is_skipped_unless_forced(fake_docker, docker, repo, lines):
    pdf(repo, "standin", "2312.00964v3.pdf")
    with responses.RequestsMock() as mock:
        seen = grobid(mock)
        assert parse_pdfs(repo, None, False, 60.0, lines.append) == 0
        assert parse_pdfs(repo, None, False, 60.0, lines.append) == 0
        assert any("skip   2312.00964v3" in line for line in lines)
        assert parse_pdfs(repo, None, True, 60.0, lines.append) == 0
    assert len(seen) == 2


def test_a_failing_paper_is_recorded_and_the_others_are_parsed(fake_docker, docker, repo, lines):
    pdf(repo, "standin", "2312.00964v3.pdf")
    pdf(repo, "standin", "b-paper.pdf")
    with responses.RequestsMock() as mock:
        mock.get(VERSION, body='{"version": "0.9.1"}')

        def callback(request):
            if b"b-paper" in request.body:
                return 500, {}, "PDF parsing failed"
            return 200, {}, SAMPLE

        mock.add_callback(responses.POST, PROCESS, callback=callback)
        assert parse_pdfs(repo, None, False, 60.0, lines.append) == 1
    assert repo.sentences_path("2312.00964v3").is_file()
    assert not repo.sentences_path("b-paper").exists()
    assert any("FAIL   b-paper" in line and "HTTP 500" in line for line in lines)
    assert lines[-1] == "parse: 1 of 2 paper(s) in text, 1 failed"


def test_an_answer_that_is_not_tei_fails_the_paper(fake_docker, docker, repo, lines):
    pdf(repo, "standin", "a.pdf")
    with responses.RequestsMock() as mock:
        grobid(mock, body="<html>gateway error</html>")
        assert parse_pdfs(repo, None, False, 60.0, lines.append) == 1
    assert not repo.sentences_path("a").exists()


def test_an_unreachable_grobid_stops_before_any_paper(repo, lines):
    pdf(repo, "standin", "a.pdf")
    with responses.RequestsMock() as mock, pytest.raises(HarnessError, match="did not answer"):
        mock.get(VERSION, body=requests.ConnectionError("refused"))
        parse_pdfs(repo, None, False, 60.0, lines.append)


def test_nothing_to_parse_is_an_error(repo, lines):
    with pytest.raises(HarnessError, match="no PDF under"):
        parse_pdfs(repo, None, False, 60.0, lines.append)


def test_parse_one_returns_counts(tmp_path):
    client = GrobidClient(base_url="http://grobid.test", timeout=5.0)
    source = tmp_path / "2312.00964v3.pdf"
    source.write_bytes(PDF_BYTES)
    with responses.RequestsMock() as mock:
        mock.post("http://grobid.test/api/processFulltextDocument", body=SAMPLE)
        stats = parse_one(client, source, tmp_path / "out.sentences.json", "0.9.1")
    assert (
        stats["sentences"] == 31
        and stats["in_scope"] == 12
        and stats["parser_version"] == "0.9.1+mixed"
    )
    assert (tmp_path / "out.tei.xml").is_file()


def test_grobid_client_sends_the_document_as_the_input_field(tmp_path):
    client = GrobidClient(base_url="http://grobid.test:8070", timeout=5.0)
    assert client.base_url == "http://grobid.test:8070"
    with responses.RequestsMock() as mock:
        mock.get(
            "http://grobid.test:8070/api/version", body='{"version": "0.9.1", "revision": "x"}'
        )
        assert client.version() == "0.9.1"
        mock.post("http://grobid.test:8070/api/processFulltextDocument", body=SAMPLE)
        path = tmp_path / "p.pdf"
        path.write_bytes(b"%PDF-1.4")
        assert client.process_pdf(path) == SAMPLE.encode("utf-8")
        sent = mock.calls[-1].request
        mock.replace(
            responses.POST, "http://grobid.test:8070/api/processFulltextDocument", body="not xml"
        )
        with pytest.raises(HarnessError, match="not TEI XML"):
            client.process_pdf(path)
    assert b'name="input"' in sent.body and b'filename="p.pdf"' in sent.body


def test_the_default_ports_follow_the_environment(monkeypatch):
    monkeypatch.delenv("GROBID_PORT", raising=False)
    monkeypatch.delenv("CORENLP_PORT", raising=False)
    assert GrobidClient().base_url == "http://localhost:8070"
    assert CoreNlpClient().base_url == "http://localhost:9000"
    monkeypatch.setenv("GROBID_PORT", "18070")
    assert GrobidClient().base_url == "http://localhost:18070"


def test_a_session_ignores_the_environment(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:3128")
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:3128")
    session = new_session()
    assert session.trust_env is False
    assert not session.proxies


def test_the_cli(fake_docker, docker, repo, capsys):
    pdf(repo, "standin", "2312.00964v3.pdf")
    with responses.RequestsMock() as mock:
        grobid(mock)
        assert main(["parse", "--root", str(repo.root)], docker=docker) == 0
    assert repo.parsed_paper_ids() == [
        "2312.00964v3",
        "standin_00",
    ]  # the fixture paper was already there
    repo.sentences_path("2312.00964v3").unlink()
    with responses.RequestsMock() as mock:
        mock.get(VERSION, body=requests.ConnectionError("refused"))
        assert main(["parse", "--root", str(repo.root), "--force"], docker=docker) == 2
    assert "did not answer" in capsys.readouterr().err
    assert main(["parse", "--root", str(repo.root), "--corpus", "empty-dir"], docker=docker) == 2
    assert "no PDF under" in capsys.readouterr().err
