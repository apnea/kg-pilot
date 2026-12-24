"""The two long-lived services (contract/README.md, section 7).

GROBID takes a PDF and answers TEI XML. CoreNLP takes a sentence and answers
OpenIE triples. Both run on this host, so the clients ignore the proxy
settings of the environment: a proxy must not stand between.

Ports come from ``GROBID_PORT`` (8070) and ``CORENLP_PORT`` (9000), as in
``docker-compose.yml``.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import ClassVar
from urllib.parse import quote

import requests

from kgp.errors import ServiceError

GROBID_DEFAULT_PORT = "8070"
CORENLP_DEFAULT_PORT = "9000"
#: The annotators OpenIE needs (Stanford CoreNLP documentation, "OpenIE").
OPENIE_ANNOTATORS = "tokenize,ssplit,pos,lemma,depparse,natlog,openie"

_local = threading.local()


def grobid_base_url() -> str:
    return f"http://localhost:{os.environ.get('GROBID_PORT') or GROBID_DEFAULT_PORT}"


def corenlp_base_url() -> str:
    return f"http://localhost:{os.environ.get('CORENLP_PORT') or CORENLP_DEFAULT_PORT}"


def new_session() -> requests.Session:
    """A session that does not read proxies, netrc or CA settings from the
    environment."""
    session = requests.Session()
    session.trust_env = False
    return session


def _session() -> requests.Session:
    """One session per thread."""
    session = getattr(_local, "session", None)
    if session is None:
        session = new_session()
        _local.session = session
    return session


def _unreachable(name: str, base_url: str, error: Exception) -> ServiceError:
    return ServiceError(
        f"{name} at {base_url} did not answer ({type(error).__name__}: {error}); "
        "start it with: make services-up"
    )


class GrobidClient:
    """GROBID over HTTP: ``GET /api/version`` and
    ``POST /api/processFulltextDocument`` with the PDF as the ``input`` field.

    ``segmentSentences=1`` asks GROBID for its own sentence boundaries, as
    ``<s>`` elements (GROBID 0.9.1, ``GrobidRestService``).
    """

    VERSION_PATH = "/api/version"
    PROCESS_PATH = "/api/processFulltextDocument"

    def __init__(self, base_url: str | None = None, timeout: float = 900.0) -> None:
        self.base_url = (base_url or grobid_base_url()).rstrip("/")
        self.timeout = timeout

    def version(self) -> str:
        """The server's version string."""
        try:
            response = _session().get(self.base_url + self.VERSION_PATH, timeout=30.0)
        except requests.RequestException as error:
            raise _unreachable("GROBID", self.base_url, error) from error
        if response.status_code != 200:
            raise ServiceError(
                f"GET {self.VERSION_PATH} answered HTTP {response.status_code}",
                status_code=response.status_code,
            )
        try:
            version = response.json().get("version")
        except ValueError:
            version = None
        return str(version) if version else response.text.strip()[:40] or "unknown"

    def process_pdf(self, path: Path) -> bytes:
        """One PDF in, its TEI XML out."""
        with open(path, "rb") as handle:
            pdf = handle.read()
        try:
            response = _session().post(
                self.base_url + self.PROCESS_PATH,
                files={"input": (path.name, pdf, "application/pdf")},
                data={"segmentSentences": "1"},
                timeout=self.timeout,
            )
        except requests.RequestException as error:
            raise _unreachable("GROBID", self.base_url, error) from error
        if response.status_code != 200:
            raise ServiceError(
                f"POST {self.PROCESS_PATH} answered HTTP {response.status_code}: "
                f"{response.text[:200]!r}",
                status_code=response.status_code,
            )
        if b"<TEI" not in response.content[:4000]:
            raise ServiceError(
                f"POST {self.PROCESS_PATH} answered something that is not TEI XML: "
                f"{response.content[:200]!r}"
            )
        return response.content


class CoreNlpClient:
    """CoreNLP over HTTP. ``openie`` sends one text and returns the parsed
    JSON answer."""

    OPENIE_PROPERTIES: ClassVar[dict[str, str]] = {
        "annotators": OPENIE_ANNOTATORS,
        "outputFormat": "json",
    }

    def __init__(self, base_url: str | None = None, timeout: float = 300.0) -> None:
        self.base_url = (base_url or corenlp_base_url()).rstrip("/")
        self.timeout = timeout

    def properties(self) -> str:
        return quote(json.dumps(self.OPENIE_PROPERTIES), safe="")

    def ready(self) -> bool:
        """``/ready`` answers 200 once the server loaded its models."""
        try:
            response = _session().get(self.base_url + "/ready", timeout=30.0)
        except requests.RequestException:
            return False
        return response.status_code == 200

    def openie(self, text: str) -> dict:
        """OpenIE for one sentence: ``{"sentences": [...]}``."""
        url = f"{self.base_url}/?properties={self.properties()}"
        try:
            response = _session().post(
                url,
                data=text.encode("utf-8"),
                headers={"Content-Type": "text/plain; charset=utf-8"},
                timeout=self.timeout,
            )
        except requests.RequestException as error:
            raise _unreachable("CoreNLP", self.base_url, error) from error
        if response.status_code != 200:
            raise ServiceError(
                f"POST / answered HTTP {response.status_code}: {response.text[:200]!r}",
                status_code=response.status_code,
            )
        try:
            answer = response.json()
        except ValueError as error:
            raise ServiceError(f"CoreNLP did not answer JSON: {error}") from error
        if not isinstance(answer, dict) or not isinstance(answer.get("sentences"), list):
            raise ServiceError(f"CoreNLP answer has no 'sentences' list: {str(answer)[:200]}")
        return answer
