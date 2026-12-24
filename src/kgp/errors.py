"""Errors the harness raises, as opposed to failures it records and survives."""

from __future__ import annotations


class HarnessError(Exception):
    """The harness cannot do what was asked: a bad invocation, a broken
    experiment file, an unreadable input. The message says what to fix."""


class ServiceError(HarnessError):
    """A service (GROBID, CoreNLP) did not answer as the contract expects."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
