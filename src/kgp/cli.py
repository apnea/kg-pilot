"""Command line for the runner: ``kgp <command>``.

    kgp warmup                       each job image once, with a network
    kgp parse [--corpus DIR]...      PDFs to text/<paper_id>.sentences.json
    kgp run --exp EXP [--papers a,b] every stage, then assertions and a report
    kgp graph --exp EXP [--papers a,b] canonical triples and the graph files

The exit code is 0 when everything worked, 1 when something was recorded as
failed (the run went on), and 2 when the harness could not start at all: a
bad invocation, a broken experiment file, a missing service.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence

from kgp.docker import Docker, host_user
from kgp.errors import HarnessError
from kgp.graph import build_graph
from kgp.parse import DEFAULT_CORPORA, parse_pdfs
from kgp.paths import Repo
from kgp.run import run_experiment
from kgp.stage import StageOptions
from kgp.warmup import warm_up

EXIT_OK, EXIT_FAILED, EXIT_USAGE = 0, 1, 2


def _log(message: str) -> None:
    sys.stdout.write(message + "\n")
    sys.stdout.flush()


def _comma_list(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def _root(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--root", default=".", help="repository root (default: the working directory)"
    )


def _exp(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--exp", required=True, metavar="NAME", help="experiments/<NAME>.yaml")
    parser.add_argument(
        "--papers",
        type=_comma_list,
        default=None,
        metavar="A,B",
        help="only these parsed papers (default: every paper in text/)",
    )


def _gpus(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--gpus", action="store_true", help="pass --gpus all to job containers")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kgp", description="Run the knowledge-graph pilot's stages."
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    warm = commands.add_parser("warmup", help="run each job image once so weights download")
    _root(warm)
    _gpus(warm)
    warm.add_argument(
        "--image", action="append", default=None, metavar="IMAGE", help="only this image"
    )
    warm.add_argument(
        "--job-timeout",
        type=float,
        default=3600.0,
        metavar="SECONDS",
        help="limit for one container",
    )
    warm.add_argument(
        "--user",
        default=host_user(),
        metavar="UID:GID",
        help="the user the cache volume is handed to and warm-up runs as (default: this user)",
    )
    warm.set_defaults(func=_warmup)

    parse = commands.add_parser("parse", help="PDFs to sentences.json through GROBID")
    _root(parse)
    parse.add_argument(
        "--corpus",
        action="append",
        default=None,
        metavar="DIR",
        help="a directory of PDFs (default: corpus and standin); repeatable",
    )
    parse.add_argument("--force", action="store_true", help="parse again papers already in text/")
    parse.add_argument(
        "--timeout",
        type=float,
        default=900.0,
        metavar="SECONDS",
        help="limit for one GROBID request",
    )
    parse.set_defaults(func=_parse)

    run = commands.add_parser("run", help="every stage of an experiment, then the stored forms")
    _root(run)
    _exp(run)
    _gpus(run)
    run.add_argument(
        "--no-cache", action="store_true", help="run every stage again and replace its output"
    )
    run.add_argument(
        "--job-timeout",
        type=float,
        default=3600.0,
        metavar="SECONDS",
        help="limit for one container (0: none)",
    )
    run.add_argument(
        "--request-timeout",
        type=float,
        default=300.0,
        metavar="SECONDS",
        help="limit for one request to a service",
    )
    run.add_argument(
        "--user",
        default=host_user(),
        metavar="UID:GID",
        help="the user a job container runs as (default: this user)",
    )
    run.set_defaults(func=_run)

    graph = commands.add_parser("graph", help="canonical entities and triples, and the graph files")
    _root(graph)
    _exp(graph)
    graph.set_defaults(func=_graph)
    return parser


def _options(args: argparse.Namespace, gpus: bool) -> StageOptions:
    return StageOptions(
        gpus=gpus,
        no_cache=getattr(args, "no_cache", False),
        job_timeout=args.job_timeout,
        request_timeout=getattr(args, "request_timeout", 300.0),
        user=getattr(args, "user", None) or host_user(),
    )


def _warmup(args: argparse.Namespace, repo: Repo, docker: Docker | None) -> int:
    return warm_up(repo, args.image, _options(args, args.gpus), docker, _log)


def _parse(args: argparse.Namespace, repo: Repo, docker: Docker | None) -> int:
    return parse_pdfs(repo, args.corpus or list(DEFAULT_CORPORA), args.force, args.timeout, _log)


def _run(args: argparse.Namespace, repo: Repo, docker: Docker | None) -> int:
    return run_experiment(repo, args.exp, args.papers, _options(args, args.gpus), docker, _log)


def _graph(args: argparse.Namespace, repo: Repo, docker: Docker | None) -> int:
    return build_graph(repo, args.exp, args.papers, _log)


def main(argv: Sequence[str] | None = None, docker: Docker | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    function: Callable[[argparse.Namespace, Repo, Docker | None], int] = args.func
    try:
        return function(args, Repo(args.root), docker)
    except HarnessError as error:
        sys.stderr.write(f"kgp: {error}\n")
        return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
