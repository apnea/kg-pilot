"""The dispatcher behind ``kgp-eval`` (``kgp/eval_cli.py``).

    kgp-eval scope --paper ID [--out-dir DIR] [--schema PATH] [--force]
    kgp-eval gold-import --sheet PATH [--paper ID] [--schema PATH] [--force]
    kgp-eval score --exp EXP [--grading PATH]
    kgp-eval stats --exp EXP
    kgp-eval sanity --exp EXP [--label ROLE=LABEL ...]
    kgp-eval grading --exp s1,s2,s3 [--out PATH] [--force]
    kgp-eval decide --exp s1,s2,s3

Every command takes ``--root DIR``, the repository root (the working
directory by default). A relative path on the command line is taken as given,
so relative to the working directory; when nothing is there, it is looked for
under the root. A missing input prints which file is missing and exits 3; an
unusable one exits 4; nothing writes a traceback.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

from . import decision, gold, grading, graph_stats, paths, report, sanity, score, stack_health
from .errors import (
    EXIT_CHECK_FAILED,
    EXIT_INVALID,
    EXIT_MISSING,
    CheckFailed,
    InvalidInput,
    MissingInput,
    MissingInputs,
)
from .paths import Repo, experiment_names, load_experiment, load_schema


def _path(repo: Repo, value: str) -> Path:
    """A path from the command line: as given, else under the root."""
    path = Path(value)
    if not path.is_absolute() and not path.exists() and (repo.root / path).exists():
        return repo.root / path
    return path


def _schema_path(repo: Repo, given: str | None) -> Path:
    """``--schema``, else the schema the experiments share."""
    return _path(repo, given) if given else repo.default_schema_path()


def _root(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--root", default=".", help="repository root (default: the working directory)"
    )


def _exp(parser: argparse.ArgumentParser, many: bool = False) -> None:
    parser.add_argument(
        "--exp",
        required=True,
        metavar="EXP" + (",EXP..." if many else ""),
        help="experiment name" + (", comma separated" if many else ""),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kgp-eval", description="Scoring for the no-LLM KG pilot (plan step A7)."
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")

    sub = commands.add_parser("scope", help="scope file and marking sheet for one paper")
    sub.add_argument("--paper", required=True, metavar="ID", help="paper id")
    sub.add_argument("--out-dir", metavar="DIR", help="write here instead of gold/")
    sub.add_argument(
        "--schema", metavar="PATH", help="schema file (default: what the experiments name)"
    )
    sub.add_argument("--force", action="store_true", help="replace an existing sheet")
    _root(sub)
    sub.set_defaults(handler=cmd_scope)

    sub = commands.add_parser("gold-import", help="check a filled sheet and write the gold file")
    sub.add_argument("--sheet", required=True, metavar="PATH", help="the filled .xlsx or .csv")
    sub.add_argument("--paper", metavar="ID", help="paper id (default: the sheet's own)")
    sub.add_argument(
        "--schema", metavar="PATH", help="schema file (default: what the experiments name)"
    )
    sub.add_argument("--force", action="store_true", help="replace an existing gold file")
    _root(sub)
    sub.set_defaults(handler=cmd_gold_import)

    sub = commands.add_parser("score", help="P/R/F1 against the gold files")
    _exp(sub)
    sub.add_argument("--grading", metavar="PATH", help="grading sheet with verdicts")
    _root(sub)
    sub.set_defaults(handler=cmd_score)

    sub = commands.add_parser("stats", help="graph statistics")
    _exp(sub)
    _root(sub)
    sub.set_defaults(handler=cmd_stats)

    sub = commands.add_parser("sanity", help="three questions on the RDF, checked against pandas")
    _exp(sub)
    sub.add_argument(
        "--label",
        action="append",
        default=[],
        metavar="ROLE=LABEL",
        help="rename a label the questions look for (repeatable)",
    )
    _root(sub)
    sub.set_defaults(handler=cmd_sanity)

    sub = commands.add_parser(
        "grading", help="grading sheet: a seeded sample of each stack's facts"
    )
    _exp(sub, many=True)
    sub.add_argument("--out", metavar="PATH", help="sheet path or directory")
    sub.add_argument(
        "--mapped-per-stack",
        type=int,
        default=grading.DEFAULT_MAPPED_PER_STACK,
        metavar="N",
        help="facts with a schema label to draw per stack; all of them when it holds "
        "fewer (default %(default)s)",
    )
    sub.add_argument(
        "--raw-per-stack",
        type=int,
        default=grading.DEFAULT_RAW_PER_STACK,
        metavar="N",
        help="raw edges to draw per stack; all of them when it holds fewer (default %(default)s)",
    )
    sub.add_argument(
        "--seed",
        type=int,
        default=grading.DEFAULT_SEED,
        help="seed of the draw: the same seed gives the same sheet (default %(default)s)",
    )
    sub.add_argument("--force", action="store_true", help="replace a sheet that holds verdicts")
    _root(sub)
    sub.set_defaults(handler=cmd_grading)

    sub = commands.add_parser("decide", help="apply the pre-registered decision rule")
    _exp(sub, many=True)
    _root(sub)
    sub.set_defaults(handler=cmd_decide)
    return parser


# ---------------------------------------------------------------- handlers


def cmd_scope(repo: Repo, args: argparse.Namespace) -> int:
    schema = load_schema(_schema_path(repo, args.schema))
    out_dir = _path(repo, args.out_dir) if args.out_dir else None
    result = gold.build_scope(repo, args.paper, schema, out_dir, args.force)
    for note in result.notes:
        print(f"note: {note}")
    print(f"scope: {repo.rel(result.scope_path)} ({len(result.scope)} sentences)")
    print(
        f"sheet: {repo.rel(result.sheet_path)} and {repo.rel(result.csv_path)}; "
        "fill subject, subject_type, relation, object, object_type and note"
    )
    return 0


def cmd_gold_import(repo: Repo, args: argparse.Namespace) -> int:
    schema = load_schema(_schema_path(repo, args.schema))
    result = gold.import_sheet(repo, _path(repo, args.sheet), schema, args.paper, args.force)
    for warning in result.warnings:
        print(f"warning: {warning}")
    print(
        f"wrote {repo.rel(result.gold_path)}: {result.scope} scope sentences, "
        f"{result.marked_sentences} marked, {result.entity_rows} entity rows, "
        f"{result.relation_rows} relation rows, {result.mentions} entity mentions"
    )
    print("entity types: " + (", ".join(f"{k} {v}" for k, v in result.per_type.items()) or "none"))
    print("relations: " + (", ".join(f"{k} {v}" for k, v in result.per_relation.items()) or "none"))
    return 0


def cmd_score(repo: Repo, args: argparse.Namespace) -> int:
    experiment = load_experiment(repo, args.exp)
    sheet = _path(repo, args.grading) if args.grading else None
    result, sides = score.score_experiment(repo, experiment, str(sheet) if sheet else None)
    score.write_outputs(repo, experiment, result, sides)
    print(f"{repo.rel(experiment.out('scores.md'))}:")
    print(score.render_markdown(result))
    graded = result["graded_precision"]
    if graded and graded["precision"] is not None:
        line = (
            f"graded precision: {report.interval(graded['precision'])} over "
            f"{graded['graded']} graded mapped rows"
        )
        if not graded["comparable"]:
            line += " (too small to compare: fewer than 30)"
        print(line)
    return 0


def cmd_stats(repo: Repo, args: argparse.Namespace) -> int:
    experiment = load_experiment(repo, args.exp)
    stats = graph_stats.compute(repo, experiment)
    graph_stats.write_outputs(repo, experiment, stats)
    print(f"{repo.rel(experiment.out('stats.md'))}:")
    print(graph_stats.render_markdown(stats))
    return 0


def cmd_sanity(repo: Repo, args: argparse.Namespace) -> int:
    experiment = load_experiment(repo, args.exp)
    result = sanity.run(repo, experiment, sanity.parse_overrides(args.label))
    sanity.write_outputs(experiment, result)
    print(f"{repo.rel(experiment.out('sanity.md'))}:")
    print(sanity.render_markdown(result))
    bad = [question for question, _ in sanity.QUESTIONS if not result["agree"][question]]
    if bad:
        raise CheckFailed([(q, *result["counts"][q]) for q in bad])
    return 0


def cmd_grading(repo: Repo, args: argparse.Namespace) -> int:
    names = experiment_names(args.exp)
    result = grading.build(
        repo,
        names,
        _path(repo, args.out) if args.out else None,
        args.force,
        args.mapped_per_stack,
        args.raw_per_stack,
        args.seed,
    )
    for warning in result.warnings:
        print(f"warning: {warning}")
    print(f"wrote {result.path}, its .csv twin, {result.json_path.name} and {result.md_path.name}")
    print(
        f"seed {result.seed}: up to {result.mapped_per_stack} mapped facts and "
        f"{result.raw_per_stack} raw edges per stack"
    )
    print(
        f"rows: {len(result.rows)} ({result.rows_of('mapped')} mapped, {result.rows_of('raw')} raw)"
    )
    for stack, by_kind in result.draws.items():
        left = result.unlabeled[stack]
        note = f", {left} without a label left out" if left else ""
        print(f"  {stack}: {result.per_experiment[stack]} distinct triples{note}")
        for kind, taken in by_kind.items():
            print(f"    {kind}: {len(taken.sample)} of {taken.frame}")
    for size in sorted(result.by_stacks):
        print(f"  found by {size} stack(s): {result.by_stacks[size]}")
    return 0


def cmd_decide(repo: Repo, args: argparse.Namespace) -> int:
    names = experiment_names(args.exp)
    missing: list[MissingInput] = []
    for name in names:
        for path, what in (
            (repo.path("out", name, "scores.json"), f"the gold scores of '{name}'"),
            (repo.path("out", name, "run_report.json"), f"the run report of '{name}'"),
        ):
            if not path.is_file():
                missing.append(MissingInput(path, what))
    if not repo.path(paths.STACK_HEALTH_FILE).is_file():
        missing.append(
            MissingInput(repo.path(paths.STACK_HEALTH_FILE), "the stack health and cost file")
        )
    if missing:
        raise MissingInputs(missing)

    stacks = stack_health.load(repo)
    candidates = [decision.load_candidate(repo, name, stacks) for name in names]
    order, steps = decision.decide(candidates)
    text = decision.render_markdown(candidates, order, steps)
    path = decision.write_markdown(repo, text)
    print(text)
    print(f"wrote {repo.rel(path)}")
    return 0


# ------------------------------------------------------------------- runner


def run(argv: list[str] | None = None) -> int:
    """Parse, dispatch, and turn the known failures into exit codes."""
    args = build_parser().parse_args(argv)
    repo = Repo(args.root)
    handler: Callable[[Repo, argparse.Namespace], int] = args.handler
    try:
        return handler(repo, args)
    except MissingInputs as error:
        for item in error.items:
            _missing(repo, item)
        return EXIT_MISSING
    except MissingInput as error:
        _missing(repo, error)
        return EXIT_MISSING
    except InvalidInput as error:
        sys.stderr.write(f"kgp-eval: invalid input: {repo.rel(error.path)}: {error.reason}\n")
        return EXIT_INVALID
    except CheckFailed as error:
        sys.stderr.write(f"kgp-eval: sanity check failed: {error}\n")
        return EXIT_CHECK_FAILED
    except OSError as error:
        sys.stderr.write(f"kgp-eval: cannot read or write a file: {error}\n")
        return EXIT_INVALID


def _missing(repo: Repo, error: MissingInput) -> None:
    """Say which file is missing, relative to the root. This is the contract
    of exit code 3."""
    sys.stderr.write(f"kgp-eval: missing input: {repo.rel(error.path)}")
    if error.what:
        sys.stderr.write(f" ({error.what})")
    sys.stderr.write("\n")
    if error.hint:
        sys.stderr.write(f"  hint: {error.hint}\n")
