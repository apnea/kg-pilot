#!/usr/bin/env bash
# A8: the stand-in papers through every stack. Prints one block per stack.
#
#   scripts/smoke.sh             CPU only
#   GPUS=1 scripts/smoke.sh      job containers get --gpus all
#   EXPS="s1 s2" scripts/smoke.sh
#
# Exit code is 0 when s1 produced a graph, 1 otherwise. A failure of another
# stack is printed and recorded under out/smoke/, and does not change the code.
set -u
cd "$(dirname "$0")/.."

GPUS="${GPUS:-}"
EXPS="${EXPS:-s1 s2 s3}"
LOGS="out/smoke"
mkdir -p "$LOGS"

say() { printf '%s\n' "$*"; }

count_rows() {
    .venv/bin/python - "$1" "$2" <<'PY'
import sys
import pandas as pd

path, label = sys.argv[1], sys.argv[2]
try:
    print(f"{label}={len(pd.read_parquet(path))}")
except Exception as error:  # missing or unreadable: report, do not crash
    print(f"{label}=missing ({type(error).__name__})")
PY
}

say "== services"
if ! python3 services/check_services.py >"$LOGS/services.log" 2>&1; then
    say "FAIL  services do not answer; last lines of $LOGS/services.log:"
    tail -n 5 "$LOGS/services.log"
    exit 1
fi
tail -n 2 "$LOGS/services.log"

say "== parse"
if ! make parse >"$LOGS/parse.log" 2>&1; then
    say "FAIL  parse; last lines of $LOGS/parse.log:"
    tail -n 5 "$LOGS/parse.log"
    exit 1
fi
say "parsed papers in text/: $(ls text/*.sentences.json 2>/dev/null | wc -l)"

exit_code=0
for exp in $EXPS; do
    start=$(date +%s)
    make run EXP="$exp" ${GPUS:+GPUS=1} >"$LOGS/run-$exp.log" 2>&1
    run_rc=$?
    make graph EXP="$exp" >"$LOGS/graph-$exp.log" 2>&1
    graph_rc=$?
    end=$(date +%s)

    if [ "$exp" = "s1" ] && { [ "$run_rc" -ne 0 ] || [ "$graph_rc" -ne 0 ]; }; then
        exit_code=1
    fi
    if [ "$run_rc" -eq 0 ] && [ "$graph_rc" -eq 0 ]; then
        verdict="ok  "
    else
        verdict="FAIL"
    fi
    say "== $exp: $verdict  run=$((end - start))s (run exit $run_rc, graph exit $graph_rc)"
    say "      $(count_rows "out/$exp/assertions.parquet" assertions)  $(count_rows "out/$exp/triples.parquet" triples)  $(count_rows "out/$exp/entities.parquet" entities)"
    for file in graph.graphml graph.ttl run_report.json; do
        if [ -s "out/$exp/$file" ]; then
            say "      out/$exp/$file: $(wc -c <"out/$exp/$file") bytes"
        else
            say "      out/$exp/$file: MISSING"
        fi
    done
    if [ "$verdict" = "FAIL" ]; then
        say "      last lines of $LOGS/run-$exp.log:"
        tail -n 6 "$LOGS/run-$exp.log" | sed 's/^/      /'
    fi
done

say "timings and GPU memory: out/<exp>/run_report.json; logs: $LOGS/"
exit "$exit_code"
