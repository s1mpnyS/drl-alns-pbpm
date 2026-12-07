#!/usr/bin/env bash
# Run one irace scenario.
#   bash run_irace.sh alns-reaction [parallel]   main experiment (reaction factor only)
#   bash run_irace.sh alns-full [parallel]       supplementary (all ALNS-RW parameters)
#   bash run_irace.sh drl-sa [parallel]          supplementary (SA of DRL-ALNS)
#   CHECK=1 bash run_irace.sh alns-reaction      only check the scenario
set -euo pipefail
SCENARIO="${1:?usage: run_irace.sh alns-reaction|alns-full|drl-sa [parallel]}"
PARALLEL="${2:-}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
if [[ ! -f "scenario-$SCENARIO.txt" ]]; then
    echo "Unknown scenario '$SCENARIO' (expected alns-reaction, alns-full or drl-sa)" >&2
    exit 1
fi
if [[ ! -s instances-tuning.txt ]]; then
    echo "instances-tuning.txt is missing: run 'python BPM_Generate_Tuning_Instances.py --split tuning' first" >&2
    exit 1
fi
mkdir -p "exec-$SCENARIO" "results-$SCENARIO/evaluations"
chmod +x "target-runner-$SCENARIO"
IRACE_BIN="${IRACE:-$(Rscript -e "cat(system.file(package='irace', 'bin', 'irace', mustWork=TRUE))")}"
ARGS=(--scenario "scenario-$SCENARIO.txt")
[[ -n "$PARALLEL" ]] && ARGS+=(--parallel "$PARALLEL")
if [[ "${CHECK:-0}" == "1" ]]; then
    "$IRACE_BIN" "${ARGS[@]}" --check
else
    "$IRACE_BIN" "${ARGS[@]}" 2>&1 | tee "results-$SCENARIO/irace-console.log"
fi
