#!/usr/bin/env bash
# Play ARC-AGI-3 games with six harness agents per level, then score the runs.
#
#   scripts/run_all.sh comate out/comate              # CoMATE on all 25 games
#   scripts/run_all.sh none out/b6                    # B6 on all 25 games
#   scripts/run_all.sh comate out/comate ar25 cd82    # chosen games
#   JOBS=5 ROUTE_TIMEOUT=14400 scripts/run_all.sh none out/b6   # five games at a time
#
# Every agent gets 500 actions per level. A level all six agents fail gets one
# retry: B6 (none) retries until the agents stop by themselves, other methods get
# 1000 further actions per agent. ROUTE_TIMEOUT is the wall-clock limit in seconds
# for one agent on one level; MAX_LEVELS stops each game after that many levels.
set -euo pipefail
cd "$(dirname "$0")/.."
method=${1:?memory method: comate or none}
out=${2:?output directory}
shift 2
if [ $# -gt 0 ]; then
  games=("$@")
else
  games=($("${PYTHON:-python}" -c "import json; print(' '.join(g.lower() for g in json.load(open('config/human_baselines.json'))['levels']))"))
fi
printf '%s\n' "${games[@]}" | xargs -P "${JOBS:-1}" -I{} \
  "${PYTHON:-python}" run_n6.py --game {} --memory "$method" --out "$out" \
    --runs-root "${RUNS_ROOT:-runs}/$method" --route-timeout "${ROUTE_TIMEOUT:-14400}" ${MAX_LEVELS:+--max-levels "$MAX_LEVELS"}
"${PYTHON:-python}" scripts/score_runs.py "$out"
