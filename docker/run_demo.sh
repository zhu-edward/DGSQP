#!/bin/bash
# Short demo (about 5 minutes on 2 CPUs): the first 60 samples of the authors' ramp
# merge and racetrack experiments, compared with the success rates of the paper.
# Then, for information only, an independent check of 15 converged solutions.
# All experiments with full sample numbers: run_paper.sh.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${OUT:-$(mktemp -d)}
cd /opt/DGSQP/scripts || exit 1

run() {  # name, script, options
    local name=$1
    shift
    python "$HERE/run_script.py" "$1" "$OUT/$name.pkl" "${@:2}" > "$OUT/$name.log" 2>&1
    tail -n 1 "$OUT/$name.log"
}
echo "[demo] DG-SQP (ICRA 2023, commit 128ae50): ramp merge and racetrack, DG-SQP vs ALGAMES"
run merge DGSQP_merge_monte_carlo.py --stop 60 &
run comp DGSQP_comp_monte_carlo.py --stop 60 --algames 12 &
wait

status=0
python "$HERE/evaluate.py" "$OUT" --quick || status=1
echo
echo "[demo] For information, not part of the result: KKT residuals and best responses of 15 solutions"
python "$HERE/check_solutions.py" comp "$OUT/comp.pkl" 10 merge "$OUT/merge.pkl" 5
echo
if [ "$status" = 0 ]; then
    echo "[demo] RESULT: PASS (success rates agree with the paper on the first 60 samples)"
else
    echo "[demo] RESULT: FAIL (success rates do not agree with the paper)"
fi
exit "$status"
