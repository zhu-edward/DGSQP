#!/bin/bash
# All experiments of the ICRA paper with the authors' settings, seeds and sample
# numbers: about 16 CPU hours. The scripts of the repository run unchanged.
#
#   mkdir -m 777 results
#   docker run --rm -v "$PWD/results:/out" -e OUT=/out \
#       osrr/zhu-edward__dgsqp:demo bash /opt/demo/run_paper.sh
#
# OUT: folder for results; JOBS: number of parallel processes (default 2).
set -u
OUT=${OUT:-$(mktemp -d)}
JOBS=${JOBS:-2}
HERE=$(cd "$(dirname "$0")" && pwd)
cd /opt/DGSQP/scripts || exit 1

# name, script, options. DG-SQP first; ALGAMES is slow, so its solves are spread.
xargs -P "$JOBS" -L 1 bash -c 'name=$0; script=$1; shift
    python "'"$HERE"'/run_script.py" "$script" "'"$OUT"'/$name.pkl" "$@" > "'"$OUT"'/$name.log" 2>&1
    tail -n 1 "'"$OUT"'/$name.log"' <<'JOBS_END'
merge DGSQP_merge_monte_carlo.py --dgsqp -1
comp_dgsqp DGSQP_comp_monte_carlo.py --algames 0
curve_dgsqp DGSQP_ALGAMES_monte_carlo_curve.py --algames 0
ablation DGSQP_monte_carlo_ablation.py --dgsqp -1
comp_algames_0 DGSQP_comp_monte_carlo.py --dgsqp 0 --shard 0/2
comp_algames_1 DGSQP_comp_monte_carlo.py --dgsqp 0 --shard 1/2
curve_algames_25_0 DGSQP_ALGAMES_monte_carlo_curve.py --dgsqp 0 --only-n 25 --shard 0/2
curve_algames_25_1 DGSQP_ALGAMES_monte_carlo_curve.py --dgsqp 0 --only-n 25 --shard 1/2
curve_algames_20 DGSQP_ALGAMES_monte_carlo_curve.py --dgsqp 0 --only-n 20
curve_algames_15 DGSQP_ALGAMES_monte_carlo_curve.py --dgsqp 0 --only-n 15
curve_algames_10 DGSQP_ALGAMES_monte_carlo_curve.py --dgsqp 0 --only-n 10
JOBS_END

python "$HERE/evaluate.py" "$OUT" | tee "$OUT/evaluate.log"
python "$HERE/check_solutions.py" comp "$OUT/comp_dgsqp.pkl" 20 curve "$OUT/curve_dgsqp.pkl" 30 \
    merge "$OUT/merge.pkl" 10 | tee "$OUT/check.log"
