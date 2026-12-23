#!/usr/bin/env python3
"""Compare the recorded runs with the numbers of the paper (criteria C1 to C4).

usage: evaluate.py FOLDER [--quick]
FOLDER holds comp*.pkl, curve*.pkl, merge*.pkl and ablation*.pkl. --quick judges the short
demo: few samples, so wider limits (about two standard deviations), and no C2 and C4.
"""
import glob
import os
import pickle
import sys

import numpy as np

# Table I: rows theta = 45, 75, 90; columns N = 10, 15, 20, 25
CONV = {'dgsqp': [200, 199, 199, 185, 200, 199, 195, 169, 200, 197, 193, 172],
        'algames': [200, 199, 189, 172, 200, 192, 180, 136, 198, 193, 167, 142]}
FAIL = {'dgsqp': [0] * 12, 'algames': [0, 0, 9, 16, 0, 6, 16, 39, 1, 4, 24, 43]}
MAX_IT = {'dgsqp': [0, 1, 1, 15, 0, 1, 5, 31, 0, 3, 7, 28],
          'algames': [0, 1, 2, 12, 0, 2, 4, 25, 1, 3, 9, 15]}
SOLVES = {'dgsqp': [3, 6, 14, 17, 3, 9, 21, 25, 4, 9, 25, 17],
          'algames': [9, 16, 28, 36, 12, 23, 39, 64, 12, 28, 57, 77]}
TIME = [.02, .06, .24, .49, .03, .09, .44, .89, .03, .10, .41, .47]


def load(folder, prefix):
    records = []
    for name in sorted(glob.glob(os.path.join(folder, prefix + '*.pkl'))):
        with open(name, 'rb') as f:
            records += pickle.load(f)
    return sorted(records, key=lambda r: (r['problem'], r['index']))


def stats(records):
    conv = [r for r in records if r['converged']]

    def mean(key):
        return np.mean([r[key] for r in conv]) if conv else np.nan
    return dict(n=len(records), conv=len(conv), rel=sum(r['msg'] == 'conv_rel_tol' for r in conv),
                fail=sum(r['msg'] in ('diverged', 'qp_fail') for r in records),
                max_it=sum(r['msg'] == 'max_it' for r in records),
                iters=mean('iters'), solves=mean('solves'), time=mean('time'),
                time_sd=np.std([r['time'] for r in conv]) if conv else np.nan,
                fast=np.mean([r['time'] < 0.8 for r in conv]) if conv else np.nan)


def pick(records, solver, problem=None):
    return [r for r in records if r['solver'] == solver
            and (problem is None or r['problem'] == problem)]


def feasible_failures(records, solver):
    failed = [r for r in pick(records, solver) if not r['converged']]
    return sum(r['cond']['p_feas'] <= 1e-3 for r in failed), len(failed)


def racetrack(records, quick=False):
    dg, al = stats(pick(records, 'dgsqp')), stats(pick(records, 'algames'))
    paper = {'DG-SQP': (814, 13, 185), 'ALGAMES': (618, 203, 179)}
    for name, s in (('DG-SQP', dg), ('ALGAMES', al)):
        print(f"C1 racetrack {name:7s}: converged {s['conv']}/{s['n']} ({100 * s['conv'] / s['n']:.1f} %), "
              f"diverged or QP failure {s['fail']}, max iterations {s['max_it']}; paper of 1000: "
              f"{paper[name]} | iterations {s['iters']:.1f}, time {s['time']:.3f} s")
    p_dg, p_al = dg['conv'] / dg['n'], al['conv'] / al['n']
    print(f'C1 ratio DG-SQP / ALGAMES {p_dg / p_al:.3f} (paper 1.317)')
    if quick:
        first = [r for r in pick(records, 'dgsqp') if r['index'] < al['n']]
        same = sum(r['converged'] for r in first)
        print(f"C1 on the same {al['n']} samples: DG-SQP {same}, ALGAMES {al['conv']}")
        return abs(p_dg - .814) <= .12 and same >= al['conv']
    return abs(p_dg - .814) <= .05 and abs(p_al - .618) <= .05 and p_dg / p_al >= 1.2


def table_one(records):
    close = {'dgsqp': 0, 'algames': 0}
    ahead, big_gaps = 0, 0
    for c in range(12):
        both = {}
        for solver in close:
            s = both[solver] = stats(pick(records, solver, c))
            scaled = 200 * s['conv'] / s['n']
            close[solver] += abs(scaled - CONV[solver][c]) <= 15
            print(f"C2 theta={[45, 75, 90][c // 4]} N={[10, 15, 20, 25][c % 4]} {solver:7s}: "
                  f"conv {s['conv']}/{s['n']} (paper {CONV[solver][c]}/200), "
                  f"fail {s['fail']} ({FAIL[solver][c]}), max it {s['max_it']} ({MAX_IT[solver][c]}), "
                  f"solves {s['solves']:.1f} ({SOLVES[solver][c]}), time {s['time']:.3f}({s['time_sd']:.3f}) s"
                  + (f' ({TIME[c]:.2f})' if solver == 'dgsqp' else ''))
        if CONV['dgsqp'][c] - CONV['algames'][c] >= 10:
            big_gaps += 1
            ahead += (both['dgsqp']['conv'] / both['dgsqp']['n']
                      > both['algames']['conv'] / both['algames']['n'])
    for solver in close:
        ok, n = feasible_failures(records, solver)
        print(f'C2 {solver}: {close[solver]}/12 cells within 15; '
              f'{ok} of {n} failed trials end feasible to 1e-3')
    print(f'C2 DG-SQP ahead in {ahead}/{big_gaps} cells with a gap of 10 or more in the paper')
    return min(close.values()) >= 11 and ahead == big_gaps


def merge(records, quick=False):
    s = stats(pick(records, 'dgsqp'))
    print(f"C3 ramp merge: converged {s['conv']}/{s['n']} ({100 * s['conv'] / s['n']:.1f} %, paper 99.3 %), "
          f"iterations {s['iters']:.1f} (12), time {s['time']:.2f} s (0.46), "
          f"{100 * s['fast']:.0f} % within 0.8 s (96 %)")
    return s['conv'] / s['n'] >= (.95 if quick else .98) and abs(s['iters'] - 12) <= 3


def ablation(records):
    ok = False
    for n in sorted({r['N'] for r in records}):
        med = {}
        for name in ('sqgames_all', 'sqgames_none'):
            rec = [r for r in records if r['N'] == n and r['name'] == name]
            med[name] = np.median([r['cond']['stat'] for r in rec])
            print(f"C4 ablation N={n} {name:12s}: median stationarity {med[name]:.3e}, "
                  f"converged {sum(r['converged'] for r in rec)}/{len(rec)}")
        if n == 25:
            print('C4 paper at N=25: 9.369e-04 with and 19.76 without the proposed parts')
            ok = med['sqgames_all'] <= 1e-3 and med['sqgames_none'] >= 1
    return ok


def main():
    folder = sys.argv[1]
    quick = '--quick' in sys.argv[2:]
    parts = [('comp', lambda r: racetrack(r, quick)), ('merge', lambda r: merge(r, quick))]
    if not quick:
        parts += [('curve', table_one), ('ablation', ablation)]
    passed = True
    for prefix, fn in parts:
        records = load(folder, prefix)
        if not records:
            print(f'{prefix}: no records')
            passed = False
            continue
        good = bool(fn(records))
        print(f'  -> {prefix}: {"PASS" if good else "FAIL"}')
        passed &= good
    print(f'[evaluate] {"PASS" if passed else "FAIL"}')
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())
