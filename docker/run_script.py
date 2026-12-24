#!/usr/bin/env python3
"""Run one of the authors' Monte Carlo scripts unchanged and record every solve.

The scripts have `save_data = False` and fixed sample numbers. Instead of editing
them, this wrapper records the result of each DGSQP.solve / ALGAMES.solve call.
The random samples do not depend on the solvers, so solves can also be skipped
(to spread the slow ALGAMES solves over processes) without changing the samples.

usage: run_script.py SCRIPT OUTPUT.pkl [options]
"""
import argparse
import pdb
import pickle
import runpy
import time

import matplotlib
import numpy as np

from DGSQP.solvers.ALGAMES import ALGAMES
from DGSQP.solvers.DGSQP import DGSQP
from DGSQP.solvers.IBR import IBR


class EnoughSolves(Exception):
    """Raised to leave the authors' sampling loop."""


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('script')
    ap.add_argument('output')
    ap.add_argument('--dgsqp', type=int, default=-1,
                    help='solve only the first K samples of each problem with DG-SQP (-1: all)')
    ap.add_argument('--algames', type=int, default=-1, help='the same for ALGAMES')
    ap.add_argument('--stop', type=int, default=0,
                    help='leave the script after K samples of the first problem (0: run to the end)')
    ap.add_argument('--shard', default='0/1', help='i/n: only samples with index %% n == i')
    ap.add_argument('--only-n', type=int, default=0, help='skip all other horizons')
    return ap.parse_args()


def summarise(solver, info, x0, cpu, label):
    key = 'qp_solves' if label == 'dgsqp' else 'newton_solves'
    return dict(
        x0=x0, converged=bool(info['status']), msg=info['msg'],
        iters=int(info['num_iters']), solves=int(sum(d[key] for d in info['iter_data'])),
        time=float(info['time']), cpu=cpu,
        cond={k: float(v) for k, v in info['cond'].items()},
        u=np.array(solver.u_pred, dtype=float), q=np.array(solver.q_pred, dtype=float),
        lam=np.array(solver.l_pred, dtype=float).ravel() if label == 'dgsqp' else None)


def main():
    args = parse_args()
    shard, n_shards = (int(v) for v in args.shard.split('/'))
    matplotlib.use = lambda *a, **k: None  # the scripts ask for TkAgg; keep Agg
    # IBR.py stops in the debugger when IPOPT finds no best response. The racetrack
    # script handles that case itself (it keeps the PID warm start), so just continue.
    pdb.set_trace = lambda *a, **k: None
    records = []
    problems = {'dgsqp': [], 'algames': []}  # one entry per solver instance: [instance, count]

    def wrap(cls, label, limit):
        original = cls.solve

        def solve(self, states):
            found = [k for k, p in enumerate(problems[label]) if p[0] is self]
            if not found:
                problems[label].append([self, 0])
                found = [len(problems[label]) - 1]
            problem = found[0]
            index = problems[label][problem][1]
            problems[label][problem][1] += 1
            if args.stop and index >= args.stop:
                raise EnoughSolves
            if (0 <= limit <= index or index % n_shards != shard
                    or (args.only_n and self.N != args.only_n)):
                return {}
            x0 = np.asarray(self.joint_dynamics.state2q(states), dtype=float).ravel()
            start = time.process_time()
            info = original(self, states)
            rec = summarise(self, info, x0, time.process_time() - start, label)
            rec.update(solver=label, problem=problem, index=index, N=self.N,
                       name=self.solver_name)
            records.append(rec)
            return info
        cls.solve = solve

    def skip_unused_warm_starts():
        # The racetrack script builds an IBR warm start for every sample, which takes
        # longer than DG-SQP itself: leave it out for samples that no solver uses here.
        original = {name: getattr(IBR, name) for name in ('__init__', 'set_warm_start', 'step')}

        def init(self, joint_dynamics, costs, agent_constrs, shared_constrs, bounds, params):
            index = problems['dgsqp'][-1][1] if problems['dgsqp'] else 0
            self.unused = (index % n_shards != shard
                           or all(0 <= k <= index for k in (args.dgsqp, args.algames)))
            if self.unused:
                self.br_solvers = []
                self.q_pred = np.zeros((params.N + 1, joint_dynamics.n_q))
                self.u_pred = np.zeros((params.N, joint_dynamics.n_u))
            else:
                original['__init__'](self, joint_dynamics, costs, agent_constrs,
                                     shared_constrs, bounds, params)

        def warm(self, *a, **k):
            return None if self.unused else original['set_warm_start'](self, *a, **k)

        def step(self, *a, **k):
            return None if self.unused else original['step'](self, *a, **k)
        IBR.__init__, IBR.set_warm_start, IBR.step = init, warm, step

    skip_unused_warm_starts()
    wrap(DGSQP, 'dgsqp', args.dgsqp)
    wrap(ALGAMES, 'algames', args.algames)
    start = time.time()
    try:
        runpy.run_path(args.script, run_name='__main__')
    except EnoughSolves:
        pass
    with open(args.output, 'wb') as f:
        pickle.dump(records, f)
    print(f'[run_script] {len(records)} solves, {time.time() - start:.0f} s -> {args.output}')


if __name__ == '__main__':
    main()
