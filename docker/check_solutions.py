#!/usr/bin/env python3
"""Independent check of recorded DG-SQP solutions (no code of the repository is used).

For evenly spaced converged solutions of each problem: roll the inputs out with
our own model, evaluate the constraints, fit one common multiplier vector (>= 0)
to the stationarity conditions of all players (non-negative least squares over
the nearly active constraints), and solve every player's best response with
IPOPT/MUMPS from the given solution while the other players keep their inputs.

usage: check_solutions.py KIND FILE.pkl COUNT [KIND FILE.pkl COUNT ...]
KIND: comp (racetrack), curve (Table I) or merge
"""
import sys
import pickle

import casadi as ca
import numpy as np
from scipy.optimize import nnls

DT = 0.1
ACTIVE = 1e-2       # constraints above -ACTIVE may carry a multiplier
KKT_TOL = 2e-3      # twice the solver's tolerance of 1e-3
GAIN_TOL = 1e-2     # best-response gain, relative to max(1, |cost|)
L_TRACK = [[2.251, 0], [3.62068553, 1.1525], [0.901, 0], [1.60247536, -1.0201675], [0.15, 0],
           [3.85844912, 1.2281825], [2.25454, 0], [1.91735719, 1.2206275], [0.905905, 0]]


def bicycle(segments, drag, slip):
    """Euler step of the kinematic bicycle in (px, py, v, e_psi, s, e_y)."""
    q, u = ca.SX.sym('q', 6), ca.SX.sym('u', 2)
    total = sum(seg[0] for seg in segments)
    s = q[4] - total * ca.floor(q[4] / total)
    kappa, heading, begin = 0, 0, 0
    for length, radius in segments:
        if radius:
            inside = ca.logic_and(s >= begin, s < begin + length)
            kappa = kappa + ca.if_else(inside, 1 / radius, 0)
            heading = heading + ca.fmin(ca.fmax(s - begin, 0), length) / radius
        begin += length
    beta = ca.atan(0.5 * ca.tan(u[1]))
    yaw_rate = q[2] * ca.sin(beta) / 0.13
    ds = q[2] * ca.cos(q[3]) / (1 - q[5] * kappa)
    dq = ca.vertcat(q[2] * ca.cos(q[3] + heading + beta), q[2] * ca.sin(q[3] + heading + beta),
                    u[0] - (drag * q[2] * ca.fabs(q[2]) + slip * yaw_rate ** 2) / 2.366,
                    yaw_rate - kappa * ds, ds, q[2] * ca.sin(q[3]))
    return ca.Function('f', [q, u], [q + DT * dq])


def unicycle():
    """Third-order Runge-Kutta step of the unicycle in (px, py, v, psi)."""
    def rate(x, u):
        return ca.vertcat(x[2] * ca.cos(x[3]), x[2] * ca.sin(x[3]), u[0], u[1])
    q, u = ca.SX.sym('q', 4), ca.SX.sym('u', 2)
    k1 = DT * rate(q, u)
    k2 = DT * rate(q + k1 / 2, u)
    k3 = DT * rate(q - k1 + 2 * k2, u)
    return ca.Function('f', [q, u], [q + (k1 + 4 * k2 + k3) / 6])


class Game:
    """Single-shooting form of one game: costs J_i(u) and constraints c(u) <= 0."""

    def __init__(self, kind, horizon, theta=None):
        self.kind, self.horizon = kind, horizon
        self.players = 3 if kind == 'merge' else 2
        if kind == 'merge':
            self.step, self.nq = unicycle(), 4
        elif kind == 'comp':
            self.step, self.nq = bicycle(L_TRACK, 0.0, 0.0), 6
        else:
            angle = np.deg2rad(theta)
            self.step, self.nq = bicycle([[1, 0], [8, 8 / angle], [5, 0]], 0.1, 0.1), 6
        self.x0 = ca.SX.sym('x0', self.players * self.nq)
        self.u = [ca.SX.sym(f'u{i}', 2, horizon) for i in range(self.players)]
        self.build()

    def build(self):
        paths = []
        for i in range(self.players):
            states = [self.x0[i * self.nq:(i + 1) * self.nq]]
            for k in range(self.horizon):
                states.append(self.step(states[-1], self.u[i][:, k]))
            paths.append(states)
        own = [self.own_constraints(i, paths[i]) for i in range(self.players)]
        radius = 0.1 if self.kind == 'merge' else 0.2
        shared, self.pairs = [], []
        for i in range(self.players):
            for j in range(i + 1, self.players):
                for k in range(1, self.horizon + 1):
                    gap = paths[i][k][:2] - paths[j][k][:2]
                    shared.append((2 * radius) ** 2 - ca.sumsqr(gap))
                    self.pairs.append((i, j))
        self.owner = np.concatenate([np.full(o.shape[0], i) for i, o in enumerate(own)])
        self.c = ca.vertcat(*own, *shared)
        self.costs = [self.cost(i, paths) for i in range(self.players)]
        flat = [ca.vec(u) for u in self.u]
        grads = [ca.gradient(self.costs[i], flat[i]) for i in range(self.players)]
        self.f = ca.Function('game', [ca.vertcat(*flat), self.x0], [
            ca.vertcat(*self.costs), self.c, ca.vertcat(*grads),
            ca.jacobian(self.c, ca.vertcat(*flat)),
            ca.horzcat(*[ca.vertcat(*[paths[i][k] for i in range(self.players)])
                         for k in range(self.horizon + 1)])])
        self.solvers = []
        opts = {'print_time': False, 'error_on_fail': False, 'ipopt': {
            'print_level': 0, 'sb': 'yes', 'linear_solver': 'mumps', 'max_iter': 500,
            'mu_init': 1e-6, 'bound_push': 1e-8, 'bound_frac': 1e-8, 'tol': 1e-8}}
        for i in range(self.players):
            others = ca.vertcat(*[flat[j] for j in range(self.players) if j != i], self.x0)
            rows = self.rows(i)
            self.solvers.append(ca.nlpsol('br', 'ipopt', {
                'x': flat[i], 'p': others, 'f': self.costs[i], 'g': self.c[rows]}, opts))

    def rows(self, i):
        n_own = len(self.owner)
        return ([k for k in range(n_own) if self.owner[k] == i]
                + [n_own + k for k, pair in enumerate(self.pairs) if i in pair])

    def own_constraints(self, i, states):
        out = []
        if self.kind == 'merge':
            bound = [2.0, 4.5]
        else:
            bound = [2.1, 0.436]
        for k in range(self.horizon):
            u = self.u[i][:, k]
            out += [u - bound, -u - bound]
            if self.kind != 'merge':
                change = u - (self.u[i][:, k - 1] if k else ca.DM.zeros(2))
                out += [change - [1.0, 0.45], -change - [1.0, 0.45]]
        for q in states[1:]:
            if self.kind != 'merge':
                width = 0.55 - 0.1 if self.kind == 'comp' else 1.0
                out += [q[5] - width, -q[5] - width]
                continue
            out += [q[2] - 2, -q[2] - 2]
            if i < 2:
                out += [q[1] - 0.2, 0.1 - q[1]]
            else:  # the car on the 15 degree ramp
                sn, cs = np.sin(np.pi / 12), np.cos(np.pi / 12)
                left, right = 1.5 + 0.3 * cs / sn, 1.5 + 0.3 / sn
                out += [ca.if_else(q[0] < left, -sn * (q[0] - left) + cs * (q[1] - 0.3) + 0.1,
                                   q[1] - 0.2),
                        ca.if_else(q[0] < right, sn * (q[0] - right) - cs * q[1] + 0.1,
                                   0.1 - q[1])]
        return ca.vertcat(*out)

    def cost(self, i, paths):
        total = 0
        if self.kind == 'merge':
            goal = ca.DM([[4.0, 4.5, 4.25][i], 0.15, 0.3, 0])
            for k, q in enumerate(paths[i]):
                err = q - goal
                stage = 0.5 * ca.dot(ca.DM([1, 10, 1, 1]) * err, err)
                total = total + (10 * stage if k == self.horizon else stage)
            return total + 0.05 * ca.sumsqr(self.u[i])
        w_in, progress, compete = (0.1, 0, 1) if self.kind == 'comp' else (1, 10, 5)
        for k in range(self.horizon):
            u = self.u[i][:, k]
            last = self.u[i][:, k - 1] if k else ca.DM.zeros(2)
            total = total + 0.5 * w_in * ca.sumsqr(u) + 0.5 * ca.sumsqr(u - last)
        s_own, s_other = paths[i][-1][4], paths[1 - i][-1][4]
        return total - progress * s_own + compete * ca.atan(s_other - s_own)

    def check(self, rec):
        u = [rec['u'][:, 2 * i:2 * i + 2].ravel() for i in range(self.players)]
        cost, c, grad, jac, path = (np.array(v) for v in self.f(np.concatenate(u), rec['x0']))
        c, grad, cost = c.ravel(), grad.ravel(), cost.ravel()
        rows = np.where(c > -ACTIVE)[0]
        lam = np.zeros(len(c))
        if len(rows):
            lam[rows] = nnls(jac[rows].T, -grad)[0]
        out = dict(model=np.abs(path.T - rec['q']).max(), violation=max(0, c.max()),
                   stationarity=np.abs(grad + jac.T @ lam).max(),
                   complementarity=np.abs(lam * c).max(), gain=0.0, move=0.0, solved=True)
        for i, solver in enumerate(self.solvers):
            fixed = np.concatenate([u[j] for j in range(self.players) if j != i] + [rec['x0']])
            # the best response may use the same small violations as the given solution
            limit = np.maximum(c[self.rows(i)], 0)
            sol = solver(x0=u[i], p=fixed, lbg=-np.inf, ubg=limit)
            out['solved'] &= bool(solver.stats()['success'])
            gain = (cost[i] - float(sol['f'])) / max(1, abs(cost[i]))
            if gain > out['gain']:
                out['gain'] = gain
                out['move'] = np.abs(np.array(sol['x']).ravel() - u[i]).max()
        return out


def main():
    total, good_kkt, good_br = 0, 0, 0
    by_stop = {'conv_abs_tol': [0, 0], 'conv_rel_tol': [0, 0]}  # [KKT ok, solutions]
    args = sys.argv[1:]
    for kind, name, count in zip(args[0::3], args[1::3], args[2::3]):
        with open(name, 'rb') as f:
            records = [r for r in pickle.load(f) if r['solver'] == 'dgsqp' and r['converged']]
        picks = [records[k] for k in np.unique(np.linspace(0, len(records) - 1, int(count)).astype(int))]
        games = {}
        for rec in picks:
            theta = [45, 75, 90][rec['problem'] // 4] if kind == 'curve' else None
            key = (rec['N'], theta)
            if key not in games:
                games[key] = Game(kind, rec['N'], theta)
            res = games[key].check(rec)
            kkt = max(res['violation'], res['stationarity'], res['complementarity']) < KKT_TOL
            best = res['solved'] and res['gain'] < GAIN_TOL
            total, good_kkt, good_br = total + 1, good_kkt + kkt, good_br + best
            by_stop[rec['msg']][0] += kkt
            by_stop[rec['msg']][1] += 1
            print(f"{kind:5s} N={rec['N']} theta={theta} sample {rec['index'] + 1:4d} {rec['msg']} | "
                  f"model diff {res['model']:.1e} | violation {res['violation']:.1e} | "
                  f"stationarity {res['stationarity']:.1e} | complementarity {res['complementarity']:.1e} | "
                  f"best-response gain {res['gain']:.1e} (input change {res['move']:.2f}, "
                  f"IPOPT {'ok' if res['solved'] else 'FAILED'}) | "
                  f"{'KKT ok' if kkt else 'KKT NO'}, {'no player improves' if best else 'IMPROVES' if res['solved'] else 'undecided'}")
    print(f'[check] {total} solutions: KKT within {KKT_TOL}: {good_kkt}; '
          f'no player improves by more than {GAIN_TOL}: {good_br}')
    print('[check] KKT by type of stop: ' + '; '.join(
        f'{name} {ok} of {n}' for name, (ok, n) in by_stop.items()))
    return 0 if good_kkt >= 0.95 * total and good_br >= 0.9 * total else 1


if __name__ == '__main__':
    sys.exit(main())
