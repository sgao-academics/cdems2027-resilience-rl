# -*- coding: utf-8 -*-
"""_pf_lower_bound.py
Perfect-foresight (clairvoyant) lower bound for the 60 test paths.

For each test seed the exogenous process (regime path z_t and demand path D_t) is
action-independent: the environment draws z0, then per period one demand draw and
one regime-transition draw.  Replaying a seed therefore yields the exact same D_t
and z_t whatever the policy does.

On that realised path we solve the deterministic linear program

    min  sum_t [ h*e_t + b*(D_t - y_t) + c_s*Qs_t + c_f*Qf_t ]
    s.t. e_t = e_{t-1} + arr_t - y_t,   arr_t = init_t + fast(t-1) + slow orders
         y_t <= D_t,   y_t <= e_{t-1} + arr_t,   Qs_t, Qf_t, y_t, e_t >= 0

with continuous orders (a relaxation of the integer rounding used by the
environment), slow lead time 8 in disruption and 4 otherwise, fast lead time 1.
Any causal policy - in particular any policy that only sees sales - cannot beat
this clairvoyant optimum on the same path.  Writes exp/pf_lower_bound.json.
"""
import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix

from env import SupplyEnv, P

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, "05_results", "exp")
TEST = list(range(500, 560))
T = 500
LMAX = int(P.Lmax)


def exog_path(seed, T=T):
    """Replay the exogenous demand / regime path of a test seed."""
    env = SupplyEnv(seed=seed, T=T)
    env.reset()
    zs, Ds = [], []
    for _ in range(T):
        _, _, done, info = env.step((0.0, 0.0))
        zs.append(int(info["z"]))
        Ds.append(float(info["D"]))
        if done:
            break
    return np.array(zs), np.array(Ds)


def solve_path(zs, Ds):
    Tt = len(Ds)
    # variable blocks: qs (T), qf (T), y (T), e (T)
    n = 4 * Tt
    iq = lambda t: t
    if_ = lambda t: Tt + t
    iy = lambda t: 2 * Tt + t
    ie = lambda t: 3 * Tt + t

    c = np.zeros(n)
    for t in range(Tt):
        c[ie(t)] = P.h
        c[iy(t)] = -P.b
        c[iq(t)] = P.c_slow
        c[if_(t)] = P.c_fast
    const = P.b * Ds.sum()  # the b*D term

    Aeq = lil_matrix((Tt, n))
    beq = np.zeros(Tt)
    Aub = lil_matrix((2 * Tt, n))
    bub = np.zeros(2 * Tt)

    for t in range(Tt):
        # e_t - e_{t-1} + y_t - arr_t = 0   (e_{-1} = x_init, an exogenous constant)
        Aeq[t, ie(t)] = 1.0
        if t > 0:
            Aeq[t, ie(t - 1)] = -1.0
        Aeq[t, iy(t)] = 1.0
        rhs = 0.0
        # initial pipeline: 100 slow in slot 0..3 arrives at t=0..3 ; 100 fast at t=0
        if t < P.L_slow:
            rhs += P.qs_init
        if t == 0:
            rhs += P.qf_init + P.x_init
        # orders placed at k arrive at t
        for k in range(t):
            L = P.L_slow_dis if zs[k] == 1 else P.L_slow
            if k + L == t:
                Aeq[t, iq(k)] = -1.0
        if t - 1 >= 0:
            Aeq[t, if_(t - 1)] = -1.0
        beq[t] = rhs
        # y_t <= e_{t-1} + arr_t
        Aub[2 * t, iy(t)] = 1.0
        if t > 0:
            Aub[2 * t, ie(t - 1)] = -1.0
            for k in range(t):
                L = P.L_slow_dis if zs[k] == 1 else P.L_slow
                if k + L == t:
                    Aub[2 * t, iq(k)] = -1.0
            Aub[2 * t, if_(t - 1)] = -1.0
        bub[2 * t] = rhs
        # y_t <= D_t
        Aub[2 * t + 1, iy(t)] = 1.0
        bub[2 * t + 1] = Ds[t]

    bounds = [(0, None)] * n
    res = linprog(c, A_ub=Aub.tocsr(), b_ub=bub, A_eq=Aeq.tocsr(), b_eq=beq,
                  bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    total = res.fun + const
    return float(total), res


def main():
    out = {}
    for s in TEST:
        zs, Ds = exog_path(s)
        tot, res = solve_path(zs, Ds)
        out[s] = dict(total=float(tot), per_period=float(tot / len(Ds)))
        print(s, round(tot / len(Ds), 2), flush=True)
    arr = np.array([out[s]["per_period"] for s in TEST])
    summary = dict(mean=float(arr.mean()), sd=float(arr.std(ddof=1)),
                   p025=float(np.percentile(arr, 2.5)),
                   p975=float(np.percentile(arr, 97.5)))
    json.dump(dict(per_path=out, summary=summary), open(os.path.join(EXP, "pf_lower_bound.json"), "w"), indent=1)
    print("SUMMARY", summary)


if __name__ == "__main__":
    main()
