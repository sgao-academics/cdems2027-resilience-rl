# -*- coding: utf-8 -*-
"""tune_baselines.py — tune every plug-in rule on a HELD-OUT validation set
(seeds 400-449), then score on the 60 test paths (seeds 500-559).

Saves every grid point (validation + test metrics) to 05_results/exp/tuning_grid.json.
"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import baselines as B
import eval_utils as E

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "05_results", "exp", "tuning_grid.json")
VAL = list(range(400, 450))
TEST = list(range(500, 560))
T = 500

KEYS = ["cost", "fill", "stockout", "cvar5", "bullwhip", "alpha", "x_mean"]


def measure(pol):
    a = E.summarize(E.trace_policy(pol, VAL, T=T))
    b = E.summarize(E.trace_policy(pol, TEST, T=T))
    return ({k: float(a[k]) for k in KEYS}, {k: float(b[k]) for k in KEYS})


def family(name, cfgs):
    rows = []
    t0 = time.time()
    for i, (lab, pol) in enumerate(cfgs):
        v, t = measure(pol)
        rows.append({"label": lab, "val": v, "test": t})
    print("family %-16s %3d configs  %.0fs" % (name, len(rows), time.time() - t0), flush=True)
    return rows


def grid():
    out = {}
    # (S)-HW : W, k
    cfgs = []
    for W in [15, 20, 30, 45, 60, 90, 120, 180]:
        for k in [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]:
            cfgs.append(("W=%d,k=%.2f" % (W, k), B.RSHistory(W=W, k=k)))
    out["(S)-HW"] = family("(S)-HW", cfgs)

    # (S)-Static : W=30, red=1.3, k
    cfgs = [("k=%.2f" % k, B.RSStatic(W=30, k=k))
            for k in [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]]
    out["(S)-Static"] = family("(S)-Static", cfgs)

    # (S)-CUSUM
    cfgs = []
    for k in [1.0, 1.25, 1.5, 2.0]:
        for h in [3.0, 4.0, 5.0]:
            for hold in [6, 12, 18]:
                cfgs.append(("k=%.2f,h=%.1f,hold=%d" % (k, h, hold),
                             B.RSCusum(k=k, h_cusum=h, hold=hold)))
    out["(S)-CUSUM"] = family("(S)-CUSUM", cfgs)

    # (S)-Oracle (plug-in with true regime)
    cfgs = [("k=%.2f" % k, B.RSOracle(k=k))
            for k in [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]]
    out["(S)-Oracle"] = family("(S)-Oracle", cfgs)

    # (S)-Belief
    ks = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]
    out["(S)-Belief"] = family("(S)-Belief",
                               [("k=%.2f" % k, B.RSBelief(k=k)) for k in ks])

    # (S)-Belief+fast
    cfgs = []
    for g in [0.25, 0.5, 0.75, 1.0]:
        for k in ks:
            cfgs.append(("k=%.2f,g=%.2f" % (k, g), B.RSBelief(k=k, alpha_gain=g)))
    out["(S)-Belief+fast"] = family("(S)-Belief+fast", cfgs)

    # (S)-Belief+quad : non-monotone allowed (hump)
    cfgs = []
    for k in [0.75, 1.0, 1.25, 1.5]:
        for q in [-200.0, -100.0, 0.0, 100.0, 200.0, 300.0, 400.0]:
            cfgs.append(("k=%.2f,q=%.0f" % (k, q), B.RSBelief(k=k, quad=q)))
    out["(S)-Belief+quad"] = family("(S)-Belief+quad", cfgs)
    return out


if __name__ == "__main__":
    res = grid()
    json.dump(res, open(OUT, "w"))
    print("\nsaved", OUT)
    for fam, rows in res.items():
        best = min(rows, key=lambda r: r["val"]["cost"])
        print("%-16s best VAL %-18s val cost %.1f fill %.3f | TEST cost %.1f fill %.3f cvar %.0f"
              % (fam, best["label"], best["val"]["cost"], best["val"]["fill"],
                 best["test"]["cost"], best["test"]["fill"], best["test"]["cvar5"]))
