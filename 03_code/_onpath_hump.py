# -*- coding: utf-8 -*-
"""_onpath_hump.py - does the hump survive on the realised paths, seed by seed?

For each of the 12 trained policies, roll it over the 60 test paths (500 periods),
record (pi_t, target_t = IP_{t-1} + Q_t), bin the target by pi, and apply the same
hump rule used on the censoring-free slice (S6): the maximum bin must lie strictly
inside the belief range and exceed the mean target at the two ends by >= 5 units.

Ends: pi < 0.05 and pi >= 0.95.  Interior bins: the occupancy grid of S14.
Writes 05_results/exp/onpath_hump.json.
"""
import os, sys, json
import numpy as np
import torch

torch.set_num_threads(2)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from env import SupplyEnv
from final_analysis2 import load_agent, MAIN_SEEDS, TEST, T

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, "05_results", "exp")

BINS = np.array([0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0])


def roll(ag, seeds=TEST, T=T):
    pis, targs, cens = [], [], []
    for s in seeds:
        env = SupplyEnv(seed=s, T=T)
        obs = env.reset()
        for t in range(T):
            ip = env.x + float(env.qs.sum()) + float(env.qf.sum())
            Q, al = ag.policy_action(obs)
            obs, r, done, info = env.step((Q, al))
            pis.append(float(env.pi)); targs.append(float(ip + Q))
            cens.append(1 if info["censored"] else 0)
            if done:
                break
    return np.array(pis), np.array(targs), np.array(cens)


def main():
    per = {}
    amps = []
    humps = []
    for sd in MAIN_SEEDS:
        ag = load_agent(os.path.join(ROOT, "05_results", "ppo_main", "ppo_seed%d.pt" % sd))
        pi, tg, ce = roll(ag)
        lo = tg[pi < 0.05].mean()
        hi = tg[pi >= 0.95].mean()
        bins = []
        for i in range(len(BINS) - 1):
            m = (pi >= BINS[i]) & (pi < BINS[i + 1] + (1e-9 if i == len(BINS) - 2 else 0))
            if m.sum() >= 10:
                bins.append(dict(lo=float(BINS[i]), hi=float(BINS[i + 1]),
                                 n=int(m.sum()), target=float(tg[m].mean())))
        inner = [b for b in bins if b["lo"] >= 0.05 and b["hi"] <= 0.95]
        peak = max(inner, key=lambda b: b["target"])
        amp = peak["target"] - max(lo, hi)
        # same rule as on the slice: the peak must be interior (neither end bin)
        hump = bool(amp >= 5.0 and peak["lo"] > 0 and peak["hi"] < 1.0)
        per[sd] = dict(lo=float(lo), hi=float(hi), peak=peak, amp=float(amp), hump=hump,
                       bins=bins, cens=float(ce.mean()))
        amps.append(amp); humps.append(hump)
        print("seed %d: lo %.1f hi %.1f peak %.1f (pi %.2f-%.2f) amp %+.1f hump %s  [cens %.3f]"
              % (sd, lo, hi, peak["target"], peak["lo"], peak["hi"], amp, hump, ce.mean()), flush=True)
    out = dict(seeds=[int(s) for s in MAIN_SEEDS], amps=[float(a) for a in amps],
               humps=[bool(h) for h in humps], n_humps=int(sum(humps)), per_seed=per)
    json.dump(out, open(os.path.join(EXP, "onpath_hump.json"), "w"), indent=1)
    print("n humps on realised paths: %d of %d" % (out["n_humps"], len(humps)))


if __name__ == "__main__":
    main()
