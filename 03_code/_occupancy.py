# -*- coding: utf-8 -*-
"""_occupancy.py
Where does the learned policy actually spend its belief?  And is the
knowledge of the policy-map slice (no censoring, sales at the mean) also
visible on the occupied paths, where censoring does occur?

Rolls the twelve trained policies over the 60 test paths (500 periods) and
records, per period, the belief pi_t, the implied order-up-to target
(IP_{t-1} + Q_t), whether the period was censored, and the regime z_t.
Writes exp/occupancy.json.
"""
import os
import sys
import json
import numpy as np
import torch

torch.set_num_threads(2)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from env import SupplyEnv, P
from final_analysis2 import load_agent, MAIN_SEEDS, TEST, T

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, "05_results", "exp")

BINS = np.array([0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0])


def roll(ag, seeds=TEST, T=T):
    pis, targs, cens, zs = [], [], [], []
    for s in seeds:
        env = SupplyEnv(seed=s, T=T)
        obs = env.reset()
        for t in range(T):
            ip = env.x + float(env.qs.sum()) + float(env.qf.sum())
            Q, al = ag.policy_action(obs)
            obs, r, done, info = env.step((Q, al))
            pis.append(float(env.pi))
            targs.append(float(ip + Q))
            cens.append(1.0 if info["censored"] else 0.0)
            zs.append(int(info["z"]))
            if done:
                break
    return (np.array(pis), np.array(targs), np.array(cens), np.array(zs))


def main():
    per_seed = {}
    PI, TG, CE, ZZ = [], [], [], []
    for sd in MAIN_SEEDS:
        ag = load_agent(os.path.join(ROOT, "05_results", "ppo_main", "ppo_seed%d.pt" % sd))
        pi, tg, ce, zz = roll(ag)
        PI.append(pi); TG.append(tg); CE.append(ce); ZZ.append(zz)
        per_seed[sd] = dict(pi=pi, tg=tg, ce=ce, zz=zz)
        print("seed", sd, "pi mean %.3f" % pi.mean(), "occ(pi<0.1) %.3f" % np.mean(pi < 0.1),
              flush=True)

    pi = np.concatenate(PI); tg = np.concatenate(TG)
    ce = np.concatenate(CE); zz = np.concatenate(ZZ)

    hist, _ = np.histogram(pi, bins=BINS)
    frac = (hist / hist.sum()).round(4).tolist()

    # on-path target profile by belief bin (pooled, and seed-level mean of bin means)
    prof = []
    for i in range(len(BINS) - 1):
        m = (pi >= BINS[i]) & (pi < BINS[i + 1] + (1e-9 if i == len(BINS) - 2 else 0))
        if m.sum() >= 50:
            # per-seed mean then average, so each seed counts once
            sm = []
            for sd in MAIN_SEEDS:
                d = per_seed[sd]
                mm = (d["pi"] >= BINS[i]) & (d["pi"] < BINS[i + 1])
                if mm.sum() >= 10:
                    sm.append(d["tg"][mm].mean())
            prof.append(dict(lo=float(BINS[i]), hi=float(BINS[i + 1]),
                             share=float(m.mean()),
                             target_pooled=float(tg[m].mean()),
                             target_seedmean=float(np.mean(sm)) if sm else None,
                             n_seeds=len(sm), n=int(m.sum())))
    out = dict(
        n_periods=int(len(pi)),
        pi_mean=float(pi.mean()),
        occupancy_hist=dict(bins=BINS.tolist(), frac=frac),
        share_lt_01=float(np.mean(pi < 0.1)),
        share_gt_09=float(np.mean(pi > 0.9)),
        share_mid=float(np.mean((pi >= 0.3) & (pi <= 0.7))),
        share_censored=float(ce.mean()),
        pi_mean_censored=float(pi[ce > 0.5].mean()),
        pi_mean_not_censored=float(pi[ce < 0.5].mean()),
        profile=prof,
        target_mean=float(tg.mean()),
        target_cv=float(tg.std() / tg.mean()),
    )
    json.dump(out, open(os.path.join(EXP, "occupancy.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
