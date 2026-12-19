# -*- coding: utf-8 -*-
"""fig_data2.py — build the plotting inputs for Figures 2 and 3 (R3 protocol).

Writes:
  05_results/exp/fig2_data_r3.npz   mean policy map + mean S(pi), alpha(pi) with seed bands
  05_results/exp/shock_paths_r3.json trajectories of on-hand stock and lost sales after the shock
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
torch.set_num_threads(2)

from ppo import PPOAgent
from env import P
import baselines as B
import eval_utils as E
import final_analysis as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "05_results")
EXP = os.path.join(RES, "exp")
TEST = list(range(500, 560))
T = 500
SHOCK = {"t0": 250, "dur": 10}
SEEDS = list(range(300, 312))

pis = np.linspace(0.0, 1.0, 41)
ips = np.linspace(0.0, 900.0, 46)

# ---------- policy maps: mean over 12 seeds ----------
Qm, Am = [], []
Sm, Alm = [], []
for sd in SEEDS:
    ag = F.load_agent(os.path.join(RES, "ppo_main", "ppo_seed%d.pt" % sd))
    Q, A = F.policy_map(ag, pis, ips)
    Qm.append(Q); Am.append(A)
    S, AL = F.read_pi_curve(Q, A, ips, pis)
    Sm.append(S); Alm.append(AL)
Qm = np.array(Qm); Am = np.array(Am)
Sarr = np.array(Sm); Aarr = np.array(Alm)
S_mean = np.nanmean(Sarr, axis=0); S_lo = np.nanpercentile(Sarr, 10, axis=0); S_hi = np.nanpercentile(Sarr, 90, axis=0)
A_mean = np.nanmean(Aarr, axis=0); A_lo = np.nanpercentile(Aarr, 10, axis=0); A_hi = np.nanpercentile(Aarr, 90, axis=0)
np.savez_compressed(os.path.join(EXP, "fig2_data_r3.npz"),
                    pis=pis, ips=ips, Q=Qm.mean(0), A=Am.mean(0), Q_seeds=Qm, A_seeds=Am,
                    S_mean=S_mean, S_lo=S_lo, S_hi=S_hi,
                    alpha_mean=A_mean, alpha_lo=A_lo, alpha_hi=A_hi)
print("fig2 data saved; S_mean range %.0f..%.0f, alpha %.2f..%.2f"
      % (np.nanmin(S_mean), np.nanmax(S_mean), np.nanmin(A_mean), np.nanmax(A_mean)))

# ---------- shock trajectories ----------
out = {}
xs, lost = [], []
for sd in SEEDS:
    ag = F.load_agent(os.path.join(RES, "ppo_main", "ppo_seed%d.pt" % sd))
    tr = E.trace_agent(ag, TEST, T=T, shock=SHOCK)
    xs.append(np.mean([t["x"] for t in tr], axis=0))
    lost.append(np.mean([t["D"] - t["y"] for t in tr], axis=0))
    out["rl_seed%d" % sd] = np.mean([t["x"] for t in tr], axis=0).tolist()
out["rl_mean"] = np.mean(xs, axis=0).tolist()
out["rl_lost"] = np.mean(lost, axis=0).tolist()
out["rl_lost_q25"] = np.percentile(np.array(lost), 25, axis=0).tolist()
out["rl_lost_q75"] = np.percentile(np.array(lost), 75, axis=0).tolist()

policies = {
    "(S)-HW": B.RSHistory(W=180, k=1.25),
    "(S)-Belief": B.RSBelief(k=0.50),
    "(S)-Oracle": B.RSOracle(k=0.75),
    "(S)-Belief+fast": B.RSBelief(k=0.50, alpha_gain=0.25),
}
for nm, pol in policies.items():
    tr = E.trace_policy(pol, TEST, T=T, shock=SHOCK)
    out[nm] = np.mean([t["x"] for t in tr], axis=0).tolist()
    out[nm + "_lost"] = np.mean([t["D"] - t["y"] for t in tr], axis=0).tolist()

json.dump(out, open(os.path.join(EXP, "shock_paths_r3.json"), "w"))
print("shock paths saved; keys", list(out.keys()))
