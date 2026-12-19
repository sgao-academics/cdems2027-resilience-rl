# -*- coding: utf-8 -*-
"""sm_extras.py — extra numbers for the Supplementary Material.

Writes 05_results/exp/sm_extras.json with:
  val_rl      : the twelve reported policies on the 50 validation paths (400-449)
  bc          : behaviour-cloning diagnostics (fit error, implied target curve,
                and the same curve after the fast-share bias shift)
  curves      : per-seed alpha slope / alpha max / band hump flags (from final_main2)
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
torch.set_num_threads(4)

from env import SupplyEnv, P
from ppo import PPOAgent
from baselines import RSBelief
import eval_utils as E
import final_analysis2 as F
import bc_warmstart as BCW

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, "05_results", "exp")
RES = os.path.join(ROOT, "05_results")

VAL = list(range(400, 450))
TEST = list(range(500, 560))
T = 500
MAIN = list(range(300, 312))

out = {}

# ---------- 1. validation-side metrics of the twelve reported policies ----------
val_rl = {}
for sd in MAIN:
    ag = F.load_agent(os.path.join(RES, "ppo_main", "ppo_seed%d.pt" % sd))
    m = E.summarize(E.trace_agent(ag, VAL, T=T))
    val_rl[sd] = {k: float(m[k]) for k in F.KEYS}
    print("val", sd, {k: round(val_rl[sd][k], 3) for k in ("cost", "fill", "cvar5")}, flush=True)
out["val_rl"] = val_rl
out["val_rl_mean"] = {k: float(np.mean([val_rl[s][k] for s in val_rl])) for k in F.KEYS}
out["val_rl_sd"] = {k: float(np.std([val_rl[s][k] for s in val_rl], ddof=1)) for k in F.KEYS}

# ---------- 2. behaviour-cloning diagnostics ----------
O, A = BCW.collect()
ck = torch.load(os.path.join(RES, "bc_init", "bc_init.pt"), map_location="cpu")
ag = PPOAgent(obs_dim=8, act_dim=2, qmax=P.Qmax, hidden=128)
ag.net.load_state_dict(ck["state_dict"])
with torch.no_grad():
    pred = ag.net.actor(torch.tensor(O)).numpy()
rmse0 = float(np.sqrt(((pred[:, 0] - A[:, 0]) ** 2).mean()))
rmse1 = float(np.sqrt(((pred[:, 1] - A[:, 1]) ** 2).mean()))
print("bc rmse", rmse0, rmse1, flush=True)

pis = np.linspace(0.0, 1.0, 41)
ips = np.linspace(0.0, 900.0, 46)
bc = {"n_steps": int(len(O)), "rmse_target": rmse0, "rmse_alpha": rmse1}
Q0, A0 = F.policy_map(ag, pis, ips)
S0, AL0 = F.read_pi_curve(Q0, A0, ips, pis)
bc["target_before"] = {"pi": pis.tolist(), "S": S0.tolist(), "alpha": AL0.tolist()}
bc["hump_before"] = F.hump_stats(S0, pis)

with torch.no_grad():
    ag.net.actor[-1].bias[1] += 0.9
Q1, A1 = F.policy_map(ag, pis, ips)
S1, AL1 = F.read_pi_curve(Q1, A1, ips, pis)
bc["target_after"] = {"pi": pis.tolist(), "S": S1.tolist(), "alpha": AL1.tolist()}
bc["hump_after"] = F.hump_stats(S1, pis)
bc["alpha_after_mean"] = float(np.nanmean(AL1))
bc["alpha_before_max"] = float(np.nanmax(AL0))
out["bc"] = bc
print("bc hump before", bc["hump_before"], flush=True)
print("bc hump after", bc["hump_after"], float(np.nanmean(AL1)), flush=True)

# ---------- 3. per-seed curve summaries ----------
R = json.load(open(os.path.join(EXP, "final_main2.json"), encoding="utf-8"))
cur = {}
for sd, cv in R["policy_curves"].items():
    h = cv["hump"] or {}
    b1 = cv["band250_350"] or {}
    b2 = cv["band350_450"] or {}
    cur[sd] = dict(hump=bool(h.get("hump")), amp=float(h.get("amp", 0)),
                   pi_peak=float(h.get("pi_peak", 0)), s0=float(h.get("s0", 0)),
                   s1=float(h.get("s1", 0)), peak=float(h.get("peak", 0)),
                   band1=bool(b1.get("hump")), band2=bool(b2.get("hump")),
                   alpha_slope=float(cv["alpha_slope"]), alpha_max=float(cv["alpha_max"]))
out["curves"] = cur

json.dump(out, open(os.path.join(EXP, "sm_extras.json"), "w"), indent=1)
print("saved", os.path.join(EXP, "sm_extras.json"))
