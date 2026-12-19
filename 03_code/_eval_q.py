# -*- coding: utf-8 -*-
"""Evaluate protocol-screen checkpoints on validation (400-449) and test (500-559) seeds.

Usage:  python _eval_q.py scr_R1 scr_R2 ...
Each tag is a folder under 05_results containing ppo_seed*.pt checkpoints.
Prints, per seed: VAL and TEST cost / fill / CVaR5 / mean alpha / fast-share.
"""
import os, sys, glob, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
torch.set_num_threads(4)
from ppo import PPOAgent
from env import P
import eval_utils as E

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "05_results")
VAL = list(range(400, 450))
TEST = list(range(500, 560))


def load(path, hidden=128):
    sd = torch.load(path, map_location="cpu")
    ag = PPOAgent(obs_dim=8, act_dim=2, qmax=P.Qmax, hidden=hidden)
    ag.net.load_state_dict(sd["state_dict"])
    return ag


if __name__ == "__main__":
    for tag in sys.argv[1:] or ["scr_R1"]:
        d = os.path.join(RES, tag)
        if not os.path.isdir(d):
            print("no dir", d)
            continue
        cks = sorted(glob.glob(os.path.join(d, "ppo_seed*.pt")),
                     key=lambda f: int(re.search(r"seed(\d+)", f).group(1)))
        if not cks:
            print(tag, "no checkpoints yet")
            continue
        costs, fills, cvars = [], [], []
        for ck in cks:
            sd = int(re.search(r"seed(\d+)", ck).group(1))
            ag = load(ck)
            sv = E.summarize(E.trace_agent(ag, VAL, T=500))
            st = E.summarize(E.trace_agent(ag, TEST, T=500))
            costs.append(st["cost"]); fills.append(st["fill"]); cvars.append(st["cvar5"])
            print("%s seed%d | VAL c %.1f f %.3f cv %.0f | TEST c %.1f f %.3f cv %.0f a %.2f"
                  % (tag, sd, sv["cost"], sv["fill"], sv["cvar5"],
                     st["cost"], st["fill"], st["cvar5"], st["alpha"]), flush=True)
        print("%s  n=%d  TEST mean cost %.1f  fill %.3f  cvar %.0f  | costs %s"
              % (tag, len(cks), np.mean(costs), np.mean(fills), np.mean(cvars),
                 np.round(costs, 1).tolist()), flush=True)
