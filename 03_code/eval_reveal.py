# -*- coding: utf-8 -*-
"""Evaluate the state-revealed oracle policies (belief slot replaced by true z)."""
import os, sys, glob, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
torch.set_num_threads(2)
from ppo import PPOAgent
from env import P
import eval_utils as E

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "05_results")
TEST = list(range(500, 560))


def load(path, hidden=128):
    sd = torch.load(path, map_location="cpu")
    ag = PPOAgent(obs_dim=8, act_dim=2, qmax=P.Qmax, hidden=hidden)
    ag.net.load_state_dict(sd["state_dict"])
    return ag


tag = sys.argv[1] if len(sys.argv) > 1 else "ppo_reveal_r3"
d = os.path.join(RES, tag)
cks = sorted(glob.glob(os.path.join(d, "ppo_seed*.pt")),
             key=lambda f: int(re.search(r"seed(\d+)", f).group(1)))
costs, fills, cvars = [], [], []
for ck in cks:
    sd = int(re.search(r"seed(\d+)", ck).group(1))
    ag = load(ck)
    st = E.summarize(E.trace_agent(ag, TEST, T=500, reveal=True))
    costs.append(st["cost"]); fills.append(st["fill"]); cvars.append(st["cvar5"])
    print("REVEAL %s seed%d | TEST c %.1f f %.3f cv %.0f a %.2f"
          % (tag, sd, st["cost"], st["fill"], st["cvar5"], st["alpha"]), flush=True)
if costs:
    print("%s n=%d mean cost %.1f fill %.3f cvar %.0f costs %s"
          % (tag, len(costs), np.mean(costs), np.mean(fills), np.mean(cvars), np.round(costs, 1).tolist()))
