# -*- coding: utf-8 -*-
"""eval_screen.py — evaluate protocol-screen checkpoints on the VALIDATION seeds."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
torch.set_num_threads(4)
from ppo import PPOAgent
from env import P
import eval_utils as E

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "05_results")
VAL = list(range(400, 450))

def load(path, hidden=128):
    sd = torch.load(path, map_location="cpu")
    ag = PPOAgent(obs_dim=8, act_dim=2, qmax=P.Qmax, hidden=hidden)
    ag.net.load_state_dict(sd["state_dict"])
    return ag

if __name__ == "__main__":
    tags = sys.argv[1:] or ["scr_P1", "scr_P2", "scr_P3", "scr_P4", "scr_P5"]
    for tag in tags:
        d = os.path.join(RES, tag)
        if not os.path.isdir(d):
            continue
        for sd in [100, 101, 102]:
            ck = os.path.join(d, "ppo_seed%d.pt" % sd)
            if not os.path.exists(ck):
                continue
            ag = load(ck)
            tr = E.trace_agent(ag, VAL, T=500)
            s = E.summarize(tr)
            lst = ag.net.log_std.detach().numpy()
            print("%s seed%d  cost %.1f fill %.3f cvar %.0f alpha %.2f  log_std %s"
                  % (tag, sd, s["cost"], s["fill"], s["cvar5"], s["alpha"],
                     np.round(lst, 2).tolist()), flush=True)
