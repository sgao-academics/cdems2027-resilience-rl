# -*- coding: utf-8 -*-
"""Quick evaluation of variant RL policies (TEST seeds, variant parameters)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
torch.set_num_threads(2)
from ppo import PPOAgent
from env import P
import eval_utils as E
from variants import make_params, VARIANTS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "05_results")
TEST = list(range(500, 560))
VAL = list(range(400, 450))


def load(path, hidden=128):
    sd = torch.load(path, map_location="cpu")
    ag = PPOAgent(obs_dim=8, act_dim=2, qmax=P.Qmax, hidden=hidden)
    ag.net.load_state_dict(sd["state_dict"])
    return ag


names = sys.argv[1:] or ["Ldis4", "Ldis6", "Ldis10", "p10_10", "p10_25", "nodrop"]
for nm in names:
    p = make_params(VARIANTS[nm])
    cs = []
    for sd in [300, 301, 302, 303]:
        ck = os.path.join(RES, "ppo_var_" + nm, "ppo_seed%d.pt" % sd)
        if not os.path.exists(ck):
            continue
        ag = load(ck)
        st = E.summarize(E.trace_agent(ag, TEST, T=500, p=p))
        cs.append((st["cost"], st["fill"], st["cvar5"], st["alpha"]))
        print("%-8s s%d | TEST c %.1f f %.3f cv %.0f a %.2f"
              % (nm, sd, st["cost"], st["fill"], st["cvar5"], st["alpha"]), flush=True)
    if cs:
        a = np.array(cs)
        print("%-8s n=%d mean cost %.1f fill %.3f cvar %.0f a %.2f | costs %s"
              % (nm, len(cs), a[:, 0].mean(), a[:, 1].mean(), a[:, 2].mean(), a[:, 3].mean(),
                 np.round(a[:, 0], 1).tolist()), flush=True)
