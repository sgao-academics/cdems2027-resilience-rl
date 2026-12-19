# -*- coding: utf-8 -*-
"""_val_means.py — validation-side mean cost/fill/CVaR for the screening protocols."""
import os, sys, glob, re, json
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


tags = sys.argv[1:]
out = {}
for tag in tags:
    d = os.path.join(RES, tag)
    cks = sorted(glob.glob(os.path.join(d, "ppo_seed*.pt")),
                 key=lambda f: int(re.search(r"seed(\d+)", f).group(1)))
    rows = []
    for ck in cks:
        sd = int(re.search(r"seed(\d+)", ck).group(1))
        ag = load(ck)
        m = E.summarize(E.trace_agent(ag, VAL, T=500))
        rows.append(dict(seed=sd, cost=float(m["cost"]), fill=float(m["fill"]),
                         cvar5=float(m["cvar5"]), alpha=float(m["alpha"])))
        print("%s seed%d VAL c %.1f f %.3f cv %.0f a %.2f" %
              (tag, sd, m["cost"], m["fill"], m["cvar5"], m["alpha"]), flush=True)
    out[tag] = dict(rows=rows,
                    mean_cost=float(np.mean([r["cost"] for r in rows])),
                    mean_fill=float(np.mean([r["fill"] for r in rows])),
                    mean_cvar=float(np.mean([r["cvar5"] for r in rows])))
    print("%s  n=%d  VAL mean cost %.1f fill %.3f cvar %.0f" %
          (tag, len(rows), out[tag]["mean_cost"], out[tag]["mean_fill"], out[tag]["mean_cvar"]),
          flush=True)

p = os.path.join(ROOT, "05_results", "exp", "screening_val.json")
json.dump(out, open(p, "w"), indent=1)
print("saved", p)
