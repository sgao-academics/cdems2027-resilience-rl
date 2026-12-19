# -*- coding: utf-8 -*-
"""_belief_diag.py — belief quality diagnostics for the twelve reported policies."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
torch.set_num_threads(4)

import eval_utils as E
import final_analysis2 as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "05_results")
EXP = os.path.join(ROOT, "05_results", "exp")
TEST = list(range(500, 560))

rows = {}
for sd in range(300, 312):
    ag = F.load_agent(os.path.join(RES, "ppo_main", "ppo_seed%d.pt" % sd))
    tr = E.trace_agent(ag, TEST, T=500)
    z1, z0 = [], []
    for t in tr:
        z = t["z"]; pi = t["pi"]
        if (z == 1).any():
            z1.append(pi[z == 1].mean()); z0.append(pi[z == 0].mean())
    rows[sd] = dict(pi_z1=float(np.mean(z1)), pi_z0=float(np.mean(z0)))
    print("seed", sd, round(rows[sd]["pi_z1"], 3), round(rows[sd]["pi_z0"], 3), flush=True)

out = dict(per_seed=rows,
           pi_z1=float(np.mean([r["pi_z1"] for r in rows.values()])),
           pi_z0=float(np.mean([r["pi_z0"] for r in rows.values()])))
json.dump(out, open(os.path.join(EXP, "belief_diag.json"), "w"), indent=1)
print("mean", out["pi_z1"], out["pi_z0"])
