# -*- coding: utf-8 -*-
"""Check the belief-response shape (target S(pi) and fast-share alpha(pi)) of screen policies."""
import os, sys, glob, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
torch.set_num_threads(2)
import final_analysis as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "05_results")

pis = np.linspace(0, 1, 41)
ips = np.arange(0, 300, 5.0)

for tag in sys.argv[1:] or ["scr_R3"]:
    d = os.path.join(RES, tag)
    cks = sorted(glob.glob(os.path.join(d, "ppo_seed*.pt")),
                 key=lambda f: int(re.search(r"seed(\d+)", f).group(1)))
    for ck in cks:
        sd = int(re.search(r"seed(\d+)", ck).group(1))
        ag = F.load_agent(ck)
        Q, A = F.policy_map(ag, pis, ips)
        S, AL = F.read_pi_curve(Q, A, ips, pis)
        h = F.hump_stats(S, pis)
        m = ~np.isnan(AL)
        slope = float(np.polyfit(pis[m], AL[m], 1)[0]) if m.sum() > 3 else float("nan")
        print("%s s%d | hump %s peak %.0f pi %.2f | S0 %.0f S1 %.0f amp %.0f | a-slope %.2f a0 %.2f a1 %.2f | S %s"
              % (tag, sd, h.get("hump"), h.get("peak", 0), h.get("pi_peak", 0),
                 h.get("s0", 0), h.get("s1", 0), h.get("amp", 0), slope,
                 AL[0] if m[0] else float("nan"), AL[-1] if m[-1] else float("nan"),
                 np.round(S, 0).astype(int).tolist()), flush=True)
