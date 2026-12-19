# -*- coding: utf-8 -*-
"""_numbers2.py — print every number the revised manuscript needs, from final_main2.json
plus a few on-the-fly quantities (belief quality, per-path paired differences)."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
torch.set_num_threads(2)
from ppo import PPOAgent
from env import P
import baselines as B
import eval_utils as E

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, "05_results", "exp")
RES = os.path.join(ROOT, "05_results")
TEST = list(range(500, 560))
T = 500

R = json.load(open(os.path.join(EXP, "final_main2.json")))
tg = json.load(open(os.path.join(EXP, "tuning_grid.json")))

print("### RL 12-seed mean/sd")
for k in ["cost", "fill", "stockout", "cvar5", "bullwhip", "x_mean", "alpha"]:
    print("  %-9s %.3f  sd %.3f  se %.3f  CI %s" % (k, R["rl_mean"][k], R["rl_sd"][k], R["rl_se"][k],
                                                    np.round(R["boot_rl_seed_ci"][k], 3).tolist()))
print("  decomp", {k: round(v, 1) for k, v in R["decomp_rl"].items()})

print("\n### family table (tuned on val, scored on test)")
for fam, rec in R["tuning"].items():
    b = rec["best_val"]
    t = b["test"]
    print("  %-17s %-22s cost %6.1f fill %.3f stk %.3f cvar %6.0f bw %.2f x %5.1f alpha %.2f"
          % (fam, b["label"], t["cost"], t["fill"], t["stockout"], t["cvar5"], t["bullwhip"], t["x_mean"], t["alpha"]))
    m = rec["matched_fill"]
    if m:
        t2 = m["test"]
        print("  %-17s %-22s cost %6.1f fill %.3f stk %.3f cvar %6.0f bw %.2f x %5.1f alpha %.2f"
              % ("", m["label"], t2["cost"], t2["fill"], t2["stockout"], t2["cvar5"], t2["bullwhip"], t2["x_mean"], t2["alpha"]))
        print("     matched_fill boot", {k: [round(x, 1) for x in v] for k, v in rec["matched_fill_boot"].items()})
        print("     matched_fill decomp", {k: round(v, 1) for k, v in rec["matched_fill_decomp"].items()})
    print("     best boot cost", [round(x, 1) for x in rec["best_val_boot"]["cost"]],
          "cvar", [round(x, 1) for x in rec["best_val_boot"]["cvar5"]])

print("\n### relative gaps")
bf = R["tuning"]["(S)-Belief+fast"]["best_val"]["test"]
hw = R["tuning"]["(S)-HW"]["best_val"]["test"]
mf = R["tuning"]["(S)-Belief+fast"]["matched_fill"]["test"]
rl = R["rl_mean"]
for nm, t in [("Belief+fast", bf), ("HW", hw), ("Belief+fast@fill", mf)]:
    print("  vs %-16s cost %+.1f%%  fill %+.3fpp  cvar %+.1f%%"
          % (nm, 100 * (rl["cost"] / t["cost"] - 1), 100 * (rl["fill"] - t["fill"]), 100 * (rl["cvar5"] / t["cvar5"] - 1)))

print("\n### fill frontier (pooled over all families, test)")
rows = []
for fam, rr in tg.items():
    for r in rr:
        rows.append((r["test"]["fill"], r["test"]["cost"], r["test"]["cvar5"], fam, r["label"]))
for thr in [0.970, 0.975, 0.980, 0.985, 0.986, 0.990]:
    c = sorted([x for x in rows if x[0] >= thr])
    print("  fill>=%.3f  best cost %.1f (fill %.3f cvar %.0f) %s %s"
          % (thr, c[0][1], c[0][0], c[0][2], c[0][3], c[0][4]))
print("  best cost at cost<=163.7: ", sorted([x for x in rows if x[1] <= 163.7], key=lambda x: -x[0])[:3])

print("\n### ablation / reveal")
a, rv = R["ablation_mean"], R["reveal_mean"]
print("  ablation  cost %.1f fill %.3f cvar %.0f  | delta cost %+.1f (%.1f%%)"
      % (a["cost"], a["fill"], a["cvar5"], a["cost"] - rl["cost"], 100 * (a["cost"] / rl["cost"] - 1)))
print("  reveal    cost %.1f fill %.3f cvar %.0f  | delta cost %+.1f (%.1f%%)"
      % (rv["cost"], rv["fill"], rv["cvar5"], rv["cost"] - rl["cost"], 100 * (rv["cost"] / rl["cost"] - 1)))
print("  reveal seeds", {s: round(v["cost"], 1) for s, v in R["reveal"].items()})

print("\n### shock")
for w in ["t250", "t300"]:
    rlf = [R["shock"]["rl_seed%s" % s][w] for s in R["rl_seeds"]]
    print("  %s RL fill %.3f deficit %.1f recover %.1f" % (w, np.mean([x["shock_fill"] for x in rlf]),
                                                             np.mean([x["shock_deficit"] for x in rlf]),
                                                             np.mean([x["shock_recover"] for x in rlf])))
    for fam in ["(S)-HW", "(S)-Belief", "(S)-Belief+fast", "(S)-Oracle"]:
        d = R["shock"][fam][w]
        print("        %-16s fill %.3f deficit %.1f recover %.1f" % (fam, d["shock_fill"], d["shock_deficit"], d["shock_recover"]))

print("\n### hump")
hs = [cv["hump"] for cv in R["policy_curves"].values()]
nh = sum(1 for h in hs if h and h.get("hump"))
amps = [h["amp"] for h in hs if h and h.get("hump")]
peaks = [h["pi_peak"] for h in hs if h and h.get("hump")]
print("  hump %d/12  amp %.1f-%.1f (median %.1f)  pi_peak %.2f-%.2f (median %.2f)"
      % (nh, min(amps), max(amps), np.median(amps), min(peaks), max(peaks), np.median(peaks)))
b1 = [cv["band250_350"] for cv in R["policy_curves"].values()]
b2 = [cv["band350_450"] for cv in R["policy_curves"].values()]
print("  band250-350 hump %d/12 ; band350-450 hump %d/12 (None %d)"
      % (sum(1 for h in b1 if h and h.get("hump")), sum(1 for h in b2 if h and h.get("hump")),
         sum(1 for h in b2 if not h or h.get("hump") is None)))
sl = [cv["alpha_slope"] for cv in R["policy_curves"].values()]
print("  alpha slope %.2f-%.2f (median %.2f); alpha_max %.2f-%.2f"
      % (min(sl), max(sl), np.median(sl), min(cv["alpha_max"] for cv in R["policy_curves"].values()),
         max(cv["alpha_max"] for cv in R["policy_curves"].values())))
# mean curve shape
Sm = np.nanmean(np.array([cv["S"] for cv in R["policy_curves"].values()]), axis=0)
Am = np.nanmean(np.array([cv["A"] for cv in R["policy_curves"].values()]), axis=0)
pis = np.array(R["pis"])
print("  mean S: pi=0 %.0f, max %.0f at pi %.2f, pi=1 %.0f ; mean alpha: %.2f -> %.2f"
      % (Sm[0], np.nanmax(Sm), pis[int(np.nanargmax(Sm))], Sm[-1], Am[0], Am[-1]))

print("\n### variants")
for nm, rec in R["variants"].items():
    r, rb, bk = rec["rl_mean"], rec["rule_best"], rec["belief_k05"]
    print("  %-7s RL %.1f/%.3f/%.0f (a %.2f) | rule %s %.1f/%.3f/%.0f | belief %.1f/%.3f/%.0f"
          % (nm, r["cost"], r["fill"], r["cvar5"], r["alpha"], rb["label"], rb["test"]["cost"], rb["test"]["fill"],
             rb["test"]["cvar5"], bk["test"]["cost"], bk["test"]["fill"], bk["test"]["cvar5"]))

print("\n### belief quality (RL 12 seeds) + paired path differences vs HW / Belief+fast")
def load(ck):
    sd = torch.load(ck, map_location="cpu")
    ag = PPOAgent(obs_dim=8, act_dim=2, qmax=P.Qmax, hidden=128)
    ag.net.load_state_dict(sd["state_dict"])
    return ag
piz1, piz0, pcost = [], [], []
for s in range(300, 312):
    ag = load(os.path.join(RES, "ppo_main", "ppo_seed%d.pt" % s))
    tr = E.trace_agent(ag, TEST, T=T)
    sm = E.summarize(tr)
    piz1.append(sm["pi_z1"]); piz0.append(sm["pi_z0"])
    pcost.append(np.array([t["cost"].mean() for t in tr]))
pcost = np.mean(pcost, axis=0)
print("  pi|z=1 %.2f  pi|z=0 %.2f" % (np.mean(piz1), np.mean(piz0)))
from scipy import stats
for nm, pol in [("(S)-HW", B.RSHistory(W=180, k=1.25)),
                ("(S)-Belief+fast", B.RSBelief(k=0.50, alpha_gain=0.25)),
                ("(S)-Belief", B.RSBelief(k=0.50))]:
    tr = E.trace_policy(pol, TEST, T=T)
    c = np.array([t["cost"].mean() for t in tr])
    d = pcost - c
    tstat, p = stats.ttest_rel(pcost, c)
    print("  %-16s paired: mean diff %.2f (%+.1f%%) t=%.2f p=%.2g | paths better %d/60"
          % (nm, d.mean(), 100 * (pcost.mean() / c.mean() - 1), tstat, p, int((d < 0).sum())))
