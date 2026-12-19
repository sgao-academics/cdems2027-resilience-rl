# -*- coding: utf-8 -*-
"""final_analysis2.py — all numbers for the revised manuscript (R3 protocol).

Reads:  ppo_main/ppo_seed{300..311}.pt   (12 seeds, protocol R3)
        ppo_reveal_r3/ppo_seed{300..303}.pt  (state-revealed oracle, protocol R3)
        ppo_var_<name>/ppo_seed{300..303}.pt (6 parameter variants, protocol R3)
        exp/tuning_grid.json             (199 baseline configurations)
Writes: exp/final_main2.json, exp/policy_maps12_r3.npz
"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
torch.set_num_threads(2)

from env import SupplyEnv, P
from ppo import PPOAgent
import baselines as B
import eval_utils as E
from variants import make_params, VARIANTS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, "05_results", "exp")
RES = os.path.join(ROOT, "05_results")
TEST = list(range(500, 560))
VAL = list(range(400, 450))
T = 500
BLOCK = 52
SHOCK = {"t0": 250, "dur": 10}
KEYS = ["cost", "fill", "stockout", "cvar5", "bullwhip", "alpha", "x_mean"]
MAIN_SEEDS = list(range(300, 312))
REVEAL_SEEDS = list(range(300, 304))
VAR_SEEDS = list(range(300, 304))


def load_agent(path, hidden=128, qmax=250.0):
    sd = torch.load(path, map_location="cpu")
    ag = PPOAgent(obs_dim=8, act_dim=2, qmax=qmax, hidden=hidden)
    ag.net.load_state_dict(sd["state_dict"])
    return ag


def path_arrays(tr):
    c = np.array([t["cost"].mean() for t in tr], float)
    lost = np.array([(t["D"] - t["y"]).sum() for t in tr], float)
    dem = np.array([t["D"].sum() for t in tr], float)
    blocks = np.array([[t["cost"][i:i + BLOCK].sum()
                        for i in range(0, len(t["cost"]) - BLOCK + 1, BLOCK)] for t in tr], float)
    return c, lost, dem, blocks


def boot(c, lost, dem, blocks, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    Pn = len(c)
    out = np.zeros((n, 3))
    for b in range(n):
        idx = rng.integers(0, Pn, Pn)
        out[b, 0] = c[idx].mean()
        out[b, 1] = 1.0 - lost[idx].sum() / dem[idx].sum()
        bl = blocks[idx].ravel()
        q = np.quantile(bl, 0.95)
        out[b, 2] = bl[bl >= q].mean()
    return {k: [float(np.percentile(out[:, i], 2.5)), float(np.percentile(out[:, i], 97.5))]
            for i, k in enumerate(["cost", "fill", "cvar5"])}


def decompose(tr):
    hold, lost_c, pur = [], [], []
    for t in tr:
        Q = t["Q"]; al = t["alpha"]
        Qf = np.round(Q * al); Qs = np.round(Q) - Qf
        hold.append(float(np.mean(t["x"])))
        lost_c.append(float(np.mean((t["D"] - t["y"]) * P.b)))
        pur.append(float(np.mean(1.5 * Qf + 1.0 * Qs)))
    return dict(hold=float(np.mean(hold)), lost=float(np.mean(lost_c)),
                purchase=float(np.mean(pur)))


def policy_map(ag, pis, ips, qmax=250.0):
    Q = np.zeros((len(ips), len(pis))); A = np.zeros_like(Q)
    for i, ip in enumerate(ips):
        for j, pi in enumerate(pis):
            mu = (1 - pi) * P.mu0 + pi * P.mu1
            x = min(ip, 300.0); qsum = max(ip - x, 0.0)
            obs = np.array([min(x, P.nx) / P.nx, min(qsum, P.nq) / P.nq, 0.0, pi,
                            mu / P.ny, mu / P.ny, 0.0, min(ip, P.nip) / P.nip],
                           dtype=np.float32)
            q, al = ag.policy_action(obs)
            Q[i, j] = q; A[i, j] = al
    return Q, A


def read_pi_curve(Q, A, ips, pis, qmax=250.0, rows_mask=None):
    """implied target S*(pi) and fast share; rows at the Q-cap are dropped."""
    S = np.full(len(pis), np.nan); AL = np.full(len(pis), np.nan)
    for j in range(len(pis)):
        m = (Q[:, j] > 1e-6) & (Q[:, j] < qmax - 1e-6)
        if rows_mask is not None:
            m = m & rows_mask
        if m.sum() >= 3:
            S[j] = np.median(ips[m] + Q[m, j])
            AL[j] = np.mean(A[m, j])
    return S, AL


def hump_stats(S, pis):
    v = ~np.isnan(S)
    if v.sum() < 10:
        return dict(hump=None)
    Sv = S[v]; pv = pis[v]
    k = int(np.argmax(Sv))
    s_at = lambda x: float(np.interp(x, pv, Sv))
    s0, s1 = s_at(0.0), s_at(1.0)
    peak = float(Sv[k])
    interior = (k > 0) and (k < len(Sv) - 1)
    return dict(hump=bool(interior and peak > s0 + 5 and peak > s1 + 5),
                peak=peak, pi_peak=float(pv[k]), s0=s0, s1=s1,
                amp=float(peak - max(s0, s1)))


def plugin_target(k, pis):
    out = []
    for pi in pis:
        mu = (1 - pi) * P.mu0 + pi * P.mu1
        m2 = (1 - pi) * (P.sd0 ** 2 + P.mu0 ** 2) + pi * (P.sd1 ** 2 + P.mu1 ** 2)
        sd = max(np.sqrt(max(m2 - mu * mu, 1.0)), 1.0)
        L = P.L_slow + pi * (P.L_slow_dis - P.L_slow)
        out.append(mu * (L + 1) + k * sd * np.sqrt(L + 1))
    return np.array(out)


def main():
    out = {"test_seeds": TEST, "val_seeds": VAL}

    # ---------- 1. RL: 12 seeds (protocol R3) ----------
    rl_tr, rl_m, rl_paths = {}, {}, {}
    for sd in MAIN_SEEDS:
        ck = os.path.join(RES, "ppo_main", "ppo_seed%d.pt" % sd)
        if not os.path.exists(ck):
            print("missing", ck); continue
        ag = load_agent(ck)
        tr = E.trace_agent(ag, TEST, T=T)
        rl_tr[sd] = tr
        rl_m[sd] = E.summarize(tr)
        rl_paths[sd] = path_arrays(tr)
        print("rl seed", sd, {k: round(rl_m[sd][k], 3) for k in KEYS}, flush=True)
    n = len(rl_m)
    out["rl_seeds"] = rl_m
    out["rl_mean"] = {k: float(np.mean([rl_m[s][k] for s in rl_m])) for k in KEYS}
    out["rl_sd"] = {k: float(np.std([rl_m[s][k] for s in rl_m], ddof=1)) for k in KEYS}
    out["rl_se"] = {k: float(out["rl_sd"][k] / np.sqrt(n)) for k in KEYS}
    c = np.mean([rl_paths[s][0] for s in rl_paths], axis=0)
    lost = np.mean([rl_paths[s][1] for s in rl_paths], axis=0)
    dem = rl_paths[MAIN_SEEDS[0]][2]
    blocks = np.mean([rl_paths[s][3] for s in rl_paths], axis=0)
    out["boot_rl"] = boot(c, lost, dem, blocks)
    # seed-level t interval (df = n-1)
    tcrit = 2.228 if n == 12 else 2.201
    out["boot_rl_seed_ci"] = {k: [float(out["rl_mean"][k] - tcrit * out["rl_se"][k]),
                                  float(out["rl_mean"][k] + tcrit * out["rl_se"][k])] for k in KEYS}
    decs = [decompose(rl_tr[s]) for s in rl_tr]
    out["decomp_rl"] = {k: float(np.mean([d[k] for d in decs])) for k in decs[0]}
    print("RL mean", {k: round(out["rl_mean"][k], 3) for k in KEYS}, flush=True)
    print("RL sd  ", {k: round(out["rl_sd"][k], 3) for k in KEYS}, flush=True)

    # ---------- 2. tuned baselines from tuning_grid.json ----------
    tg = json.load(open(os.path.join(EXP, "tuning_grid.json")))
    out["tuning"] = {}
    fam_builders = {
        "(S)-HW": lambda lab: B.RSHistory(W=int(lab.split(",")[0].split("=")[1]),
                                          k=float(lab.split("k=")[1])),
        "(S)-Static": lambda lab: B.RSStatic(W=30, k=float(lab.split("=")[1])),
        "(S)-CUSUM": lambda lab: B.RSCusum(k=float(lab.split("k=")[1].split(",")[0]),
                                           h_cusum=float(lab.split("h=")[1].split(",")[0]),
                                           hold=int(lab.split("hold=")[1])),
        "(S)-Oracle": lambda lab: B.RSOracle(k=float(lab.split("=")[1])),
        "(S)-Belief": lambda lab: B.RSBelief(k=float(lab.split("=")[1])),
        "(S)-Belief+fast": lambda lab: B.RSBelief(k=float(lab.split("k=")[1].split(",")[0]),
                                                 alpha_gain=float(lab.split("g=")[1])),
        "(S)-Belief+quad": lambda lab: B.RSBelief(k=float(lab.split("k=")[1].split(",")[0]),
                                                  quad=float(lab.split("q=")[1])),
    }
    rl_fill = out["rl_mean"]["fill"]
    for fam, rows in tg.items():
        best = min(rows, key=lambda r: r["val"]["cost"])
        ok = [r for r in rows if r["val"]["fill"] >= rl_fill]
        mf = min(ok, key=lambda r: r["val"]["cost"]) if ok else None
        rec = {"best_val": best, "matched_fill": mf}
        for key, r in [("best_val", best), ("matched_fill", mf)]:
            if r is None:
                continue
            pol = fam_builders[fam](r["label"])
            tr = E.trace_policy(pol, TEST, T=T)
            rec[key + "_trace_metrics"] = E.summarize(tr)
            rec[key + "_boot"] = boot(*path_arrays(tr))
            rec[key + "_decomp"] = decompose(tr)
        out["tuning"][fam] = rec
        print("tuned %-16s %-22s test cost %.1f fill %.3f cvar %.0f"
              % (fam, best["label"], best["test"]["cost"], best["test"]["fill"], best["test"]["cvar5"]),
              flush=True)
        if mf:
            print("        matched-fill %-18s test cost %.1f fill %.3f cvar %.0f"
                  % (mf["label"], mf["test"]["cost"], mf["test"]["fill"], mf["test"]["cvar5"]), flush=True)

    # ---------- 3. belief ablation (12 seeds) ----------
    prior = P.p01 / (P.p01 + P.p10)
    abl = {}
    for sd in rl_m:
        ag = load_agent(os.path.join(RES, "ppo_main", "ppo_seed%d.pt" % sd))
        tr = E.trace_agent(ag, TEST, T=T, pi_override=prior)
        abl[sd] = E.summarize(tr)
    out["ablation_no_belief"] = abl
    out["ablation_mean"] = {k: float(np.mean([abl[s][k] for s in abl])) for k in KEYS}
    out["ablation_sd"] = {k: float(np.std([abl[s][k] for s in abl], ddof=1)) for k in KEYS}
    print("ablation no-belief cost %.1f" % out["ablation_mean"]["cost"], flush=True)

    # ---------- 4. shock (12 seeds) + tuned baselines ----------
    shock = {}
    for sd in rl_m:
        ag = load_agent(os.path.join(RES, "ppo_main", "ppo_seed%d.pt" % sd))
        tr = E.trace_agent(ag, TEST, T=T, shock=SHOCK)
        shock["rl_seed%d" % sd] = {"t250": E.shock_window_stats(tr, t0=250, H=52),
                                   "t300": E.shock_window_stats(tr, t0=300, H=52)}
    for fam, rec in out["tuning"].items():
        pol = fam_builders[fam](rec["best_val"]["label"])
        tr = E.trace_policy(pol, TEST, T=T, shock=SHOCK)
        shock[fam] = {"t250": E.shock_window_stats(tr, t0=250, H=52),
                      "t300": E.shock_window_stats(tr, t0=300, H=52)}
    out["shock"] = shock
    for w in ["t250", "t300"]:
        f = [shock["rl_seed%d" % s][w]["shock_fill"] for s in rl_m]
        h = shock["(S)-HW"][w]["shock_fill"]
        print("shock %s  RL fill %.3f  HW tuned %.3f" % (w, np.mean(f), h), flush=True)

    # ---------- 5. regime-revealed oracle RL (4 seeds) ----------
    rev = {}
    for sd in REVEAL_SEEDS:
        ck = os.path.join(RES, "ppo_reveal_r3", "ppo_seed%d.pt" % sd)
        if not os.path.exists(ck):
            continue
        ag = load_agent(ck)
        tr = E.trace_agent(ag, TEST, T=T, reveal=True)
        rev[sd] = E.summarize(tr)
        print("reveal", sd, {k: round(rev[sd][k], 3) for k in KEYS}, flush=True)
    if rev:
        out["reveal"] = rev
        out["reveal_mean"] = {k: float(np.mean([rev[s][k] for s in rev])) for k in KEYS}

    # ---------- 6. policy maps (12 seeds) ----------
    pis = np.linspace(0.0, 1.0, 41)
    ips = np.linspace(0.0, 900.0, 46)
    Qm, Am = [], []
    curves = {}
    band1 = (ips >= 250) & (ips < 350)
    band2 = (ips >= 350) & (ips < 450)
    for sd in rl_m:
        ag = load_agent(os.path.join(RES, "ppo_main", "ppo_seed%d.pt" % sd))
        Q, A = policy_map(ag, pis, ips)
        Qm.append(Q); Am.append(A)
        S, AL = read_pi_curve(Q, A, ips, pis)
        hs = hump_stats(S, pis)
        Sb1, _ = read_pi_curve(Q, A, ips, pis, rows_mask=band1)
        Sb2, _ = read_pi_curve(Q, A, ips, pis, rows_mask=band2)
        curves[sd] = {"S": S.tolist(), "A": AL.tolist(), "hump": hs,
                      "band250_350": hump_stats(Sb1, pis), "band350_450": hump_stats(Sb2, pis),
                      "alpha_slope": float(AL[~np.isnan(AL)][-1] - AL[~np.isnan(AL)][0]),
                      "alpha_max": float(np.nanmax(AL))}
        print("map seed", sd, hs, "alpha", round(curves[sd]["alpha_slope"], 3), flush=True)
    np.savez_compressed(os.path.join(EXP, "policy_maps12_r3.npz"),
                        pis=pis, ips=ips, Q=np.array(Qm), A=np.array(Am))
    out["policy_curves"] = curves
    out["pis"] = pis.tolist()
    out["plugin_target"] = plugin_target(1.0, pis).tolist()

    # ---------- 7. parameter variants (4 seeds each + a small tuned rule grid) ----------
    variants = {}
    for nm, ov in VARIANTS.items():
        if nm == "base":
            continue
        p = make_params(ov)
        rec = {"params": ov}
        per = {}
        for sd in VAR_SEEDS:
            ck = os.path.join(RES, "ppo_var_" + nm, "ppo_seed%d.pt" % sd)
            if not os.path.exists(ck):
                continue
            ag = load_agent(ck)
            tr = E.trace_agent(ag, TEST, T=T, p=p)
            per[sd] = E.summarize(tr)
        if not per:
            continue
        rec["rl"] = per
        rec["rl_mean"] = {k: float(np.mean([per[s][k] for s in per])) for k in KEYS}
        # small validation-tuned rule grid in this parameter world
        rows = []
        for k in [0.5, 0.75, 1.0, 1.25, 1.5]:
            for g in [0.25, 0.5, 0.75]:
                pol = B.RSBelief(k=k, alpha_gain=g, p=p)
                v = E.summarize(E.trace_policy(pol, VAL, T=T, p=p))
                t = E.summarize(E.trace_policy(pol, TEST, T=T, p=p))
                rows.append({"label": "k=%.2f,g=%.2f" % (k, g), "val": v, "test": t})
        best = min(rows, key=lambda r: r["val"]["cost"])
        rec["rule_best"] = best
        # plug-in without the fast lever at k=0.5 (same as base tuned belief rule)
        pol0 = B.RSBelief(k=0.5, alpha_gain=0.0, p=p)
        rec["belief_k05"] = {"val": E.summarize(E.trace_policy(pol0, VAL, T=T, p=p)),
                             "test": E.summarize(E.trace_policy(pol0, TEST, T=T, p=p))}
        variants[nm] = rec
        print("variant %-8s RL cost %.1f fill %.3f cvar %.0f | best rule %s cost %.1f"
              % (nm, rec["rl_mean"]["cost"], rec["rl_mean"]["fill"], rec["rl_mean"]["cvar5"],
                 best["label"], best["test"]["cost"]), flush=True)
    out["variants"] = variants

    json.dump(out, open(os.path.join(EXP, "final_main2.json"), "w"), indent=1)
    print("saved final_main2.json", flush=True)


if __name__ == "__main__":
    main()
