# -*- coding: utf-8 -*-
"""variants.py — parameter variants for the sensitivity analysis, plus a
BC warm-start generator that works for any parameter object."""
import os, math, json
import numpy as np
import torch
from env import Params, SupplyEnv
from baselines import RSBelief
from ppo import PPOAgent

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "05_results")

VARIANTS = {
    "base":    {},
    "Ldis4":   {"L_slow_dis": 4},
    "Ldis6":   {"L_slow_dis": 6},
    "Ldis10":  {"L_slow_dis": 10},
    "p10_10":  {"p10": 0.10},
    "p10_25":  {"p10": 0.25},
    "nodrop":  {"mu1": 100.0},
}


def make_params(ov):
    p = Params()
    for k, v in ov.items():
        setattr(p, k, v)
    if p.L_slow_dis > p.Lmax:
        p.Lmax = int(p.L_slow_dis)
    return p


def bc_collect(p, n_seeds=60, T=400, k=1.5):
    O, A = [], []
    pol = RSBelief(k=k, alpha_gain=0.0, p=p)
    for s in range(1000, 1000 + n_seeds):
        env = SupplyEnv(p=p, seed=s, T=T)
        obs = env.reset(); pol.reset()
        done = False
        while not done:
            pol.observe(env.y, env)
            pi = float(obs[3])
            mu = (1 - pi) * p.mu0 + pi * p.mu1
            m2 = (1 - pi) * (p.sd0 ** 2 + p.mu0 ** 2) + pi * (p.sd1 ** 2 + p.mu1 ** 2)
            sd = max(math.sqrt(max(m2 - mu * mu, 1.0)), 1.0)
            L = p.L_slow + pi * (p.L_slow_dis - p.L_slow)
            S = mu * (L + 1) + k * sd * math.sqrt(L + 1)
            a0 = 2.0 * S / 1300.0 - 1.0
            O.append(obs); A.append([a0, -1.0])
            Q, al = pol.act(obs)
            obs, r, done, info = env.step((Q, al))
    return np.array(O, dtype=np.float32), np.array(A, dtype=np.float32)


def make_bc(p, outdir, k=1.5, seed=0):
    os.makedirs(outdir, exist_ok=True)
    ck = os.path.join(outdir, "bc_init.pt")
    if os.path.exists(ck):
        return ck
    O, A = bc_collect(p, k=k)
    torch.manual_seed(seed)
    agent = PPOAgent(obs_dim=8, act_dim=2, qmax=p.Qmax, seed=seed, hidden=128)
    opt = torch.optim.Adam(agent.net.actor.parameters(), lr=1e-3)
    Ot = torch.tensor(O); At = torch.tensor(A)
    n = len(O)
    for ep in range(40):
        perm = torch.randperm(n)
        for i in range(0, n, 512):
            j = perm[i:i + 512]
            pred = agent.net.actor(Ot[j])
            loss = ((pred - At[j]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        agent.net.log_std.fill_(-1.0)
    torch.save({"state_dict": agent.net.state_dict()}, ck)
    return ck


if __name__ == "__main__":
    for nm, ov in VARIANTS.items():
        if nm == "base":
            continue
        p = make_params(ov)
        out = os.path.join(RES, "bc_init_" + nm)
        ck = make_bc(p, out)
        print(nm, "Lmax", p.Lmax, "bc", ck, flush=True)
