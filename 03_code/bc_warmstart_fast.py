# -*- coding: utf-8 -*-
"""bc_warmstart_fast.py — behaviour cloning of the VALIDATION-TUNED plug-in rule
(S)-Belief+fast (k=0.5, alpha_gain=0.25) into the PPO actor.  Used as the
warm-start for the protocol screen and for the final RL runs."""
import os, math
import numpy as np, torch
from env import SupplyEnv, P
from baselines import RSBelief
from ppo import PPOAgent

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "05_results", "bc_init_fast")
os.makedirs(OUT, exist_ok=True)

K_BC, G_BC = 0.5, 0.25


def collect(n_seeds=60, T=400, k=K_BC, g=G_BC):
    O, A = [], []
    pol = RSBelief(k=k, alpha_gain=g)
    rng = np.random.default_rng(7)
    for s in range(1000, 1000 + n_seeds):
        env = SupplyEnv(seed=s, T=T)
        obs = env.reset(); pol.reset()
        done = False
        while not done:
            pol.observe(env.y, env)
            pi = float(obs[3])
            mu = (1 - pi) * P.mu0 + pi * P.mu1
            m2 = (1 - pi) * (P.sd0 ** 2 + P.mu0 ** 2) + pi * (P.sd1 ** 2 + P.mu1 ** 2)
            sd = max(math.sqrt(max(m2 - mu * mu, 1.0)), 1.0)
            L = P.L_slow + pi * (P.L_slow_dis - P.L_slow)
            S = mu * (L + 1) + k * sd * math.sqrt(L + 1)
            a0 = 2.0 * S / 1300.0 - 1.0
            al = float(np.clip(g * pi, 0.0, 1.0))
            a1 = 2.0 * al - 1.0
            O.append(obs); A.append([a0, a1])
            Q, al2 = pol.act(obs)
            obs, r, done, info = env.step((Q, al2))
    return np.array(O, dtype=np.float32), np.array(A, dtype=np.float32)


if __name__ == "__main__":
    O, A = collect()
    print("dataset", O.shape, A.shape)
    torch.manual_seed(0)
    agent = PPOAgent(obs_dim=8, act_dim=2, qmax=P.Qmax, seed=0, hidden=128)
    opt = torch.optim.Adam(agent.net.actor.parameters(), lr=1e-3)
    Ot = torch.tensor(O); At = torch.tensor(A)
    n = len(O)
    for ep in range(60):
        perm = torch.randperm(n)
        for i in range(0, n, 512):
            j = perm[i:i + 512]
            pred = agent.net.actor(Ot[j])
            loss = ((pred - At[j]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        if ep % 20 == 0:
            print("ep", ep, "mse", round(loss.item(), 6), flush=True)
    with torch.no_grad():
        agent.net.log_std.fill_(-1.0)
    ck = os.path.join(OUT, "bc_init.pt")
    torch.save({"state_dict": agent.net.state_dict()}, ck)
    print("saved", ck)
