# -*- coding: utf-8 -*-
"""train_ppo.py — train PPO on SupplyEnv (single env, simple GAE)."""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn as nn
from env import SupplyEnv, P
from ppo import PPOAgent

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "05_results")


def train(seed=0, total_steps=300_000, n_steps=2048, epochs=8, mb=128,
          gamma=0.99, lam=0.95, clip=0.2, lr=3e-4, ent=0.01, vf=0.5,
          outdir=None, tag="ppo", verbose=True, hidden=64, rshift=0.0, init_bias=None,
          init_ckpt=None, reveal=False, p=None, env_seed_offset=0, log_std=None,
          bias_shift=None):
    """reveal=True replaces the belief slot (obs[3]) by the true regime z,
    i.e. a policy that observes the state of the world before ordering.
    p overrides the environment parameters (sensitivity runs).
    log_std initialises the Gaussian exploration std after loading init_ckpt."""
    p = p or P
    outdir = outdir or os.path.join(RES, tag)
    os.makedirs(outdir, exist_ok=True)
    env = SupplyEnv(p=p, seed=seed + env_seed_offset, T=p.T)
    agent = PPOAgent(obs_dim=8, act_dim=2, qmax=p.Qmax, lr=lr, seed=seed,
                     hidden=hidden, init_bias=init_bias)
    if init_ckpt:
        sd = torch.load(init_ckpt, map_location="cpu")
        agent.net.load_state_dict(sd["state_dict"])
        with torch.no_grad():
            agent.net.log_std.fill_(-1.5 if log_std is None else float(log_std))
            if bias_shift is not None:
                last = agent.net.actor[-1]
                last.bias.add_(torch.as_tensor(bias_shift, dtype=torch.float32))

    obs = env.reset()
    if reveal:
        obs = obs.copy(); obs[3] = float(env.z)
    ep_ret, ep_len = 0.0, 0
    ep_costs = []
    n_iter = total_steps // n_steps
    t_start = time.time()
    hist = []

    for it in range(1, n_iter + 1):
        O = np.zeros((n_steps, 8), dtype=np.float32)
        A = np.zeros((n_steps, 2), dtype=np.float32)
        LP = np.zeros(n_steps, dtype=np.float32)
        V = np.zeros(n_steps, dtype=np.float32)
        R = np.zeros(n_steps, dtype=np.float32)
        D = np.zeros(n_steps, dtype=np.float32)

        for t in range(n_steps):
            o_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                d = agent.net.dist(o_t)
                a = d.sample()
                a_c = a.clamp(-1, 1)
                lp = d.log_prob(a).sum(-1)
                v = agent.net.value(o_t)
            a_np = a_c.squeeze(0).numpy()
            ip_now = float(obs[7]) * p.nip
            tgt = (a_np[0] + 1.0) * 0.5 * 1300.0
            Q = float(np.clip(tgt - ip_now, 0.0, p.Qmax))
            alpha = (a_np[1] + 1.0) * 0.5
            nxt, rew, done, info = env.step((Q, alpha))
            O[t] = obs; A[t] = a_np; LP[t] = float(lp); V[t] = float(v)
            R[t] = (rew + rshift) / 100.0; D[t] = float(done)
            obs = nxt
            ep_ret += R[t]; ep_len += 1
            if done:
                ep_costs.append(env.cost_cum / max(env.t, 1))
                obs = env.reset()
                ep_ret, ep_len = 0.0, 0
            if reveal:
                obs = obs.copy(); obs[3] = float(env.z)

        # bootstrap
        with torch.no_grad():
            next_v = agent.net.value(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).item()
        adv = np.zeros(n_steps, dtype=np.float32)
        last = 0.0
        for t in reversed(range(n_steps)):
            mask = 1.0 - D[t]
            nv = next_v if t == n_steps - 1 else V[t + 1]
            delta = R[t] + gamma * nv * mask - V[t]
            last = delta + gamma * lam * mask * last
            adv[t] = last
        ret = adv + V

        O_t = torch.as_tensor(O); A_t = torch.as_tensor(A); LP_t = torch.as_tensor(LP)
        ADV_t = torch.as_tensor(adv); RET_t = torch.as_tensor(ret)
        ADV_t = (ADV_t - ADV_t.mean()) / (ADV_t.std() + 1e-8)

        idx = np.arange(n_steps)
        for ep in range(epochs):
            np.random.shuffle(idx)
            for s in range(0, n_steps, mb):
                j = idx[s:s + mb]
                d = agent.net.dist(O_t[j])
                newlp = d.log_prob(A_t[j]).sum(-1)
                ratio = torch.exp(newlp - LP_t[j])
                s1 = ratio * ADV_t[j]
                s2 = torch.clamp(ratio, 1 - clip, 1 + clip) * ADV_t[j]
                lax = -torch.min(s1, s2).mean()
                lv = ((agent.net.value(O_t[j]) - RET_t[j]) ** 2).mean()
                le = d.entropy().sum(-1).mean()
                loss = lax + vf * lv - ent * le
                agent.opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(agent.net.parameters(), 0.5)
                agent.opt.step()

        if it % 5 == 0 or it == n_iter:
            recent = float(np.mean(ep_costs[-20:])) if ep_costs else float("nan")
            hist.append({"iter": it, "steps": it * n_steps,
                         "train_cost_last20": recent, "elapsed_s": time.time() - t_start})
            if verbose:
                print(f"[seed {seed}] it {it}/{n_iter} steps {it*n_steps} "
                      f"cost(last20 eps) {recent:.1f}  elapsed {time.time()-t_start:.0f}s", flush=True)

    ckpt = os.path.join(outdir, f"ppo_seed{seed}.pt")
    torch.save({"state_dict": agent.net.state_dict(), "seed": seed, "steps": total_steps}, ckpt)
    json.dump(hist, open(os.path.join(outdir, f"log_seed{seed}.json"), "w"))
    if verbose:
        print("saved", ckpt)
    return ckpt


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=300000)
    ap.add_argument("--tag", type=str, default="ppo")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--rshift", type=float, default=0.0)
    ap.add_argument("--init_bias", type=float, nargs=2, default=None)
    ap.add_argument("--init_ckpt", type=str, default=None)
    a = ap.parse_args()
    train(seed=a.seed, total_steps=a.steps, tag=a.tag, hidden=a.hidden,
          rshift=a.rshift, init_bias=tuple(a.init_bias) if a.init_bias else None,
          init_ckpt=a.init_ckpt)
