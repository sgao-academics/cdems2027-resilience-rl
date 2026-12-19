# -*- coding: utf-8 -*-
"""eval_utils.py — roll out agents / policies and compute resilience metrics."""
import numpy as np
from env import SupplyEnv, P


def trace_agent(agent, seeds, T=600, shock=None, pi_override=None, p=None, reveal=False):
    traces = []
    for s in seeds:
        env = SupplyEnv(p=p, seed=s, T=T, shock=shock)
        obs = env.reset()
        costs, Ds, Qs, ys, als, pis, zs, xs = [], [], [], [], [], [], [], []
        for t in range(T):
            o_in = obs
            if pi_override is not None:
                o_in = obs.copy(); o_in[3] = pi_override
            if reveal:
                o_in = obs.copy(); o_in[3] = float(env.z)
            Q, al = agent.policy_action(o_in)
            obs, r, done, info = env.step((Q, al))
            costs.append(info["cost"]); Ds.append(info["D"]); Qs.append(info["Q"])
            ys.append(info["y"]); als.append(al); pis.append(env.pi)
            zs.append(info["z"]); xs.append(env.x)
            if done:
                break
        traces.append(dict(cost=np.array(costs), D=np.array(Ds), Q=np.array(Qs),
                           y=np.array(ys), alpha=np.array(als), pi=np.array(pis),
                           z=np.array(zs), x=np.array(xs)))
    return traces


def trace_policy(policy, seeds, T=600, shock=None, p=None):
    traces = []
    for s in seeds:
        env = SupplyEnv(p=p, seed=s, T=T, shock=shock)
        obs = env.reset()
        policy.reset()
        costs, Ds, Qs, ys, als, pis, zs, xs = [], [], [], [], [], [], [], []
        for t in range(T):
            policy.observe(env.y, env)
            Q, al = policy.act(obs)
            obs, r, done, info = env.step((Q, al))
            costs.append(info["cost"]); Ds.append(info["D"]); Qs.append(info["Q"])
            ys.append(info["y"]); als.append(al); pis.append(env.pi)
            zs.append(info["z"]); xs.append(env.x)
            if done:
                break
        traces.append(dict(cost=np.array(costs), D=np.array(Ds), Q=np.array(Qs),
                           y=np.array(ys), alpha=np.array(als), pi=np.array(pis),
                           z=np.array(zs), x=np.array(xs)))
    return traces


def summarize(traces, block=52):
    """Aggregate metrics across paths."""
    cost = np.mean([t["cost"].mean() for t in traces])
    fill = 1.0 - sum(t["D"].sum() - t["y"].sum() for t in traces) / max(sum(t["D"].sum() for t in traces), 1e-9)
    stockout = np.mean([np.mean(t["D"] > t["y"] + 1e-9) for t in traces])
    # CVaR 5% over rolling 52-period block costs
    blocks = []
    for t in traces:
        c = t["cost"]
        for i in range(0, len(c) - block + 1, block):
            blocks.append(c[i:i + block].sum())
    blocks = np.array(blocks)
    q = np.quantile(blocks, 0.95)
    cvar5 = float(blocks[blocks >= q].mean())
    # bullwhip
    bw = []
    for t in traces:
        vq = t["Q"].var(); vd = t["D"].var()
        if vd > 1e-9:
            bw.append(vq / vd)
    bw = float(np.mean(bw))
    # belief diagnostics
    piz = []
    for t in traces:
        z = t["z"]; pi = t["pi"]
        if (z == 1).any():
            piz.append((pi[z == 1].mean(), pi[z == 0].mean()))
    pi_z1 = float(np.mean([a for a, b in piz])) if piz else float("nan")
    pi_z0 = float(np.mean([b for a, b in piz])) if piz else float("nan")
    return dict(cost=float(cost), fill=float(fill), stockout=float(stockout),
                cvar5=float(cvar5), bullwhip=bw, pi_z1=pi_z1, pi_z0=pi_z0,
                alpha=float(np.mean([t["alpha"].mean() for t in traces])),
                x_mean=float(np.mean([t["x"].mean() for t in traces])))


def shock_window_stats(traces, t0=300, H=52):
    """Service metrics inside the post-shock window [t0, t0+H)."""
    fills, defs, recs, qs = [], [], [], []
    for t in traces:
        D = t["D"][t0:t0 + H]; y = t["y"][t0:t0 + H]
        fills.append(y.sum() / max(D.sum(), 1e-9))
        defs.append((D - y).sum())
        # recovery: number of periods until 3 consecutive full-service periods inside the window
        lost = (D - y) > 0
        k = -1
        run = 0
        for i, l in enumerate(lost):
            run = 0 if l else run + 1
            if run >= 3:
                k = i - 2
                break
        recs.append(k if k >= 0 else H)
    return dict(shock_fill=float(np.mean(fills)), shock_deficit=float(np.mean(defs)),
                shock_recover=float(np.mean(recs)))
