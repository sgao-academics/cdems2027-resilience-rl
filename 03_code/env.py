# -*- coding: utf-8 -*-
"""
env.py — CDEMS 2027 supply-chain resilience environment.

Hidden 2-state Markov demand regime (normal / disruption), censored
observation (lost sales are unobserved -> sales y = min(D, x)),
dual sourcing (slow cheap / fast expensive), Bayesian belief filter.

Timing inside one step():
  1. pipeline arrivals
  2. demand D_t ~ N(mu_{z_t}, sd_{z_t}); sales y_t = min(D_t, x); lost = D_t - y_t
  3. holding + lost-sale costs
  4. action a_t = (Q, alpha) -> purchase cost, schedule arrivals
  5. posterior belief update  pi_t = P(z_t = 1 | y_1..y_t)
  6. regime transition z -> z' , prior for next period
"""
import math
import numpy as np

_SQRT2 = math.sqrt(2.0)


def norm_pdf(x, mu, sd):
    z = (x - mu) / sd
    return math.exp(-0.5 * z * z) / (sd * math.sqrt(2 * math.pi))


def norm_sf(x, mu, sd):
    z = (x - mu) / sd
    return 0.5 * math.erfc(z / _SQRT2)


class Params:
    # demand regimes
    mu0 = 100.0
    sd0 = 10.0
    mu1 = 70.0
    sd1 = 25.0
    p01 = 0.02
    p10 = 0.15

    # supply
    L_slow = 4
    L_slow_dis = 8   # slow-supplier lead time when the disruption regime is on
    Lmax = 8
    L_fast = 1
    c_slow = 1.0
    c_fast = 1.5

    # holding / shortage
    h = 1.0
    b = 10.0

    # action bound
    Qmax = 250.0

    # episode
    T = 400
    x_init = 200.0
    qs_init = 100.0
    qf_init = 100.0

    # observation normalisation
    nx = 600.0
    nq = 1000.0
    ny = 200.0
    nip = 1600.0

    eps = 1e-4


P = Params()


class SupplyEnv:
    def __init__(self, p=None, seed=None, shock=None, T=None):
        self.p = p or P
        self.T = T or self.p.T
        self.rng = np.random.default_rng(seed)
        self.shock = shock or {}     # {"t0": int, "dur": int} force disruption
        self.reset()

    def reset(self, z0=None):
        p = self.p
        self.t = 0
        stat = p.p01 / (p.p01 + p.p10)
        if z0 is None:
            self.z = 1 if self.rng.random() < stat else 0
        else:
            self.z = z0
        self.x = float(p.x_init)
        self.qs = np.zeros(p.Lmax)
        self.qs[:p.L_slow] = float(p.qs_init)
        self.qf = np.full(p.L_fast, float(p.qf_init))
        self.pi = float(stat)            # P(z=1) prior
        self.pi_pred = float(stat)
        self.y = float(p.mu0)
        self.hist = [p.mu0] * 4
        self.ma4 = float(p.mu0)
        self.last_censored = 0.0
        self.cost_cum = 0.0
        self.lost_cum = 0.0
        self.dem_cum = 0.0
        self.order_cum = 0.0
        self.sales_cum = 0.0
        self.stockout_periods = 0
        return self._obs()

    def _obs(self):
        p = self.p
        ip = self.x + float(self.qs.sum()) + float(self.qf.sum())
        return np.array([
            min(self.x, p.nx) / p.nx,
            min(float(self.qs.sum()), p.nq) / p.nq,
            min(float(self.qf.sum()), p.nq) / p.nq,
            self.pi,
            self.y / p.ny,
            self.ma4 / p.ny,
            self.last_censored,
            min(ip, p.nip) / p.nip,
        ], dtype=np.float32)

    def step(self, action):
        p = self.p
        Q = float(np.clip(action[0], 0.0, p.Qmax))
        alpha = float(np.clip(action[1], 0.0, 1.0))
        Qf = int(round(Q * alpha))
        Qs = int(round(Q)) - Qf
        Qf = max(Qf, 0)
        Qs = max(Qs, 0)

        z_now = self.z
        if self.shock:
            t0 = self.shock.get("t0", -1)
            dur = self.shock.get("dur", 0)
            if t0 <= self.t < t0 + dur:
                z_now = 1
                self.z = 1

        # 1) arrivals
        self.x += self.qs[0] + self.qf[0]
        self.qs[:-1] = self.qs[1:]
        self.qs[-1] = 0.0
        self.qf[:-1] = self.qf[1:]
        self.qf[-1] = 0.0

        # 2) demand
        mu, sd = (p.mu0, p.sd0) if z_now == 0 else (p.mu1, p.sd1)
        D = int(max(0, round(self.rng.normal(mu, sd))))
        x_before = self.x
        y = min(D, x_before)
        lost = D - y
        censored = lost > 1e-9
        self.x = x_before - y

        # 3) costs
        c_hold = p.h * self.x
        c_lost = p.b * lost
        c_pur = p.c_fast * Qf + p.c_slow * Qs
        cost = c_hold + c_lost + c_pur

        # 4) schedule arrivals
        if Qf > 0:
            self.qf[0] += Qf
        if Qs > 0:
            L_eff = p.L_slow_dis if z_now == 1 else p.L_slow
            self.qs[L_eff - 1] += Qs

        # 5) belief posterior for z_t
        if censored:
            l0 = max(norm_sf(y, p.mu0, p.sd0), 1e-12)
            l1 = max(norm_sf(y, p.mu1, p.sd1), 1e-12)
        else:
            l0 = max(norm_pdf(y, p.mu0, p.sd0), 1e-12)
            l1 = max(norm_pdf(y, p.mu1, p.sd1), 1e-12)
        num = l1 * self.pi_pred
        post = num / (num + l0 * (1 - self.pi_pred) + 1e-300)
        self.pi = float(min(max(post, p.eps), 1 - p.eps))

        # 6) transition + prediction
        trans = p.p01 if z_now == 0 else (1 - p.p10)
        z_next = 1 if self.rng.random() < trans else 0
        self.z = z_next
        self.pi_pred = self.pi * (1 - p.p10) + (1 - self.pi) * p.p01

        # 7) bookkeeping
        self.y = float(y)
        self.hist.append(float(y))
        self.hist = self.hist[-4:]
        self.ma4 = float(np.mean(self.hist))
        self.last_censored = 1.0 if censored else 0.0

        self.cost_cum += cost
        self.lost_cum += lost
        self.dem_cum += D
        self.order_cum += Q
        self.sales_cum += y
        if censored:
            self.stockout_periods += 1

        self.t += 1
        done = self.t >= self.T
        info = {
            "z": z_now, "cost": cost, "lost": lost, "D": D, "y": y,
            "Q": Q, "Qf": Qf, "Qs": Qs, "x": self.x,
            "censored": censored, "pi": self.pi,
            "cost_cum": self.cost_cum, "dem_cum": self.dem_cum,
            "lost_cum": self.lost_cum, "stockout_periods": self.stockout_periods,
        }
        return self._obs(), -cost, done, info
