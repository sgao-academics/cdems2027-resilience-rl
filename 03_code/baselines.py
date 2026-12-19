# -*- coding: utf-8 -*-
"""baselines.py — order-up-to policies on top of env.py.

All policies share the interface:  reset(); observe(y, env); act(obs) -> (Q, alpha)

Each rule is an order-up-to (base-stock) rule with protection interval L+1:
    S_t = mu_hat * (L+1) + k * sd_hat * sqrt(L+1),   Q_t = max(0, S_t - IP_t)
There is no reorder point s and the review interval is R = 1, so the rules are
labelled (S)-XX throughout (the s = S limiting case of the (s,S) family).
"""
import math
import numpy as np
from env import P


class Policy:
    name = "base"

    def reset(self):
        pass

    def observe(self, y, env):
        pass

    def act(self, obs):
        raise NotImplementedError


class RSHistory(Policy):
    name = "(S)-HW"

    def __init__(self, W=30, k=2.0, redundancy=1.0, alpha=0.0, p=P):
        self.W, self.k, self.red, self.alpha = W, k, redundancy, alpha
        self.p = p
        self.y = []

    def reset(self):
        self.y = []

    def observe(self, y, env):
        self.y.append(float(y))

    def _est(self):
        w = np.array(self.y[-self.W:], float)
        mu = float(w.mean())
        sd = float(w.std(ddof=1)) if len(w) > 2 else self.p.sd0
        return mu, max(sd, 1.0)

    def _S(self, mu, sd, L):
        return mu * (L + 1) + self.red * self.k * sd * math.sqrt(L + 1)

    def act(self, obs):
        p = self.p
        ip = obs[0] * p.nx + obs[1] * p.nq + obs[2] * p.nq
        mu, sd = self._est()
        S = self._S(mu, sd, p.L_slow)
        return (float(min(max(0.0, S - ip), p.Qmax)), self.alpha)


class RSStatic(RSHistory):
    """Static redundancy: the safety-stock term is inflated by 30%."""
    name = "(S)-Static"

    def __init__(self, **kw):
        super().__init__(**kw)
        self.red = 1.3


class RSOracle(Policy):
    """(S)-Oracle: the plug-in rule with the TRUE regime (and its lead time)."""
    name = "(S)-Oracle"

    def __init__(self, k=2.0, p=P):
        self.k = k
        self.p = p
        self.z_now = 0

    def observe(self, y, env):
        self.z_now = env.z

    def act(self, obs):
        p = self.p
        if self.z_now == 0:
            mu, sd, L = p.mu0, p.sd0, p.L_slow
        else:
            mu, sd, L = p.mu1, p.sd1, p.L_slow_dis
        S = mu * (L + 1) + self.k * sd * math.sqrt(L + 1)
        ip = obs[0] * p.nx + obs[1] * p.nq + obs[2] * p.nq
        return (float(min(max(0.0, S - ip), p.Qmax)), 0.0)


class RSCusum(RSHistory):
    """(S)-CUSUM: history rule plus a CUSUM detector that switches the parameters."""
    name = "(S)-CUSUM"

    def __init__(self, W=30, k=2.0, h_cusum=4.0, k_cusum=0.5, hold=12, p=P):
        super().__init__(W=W, k=k, p=p)
        self.h, self.kc, self.hold = h_cusum, k_cusum, hold
        self.g = 0.0
        self.detected = 0

    def reset(self):
        super().reset()
        self.g, self.detected = 0.0, 0

    def observe(self, y, env):
        super().observe(y, env)
        if len(self.y) >= 10:
            mu, sd = self._est()
            self.g = max(0.0, self.g + (mu - float(y)) / sd - self.kc)
            if self.g > self.h:
                self.detected = self.hold
                self.g = 0.0
        if self.detected > 0:
            self.detected -= 1

    def act(self, obs):
        p = self.p
        ip = obs[0] * p.nx + obs[1] * p.nq + obs[2] * p.nq
        if self.detected > 0:
            S = self._S(p.mu1, p.sd1, p.L_slow_dis)
        else:
            mu, sd = self._est()
            S = self._S(mu, sd, p.L_slow)
        return (float(min(max(0.0, S - ip), p.Qmax)), 0.0)


class RSBelief(Policy):
    """Order-up-to with belief-conditioned moments and lead time.

    mu(pi), sd(pi) from the two-component mixture; L(pi) = L_slow + pi*(L_dis-L_slow).
    The share of fast sourcing is also driven by the belief: alpha = clip(a_gain*pi).
    A non-monotone term quad*pi*(1-pi) can be added to test whether a hump pays.
    """
    name = "(S)-Belief"

    def __init__(self, k=2.0, alpha_gain=0.0, quad=0.0, p=P):
        self.k = k
        self.alpha_gain = alpha_gain
        self.quad = quad
        self.p = p

    def act(self, obs):
        p = self.p
        pi = float(obs[3])
        mu = (1 - pi) * p.mu0 + pi * p.mu1
        m2 = (1 - pi) * (p.sd0 ** 2 + p.mu0 ** 2) + pi * (p.sd1 ** 2 + p.mu1 ** 2)
        sd = max(math.sqrt(max(m2 - mu * mu, 1.0)), 1.0)
        L = p.L_slow + pi * (p.L_slow_dis - p.L_slow)
        S = mu * (L + 1) + self.k * sd * math.sqrt(L + 1) + self.quad * pi * (1 - pi)
        ip = obs[0] * p.nx + obs[1] * p.nq + obs[2] * p.nq
        alpha = float(np.clip(self.alpha_gain * pi, 0.0, 1.0)) if self.alpha_gain > 0 else 0.0
        return (float(min(max(0.0, S - ip), p.Qmax)), alpha)
