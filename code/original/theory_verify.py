#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
theory_verify.py -- numerical verification of the believability-fidelity
trade-off theory (Supplementary Information, theory section).

Usage:  python3 theory_verify.py [--n-inst 1200] [--workers 32] [--out .]

Outputs (in --out):
  theory_verification.json        all settings, maximum errors, violation counts
  theory_verification_table.tex   LaTeX table generated from the JSON values
  fig_theory.png / fig_theory.pdf illustrative figure (300 dpi)

Notation follows the SI: Y finite, p full-support target distribution, s an
audience believability score (log-odds), B(pi)=E_pi s, b = B(pi)-B(p) the
believability gain, V(b) the reverse-KL frontier, W(b) the forward-KL frontier,
T(b) the total-variation frontier.
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import math
import platform
import sys
import time
import multiprocessing as mp
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

import numpy as np
import scipy
from scipy import optimize
from scipy.special import logsumexp

SEED = 20261018
P_FLOOR = 1e-6          # full-support floor for random target distributions
TOL_BOUND = 1e-9        # absolute slack tolerated in inequality checks

# ----------------------------------------------------------------------------
# basic information quantities
# ----------------------------------------------------------------------------

def normalize(w):
    w = np.asarray(w, float)
    return w / w.sum()


def softmax_log(logw):
    logw = logw - logsumexp(logw)
    return np.exp(logw)


def kl(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    m = a > 0
    if np.any(b[m] <= 0):
        return np.inf
    return float(np.sum(a[m] * (np.log(a[m]) - np.log(b[m]))))


def entropy(a):
    a = np.asarray(a, float)
    m = a > 0
    return float(-np.sum(a[m] * np.log(a[m])))


def cross_entropy(a, b):
    m = a > 0
    return float(-np.sum(a[m] * np.log(b[m])))


def tv(a, b):
    return 0.5 * float(np.abs(np.asarray(a) - np.asarray(b)).sum())


def tilt(p, s, lam):
    return softmax_log(np.log(p) + lam * s)


def cgf(p, s, lam):
    """Lambda(lam) = log E_p exp(lam (s - E_p s))."""
    mu = float(p @ s)
    return float(logsumexp(np.log(p) + lam * (s - mu)))


def argmax_set(s):
    smax = s.max()
    return s >= smax - 1e-12 * max(1.0, abs(smax))


# ----------------------------------------------------------------------------
# closed-form frontiers
# ----------------------------------------------------------------------------

def rate_reverse(p, s, b):
    """Return (V, lam) with V(b) = inf{KL(pi||p) : B(pi) >= B(p) + b}."""
    mu = float(p @ s)
    gam = float(s.max() - mu)
    if b <= 0:
        return 0.0, 0.0
    if b >= gam * (1 - 1e-13):
        if b > gam * (1 + 1e-10) + 1e-14:
            return np.inf, np.inf
        return float(-np.log(p[argmax_set(s)].sum())), np.inf
    g = lambda lam: float(tilt(p, s, lam) @ s) - mu - b
    if g(0.0) >= 0:
        # b lies within floating-point rounding of 0
        return 0.0, 0.0
    sd = math.sqrt(max(float(p @ (s - mu) ** 2), 1e-300))
    hi = 1.0 / sd
    while g(hi) < 0:
        hi *= 2.0
        if hi > 1e12:
            # b lies within floating-point rounding of Gamma: return the endpoint value
            return float(-np.log(p[argmax_set(s)].sum())), np.inf
    lam = optimize.brentq(g, 0.0, hi, xtol=1e-14, maxiter=1000)
    return float(lam * b - cgf(p, s, lam)), float(lam)


def rate_forward(p, s, b):
    """Return (W, pi) with W(b) = inf{KL(p||pi) : B(pi) >= B(p) + b}.
    Minimiser pi(y) = p(y) / (1 - u (s(y) - m)), m = B(p) + b, u > 0 root of
    sum_y p(y)/(1 - u(s(y)-m)) = 1."""
    mu = float(p @ s)
    smax = float(s.max())
    if b <= 0:
        return 0.0, p.copy()
    m_ = mu + b
    if m_ >= smax:
        return np.inf, None
    dev = s - m_
    f = lambda u: float(np.sum(p / (1.0 - u * dev))) - 1.0
    umax = 1.0 / (smax - m_)
    lo = 0.5 * min(b / float(p @ dev ** 2), umax)
    while f(lo) >= 0:
        lo *= 0.5
    hi = umax * (1 - 1e-15)
    u = optimize.brentq(f, lo, hi, xtol=1e-300, rtol=4 * np.finfo(float).eps, maxiter=2000)
    pi = p / (1.0 - u * dev)
    pi = pi / pi.sum()
    return float(np.sum(p * np.log(1.0 - u * dev))), pi


def tv_frontier(p, s, b):
    """Exact TV frontier: move mass from the lowest-score states to argmax s."""
    if b <= 0:
        return 0.0
    smax = s.max()
    order = np.argsort(s, kind="stable")
    t = 0.0
    gain = 0.0
    for y in order:
        g = smax - s[y]
        if g <= 0:
            break
        if gain + p[y] * g >= b:
            return t + (b - gain) / g
        gain += p[y] * g
        t += p[y]
    if b <= gain + 1e-12 * max(1.0, abs(gain)):   # b equals Gamma up to rounding
        return t
    return np.inf


# ----------------------------------------------------------------------------
# direct numerical optimisation (independent of the closed forms)
# ----------------------------------------------------------------------------

def _feasible_start(p, s, b):
    e = np.zeros_like(p)
    e[argmax_set(s)] = 1.0
    e /= e.sum()
    gam = float(s.max() - p @ s)
    w = min(1.0, b / gam + 0.05 * (1 - b / gam))
    x0 = (1 - w) * p + w * e
    x0 = np.clip(x0, 1e-12, None)
    return x0 / x0.sum()


def primal_slsqp(p, s, b, which="reverse"):
    m = len(p)
    target = float(p @ s) + b
    logp = np.log(p)
    if which == "reverse":
        fun = lambda x: float(np.sum(x * (np.log(x) - logp)))
        jac = lambda x: np.log(x) - logp + 1.0
    else:
        fun = lambda x: float(-np.sum(p * np.log(x)) + np.sum(p * logp))
        jac = lambda x: -p / x
    cons = [{"type": "eq", "fun": lambda x: x.sum() - 1.0, "jac": lambda x: np.ones(m)},
            {"type": "ineq", "fun": lambda x: float(x @ s) - target, "jac": lambda x: s.copy()}]
    best = None
    for x0 in (_feasible_start(p, s, b), normalize(0.5 * p + 0.5 * _feasible_start(p, s, b))):
        res = optimize.minimize(fun, x0, jac=jac, method="SLSQP", bounds=[(1e-15, 1.0)] * m,
                                constraints=cons, options={"ftol": 1e-15, "maxiter": 3000})
        x = np.clip(res.x, 1e-15, None)
        x = x / x.sum()
        viol = max(0.0, target - float(x @ s))
        val = fun(x)
        if best is None or (viol < 1e-9 and val < best[0]):
            best = (val, x, viol, bool(res.success))
    return best


def _repair(x, s, target, A):
    """Mix with the uniform law on argmax s until the believability constraint holds exactly."""
    x = np.clip(x, 0.0, None)
    x = x / x.sum()
    cur = float(x @ s)
    if cur >= target:
        return x, 0.0
    e = A.astype(float) / A.sum()
    w = (target - cur) / (float(e @ s) - cur)
    return (1 - w) * x + w * e, w


def primal_softmax(p, s, b, which="reverse"):
    """Direct minimisation over unconstrained logits z (x = softmax z) by SLSQP."""
    target = float(p @ s) + b
    logp = np.log(p)
    def xs(z):
        return softmax_log(z)
    if which == "reverse":
        def fun(z):
            x = xs(z); lx = z - logsumexp(z)
            return float(np.sum(x * (lx - logp)))
        def jac(z):
            x = xs(z); lx = z - logsumexp(z); g = lx - logp
            return x * (g - float(x @ g))
    else:
        def fun(z):
            return float(-(p @ z) + logsumexp(z) + p @ logp)
        def jac(z):
            return xs(z) - p
    cons = [{"type": "ineq", "fun": lambda z: float(xs(z) @ s) - target,
             "jac": lambda z: xs(z) * (s - float(xs(z) @ s))}]
    z0 = np.log(_feasible_start(p, s, b))
    res = optimize.minimize(fun, z0, jac=jac, method="SLSQP", constraints=cons,
                            options={"ftol": 1e-15, "maxiter": 5000})
    return xs(res.x), bool(res.success)


def primal_best(p, s, b, which="reverse"):
    """Best feasible value over two independent direct solvers (each repaired to exact feasibility)."""
    target = float(p @ s) + b
    A = argmax_set(s)
    f = (lambda x: kl(x, p)) if which == "reverse" else (lambda x: kl(p, x))
    cands = []
    v1, x1, viol1, ok1 = primal_slsqp(p, s, b, which)
    x1r, w1 = _repair(x1, s, target, A)
    cands.append((f(x1r), x1r, ok1, w1))
    x2, ok2 = primal_softmax(p, s, b, which)
    x2r, w2 = _repair(x2, s, target, A)
    cands.append((f(x2r), x2r, ok2, w2))
    best = min(cands, key=lambda c: c[0])
    n_fail = int(not (ok1 or ok2))
    return best[0], best[1], n_fail, max(w1, w2)


def lp_tv(p, s, b):
    m = len(p)
    target = float(p @ s) + b
    c = np.concatenate([np.zeros(m), 0.5 * np.ones(m)])
    I = np.eye(m)
    A_ub = np.block([[I, -I], [-I, -I], [-s[None, :], np.zeros((1, m))]])
    b_ub = np.concatenate([p, -p, [-target]])
    A_eq = np.concatenate([np.ones(m), np.zeros(m)])[None, :]
    res = optimize.linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1.0],
                           bounds=[(0, None)] * (2 * m), method="highs")
    return float(res.fun) if res.status == 0 else np.nan


# ----------------------------------------------------------------------------
# random instances
# ----------------------------------------------------------------------------

def rand_simplex(rng, m, floor=P_FLOOR):
    conc = float(np.exp(rng.uniform(np.log(0.2), np.log(5.0))))
    p = rng.dirichlet(np.full(m, conc))
    p = np.maximum(p, floor)
    return p / p.sum()


def draw_instance(rng):
    m = int(rng.integers(3, 51))
    p = rand_simplex(rng, m)
    kind = ["gauss", "ties", "heavy"][int(rng.integers(0, 3))]
    scale = float(np.exp(rng.uniform(np.log(0.3), np.log(3.0))))
    if kind == "gauss":
        s = rng.normal(0.0, scale, m)
    elif kind == "ties":
        s = rng.integers(0, 4, m).astype(float) * scale
        if np.ptp(s) == 0:
            s[0] += scale
        s[np.argmax(s)] = s.max()
        k = int(rng.integers(0, m))           # force a tied maximum in most draws
        s[k] = s.max()
        if np.ptp(s) == 0:                    # keep the score non-constant
            s[(k + 1) % m] -= scale
    else:
        s = rng.standard_t(2, m) * scale
    return p, s, kind


def random_policies(rng, p, s, n):
    """Mixture of random Dirichlet policies and noisy exponential tilts."""
    m = len(p)
    out = []
    sd = math.sqrt(float(p @ (s - p @ s) ** 2))
    for i in range(n):
        r = i % 3
        if r == 0:
            out.append(rng.dirichlet(np.full(m, float(np.exp(rng.uniform(-1.5, 1.5))))))
        elif r == 1:
            lam = rng.exponential(1.5) / sd
            out.append(softmax_log(np.log(p) + lam * s + rng.normal(0, 0.5, m)))
        else:
            lam = rng.exponential(0.5) / sd
            w = tilt(p, s, lam) * rng.dirichlet(np.full(m, 3.0)) * m
            out.append(normalize(w))
    return out


# ----------------------------------------------------------------------------
# T1 (+ forward KL and TV frontiers, corollary, efficiency)
# ----------------------------------------------------------------------------

def t1_instance(seed):
    rng = np.random.default_rng(seed)
    p, s, kind = draw_instance(rng)
    m = len(p)
    mu = float(p @ s)
    smax, smin = float(s.max()), float(s.min())
    gam, R = smax - mu, smax - smin
    var = float(p @ (s - mu) ** 2)
    k3 = float(p @ (s - mu) ** 3)
    A = argmax_set(s)
    o = dict(m=m, kind=kind, argmax_size=int(A.sum()))
    e_rev_abs, e_rev_rel, e_rev_signed_min, e_dual, e_argmin_tv, e_constr = [], [], [], [], [], []
    e_fwd_abs, e_fwd_rel, e_fwd_signed_min, e_fwd_constr, e_tv = [], [], [], [], []
    slsqp_fail = 0
    for f in (0.05, 0.3, 0.7, 0.95):
        b = f * gam
        V, lam = rate_reverse(p, s, b)
        pit = tilt(p, s, lam)
        e_constr.append(abs(float(pit @ s) - mu - b))
        e_argmin_tv.append(None)
        Vp, xp, nf, wrep = primal_best(p, s, b, "reverse")
        slsqp_fail += nf
        e_rev_abs.append(abs(Vp - V))
        e_rev_rel.append(abs(Vp - V) / max(V, 1e-12))
        e_rev_signed_min.append(Vp - V)
        e_argmin_tv[-1] = tv(xp, pit)
        # dual: sup over lam >= 0 by bounded scalar search, independent of the root
        dual = optimize.minimize_scalar(lambda L: -(L * b - cgf(p, s, L)), bounds=(0.0, 4 * lam + 10.0 / math.sqrt(var)),
                                        method="bounded", options={"xatol": 1e-12})
        e_dual.append(abs(-dual.fun - V))
        W, piW = rate_forward(p, s, b)
        e_fwd_constr.append(abs(float(piW @ s) - mu - b))
        Wp, xw, nfw, wrepw = primal_best(p, s, b, "forward")
        slsqp_fail += nfw
        e_fwd_abs.append(abs(Wp - W))
        e_fwd_rel.append(abs(Wp - W) / max(W, 1e-12))
        e_fwd_signed_min.append(Wp - W)
        T = tv_frontier(p, s, b)
        Tlp = lp_tv(p, s, b)
        e_tv.append(abs(T - Tlp))
    o.update(max_rev_abs=max(e_rev_abs), max_rev_rel=max(e_rev_rel), min_rev_signed=min(e_rev_signed_min),
             max_dual=max(e_dual), max_argmin_tv=max(e_argmin_tv), max_constr=max(e_constr),
             max_fwd_abs=max(e_fwd_abs), max_fwd_rel=max(e_fwd_rel), min_fwd_signed=min(e_fwd_signed_min),
             max_fwd_constr=max(e_fwd_constr), max_tv_lp=max(e_tv), n_slsqp_fail=slsqp_fail)
    # small-b expansion: quadratic and cubic-corrected relative errors
    for eps in (1e-1, 1e-2, 1e-3, 1e-4):
        b = eps * min(gam, math.sqrt(var))
        V, _ = rate_reverse(p, s, b)
        quad = b * b / (2 * var)
        cub = quad - k3 * b ** 3 / (6 * var ** 3)
        o["quad_rel_%g" % eps] = abs(V - quad) / V
        o["cub_rel_%g" % eps] = abs(V - cub) / V
    # convex, increasing, V'(b)=lambda*(b) on a grid
    bs = np.linspace(0, 0.98 * gam, 41)
    Vs = np.array([rate_reverse(p, s, b)[0] for b in bs])
    d1 = np.diff(Vs)
    d2 = np.diff(Vs, 2)
    o["min_increment"] = float(d1.min())
    o["min_second_diff_rel"] = float((d2 / max(Vs.max(), 1e-300)).min())
    h = 1e-6 * gam
    errs = []
    for b in (0.2 * gam, 0.5 * gam, 0.8 * gam):
        Vd = (rate_reverse(p, s, b + h)[0] - rate_reverse(p, s, b - h)[0]) / (2 * h)
        lam = rate_reverse(p, s, b)[1]
        errs.append(abs(Vd - lam) / max(1.0, lam))
    o["max_slope_rel"] = max(errs)
    # endpoint
    target = -math.log(p[A].sum())
    for eps in (1e-4, 1e-8):
        o["endpoint_err_%g" % eps] = abs(rate_reverse(p, s, gam * (1 - eps))[0] - target)
    o["endpoint_at_gamma_err"] = abs(rate_reverse(p, s, gam)[0] - target)
    o["beyond_gamma_inf"] = int(np.isinf(rate_reverse(p, s, gam * 1.001 + 1e-9)[0]))
    # corollary and bounds on random policies
    n_pos = 0
    viol = dict(kl_ge_V=0, V_ge_hoeff=0, tv_ge_T=0, T_ge_bR=0, fkl_ge_W=0, W_ge_hoeff=0, eta_le_1=0)
    slack = dict(kl_ge_V=np.inf, V_ge_hoeff=np.inf, tv_ge_T=np.inf, T_ge_bR=np.inf, fkl_ge_W=np.inf,
                 W_ge_hoeff=np.inf)
    eta_vals = []
    for pi in random_policies(rng, p, s, 150):
        b = float(pi @ s) - mu
        if b <= 1e-12:
            continue
        n_pos += 1
        V, _ = rate_reverse(p, s, min(b, gam))
        W, _ = rate_forward(p, s, b) if b < gam * (1 - 1e-9) else (np.inf, None)
        T = tv_frontier(p, s, min(b, gam))
        Klr, Kfw, TV = kl(pi, p), kl(p, pi), tv(pi, p)
        checks = dict(kl_ge_V=Klr - V, V_ge_hoeff=V - 2 * b * b / R ** 2, tv_ge_T=TV - T, T_ge_bR=T - b / R,
                      fkl_ge_W=(Kfw - W) if np.isfinite(W) else 0.0, W_ge_hoeff=(W - 2 * b * b / R ** 2) if np.isfinite(W) else 0.0)
        for k, v in checks.items():
            slack[k] = min(slack[k], v)
            if v < -TOL_BOUND * max(1.0, abs(V)):
                viol[k] += 1
        eta = V / Klr if Klr > 0 else 1.0
        eta_vals.append(eta)
        if eta > 1 + 1e-9:
            viol["eta_le_1"] += 1
    o["n_hyper_policies"] = n_pos
    for k in viol:
        o["n_viol_" + k] = viol[k]
    for k in slack:
        o["min_slack_" + k] = float(slack[k])
    # efficiency of frontier points (exponential tilts) must equal 1
    effs = []
    for f in (0.1, 0.5, 0.9):
        V, lam = rate_reverse(p, s, f * gam)
        pit = tilt(p, s, lam)
        bt = float(pit @ s) - mu
        effs.append(abs(rate_reverse(p, s, bt)[0] / kl(pit, p) - 1.0))
    o["max_eff_tilt_err"] = max(effs)
    o["max_eta_random"] = max(eta_vals) if eta_vals else float("nan")
    return o


# ----------------------------------------------------------------------------
# T2 and T3
# ----------------------------------------------------------------------------

def t23_instance(seed):
    rng = np.random.default_rng(seed)
    m = int(rng.integers(3, 51))
    p = rand_simplex(rng, m)
    q = rand_simplex(rng, m)
    alpha = float(np.exp(rng.uniform(np.log(0.2), np.log(5.0))))
    c = float(rng.normal())
    lq = np.log(q)
    s = alpha * lq + c
    Bp = float(p @ s)
    o = {}
    Gd = float(s.max() - Bp)
    Gf = alpha * (math.log(q.max()) + entropy(p) + kl(p, q))
    Gce = alpha * (cross_entropy(p, q) + math.log(q.max()))
    o["t2_gap_err"] = abs(Gd - Gf) / max(1.0, abs(Gd))
    o["t2_gap_ce_err"] = abs(Gd - Gce) / max(1.0, abs(Gd))
    o["t2_gap_nonneg_viol"] = int(Gd < -1e-12)
    o["t2_stereo_copy_err"] = abs((float(q @ s) - Bp) - alpha * (cross_entropy(p, q) - entropy(q))) / max(1.0, abs(Gd))
    # calibrated stereotype: gap = alpha (H(p) - H_inf(p))
    sc = alpha * np.log(p) + c
    o["t2_calibrated_err"] = abs((sc.max() - p @ sc) - alpha * (entropy(p) + math.log(p.max())))
    # T3: sharpening path pi_beta ~ q^beta
    pib = lambda be: softmax_log(be * lq)
    Bf = lambda be: alpha * float(pib(be) @ lq) + c
    Ff = lambda be: kl(p, pib(be))
    Hf = lambda be: entropy(pib(be))
    h = 1e-5
    eB, eF, eF2, eH = [], [], [], []
    viol_beyond = 0
    betas = np.linspace(0.05, 6.0, 60)
    pv = float(p @ lq)
    # moment-matching beta*
    gb = lambda be: float(pib(be) @ lq) - pv
    lo, hi = -1.0, 1.0
    while gb(lo) >= 0 and lo > -1e8:
        lo *= 2
    while gb(hi) <= 0 and hi < 1e8:
        hi *= 2
    bstar = optimize.brentq(gb, lo, hi, xtol=1e-14)
    o["t3_bstar_B_err"] = abs(Bf(bstar) - Bp) / max(1.0, abs(Bp))
    Fstar = Ff(bstar)
    o["t3_bstar_not_min"] = int(any(Ff(bstar + dl) < Fstar - 1e-13 for dl in (-0.1, -1e-2, -1e-3, 1e-3, 1e-2, 0.1)))
    for be in betas:
        pb = pib(be)
        var = float(pb @ lq ** 2 - (pb @ lq) ** 2)
        dB = (Bf(be + h) - Bf(be - h)) / (2 * h)
        dF = (Ff(be + h) - Ff(be - h)) / (2 * h)
        dH = (Hf(be + h) - Hf(be - h)) / (2 * h)
        an_B = alpha * var
        an_F = float(pb @ lq) - pv
        an_F2 = (Bf(be) - Bp) / alpha
        an_H = -be * var
        eB.append(abs(dB - an_B) / max(1.0, abs(an_B)))
        eF.append(abs(dF - an_F) / max(1.0, abs(an_F)))
        eF2.append(abs(an_F - an_F2) / max(1.0, abs(an_F)))
        eH.append(abs(dH - an_H) / max(1.0, abs(an_H)))
        if be > max(bstar, 0.0) + 1e-9 and not (an_B > 0 and an_F > 0):
            viol_beyond += 1
    o.update(t3_dB_err=max(eB), t3_dF_err=max(eF), t3_dF_identity_err=max(eF2), t3_dH_err=max(eH),
             t3_beyond_viol=viol_beyond, t3_beta1_err=abs(Ff(1.0) - kl(p, q)))
    o["t3_bstar_lt1_iff_hyper_viol"] = int((bstar < 1) != (float(q @ s) > Bp))
    o["t3_bstar"] = float(bstar)
    # reverse KL along the path beyond beta*: monotone? (not claimed; reported)
    bb = np.linspace(max(bstar, 0.0), max(bstar, 0.0) + 8.0, 200)
    rv = np.array([kl(pib(x), p) for x in bb])
    o["t3_rev_nonmonotone"] = int(np.any(np.diff(rv) < -1e-12))
    o["t3_rev_above_frontier_viol"] = int(any(kl(pib(x), p) < rate_reverse(p, s, max(Bf(x) - Bp, 0.0))[0] - 1e-9
                                         for x in bb[::20] if Bf(x) - Bp < (s.max() - Bp) * (1 - 1e-9)))
    # tilt path pi_t ~ p q^{alpha t} = p e^{t s}: dKL/dt = t dB/dt, on the frontier, KL-regularised optimum
    eT, eFr = [], []
    for t in np.linspace(0.05, 3.0, 30):
        G = lambda tt: kl(tilt(p, s, tt), p)
        Bt = lambda tt: float(tilt(p, s, tt) @ s)
        dG = (G(t + h) - G(t - h)) / (2 * h)
        dBt = (Bt(t + h) - Bt(t - h)) / (2 * h)
        pit = tilt(p, s, t)
        vt = float(pit @ s ** 2 - (pit @ s) ** 2)
        eT.append(abs(dG - t * dBt) / max(1.0, abs(dG)))
        eT.append(abs(dBt - vt) / max(1.0, vt))
        b = Bt(t) - Bp
        eFr.append(abs(rate_reverse(p, s, b)[0] - G(t)) / max(1.0, G(t)))
    o["t3_tilt_deriv_err"] = max(eT)
    o["t3_tilt_on_frontier_err"] = max(eFr)
    t = float(rng.uniform(0.2, 2.0))
    pit = tilt(p, s, t)
    obj = lambda pi: float(pi @ s) - kl(pi, p) / t
    best = obj(pit)
    o["t3_rlhf_viol"] = int(any(obj(pi) > best + 1e-10 for pi in random_policies(rng, p, s, 60)))
    return o


# ----------------------------------------------------------------------------
# T4 representativeness
# ----------------------------------------------------------------------------

def rep_stereo(pg, po, theta):
    return softmax_log(np.log(pg) + theta * (np.log(pg) - np.log(po)))


def t4_instance(seed):
    rng = np.random.default_rng(seed)
    m = int(rng.integers(3, 51))
    pg = rand_simplex(rng, m)
    po = rand_simplex(rng, m)
    l = np.log(pg) - np.log(po)
    K = lambda th: float(logsumexp(np.log(pg) + th * l))
    K1 = lambda th: float(rep_stereo(pg, po, th) @ l)
    var = float(pg @ l ** 2 - (pg @ l) ** 2)
    o = {}
    e1, e2 = [], []
    for th in np.linspace(0, 3, 31):
        q = rep_stereo(pg, po, th)
        e1.append(abs(kl(pg, q) - (K(th) - th * K1(0.0))) / max(1.0, kl(pg, q)))
        e2.append(abs(kl(q, pg) - (th * K1(th) - K(th))) / max(1.0, kl(q, pg)))
    o["t4_fwd_identity_err"] = max(e1)
    o["t4_rev_identity_err"] = max(e2)
    o["t4_K_minus1"] = abs(K(-1.0))
    for th in (1e-1, 1e-2, 1e-3):
        q = rep_stereo(pg, po, th)
        o["t4_quad_rel_%g" % th] = abs(kl(pg, q) - th * th * var / 2) / kl(pg, q)
    # monotonicity in theta and along the geometric distinctiveness path po_c ~ pg^{1-c} po^c
    cs = np.linspace(0, 3, 31)
    ths = np.linspace(0, 3, 31)
    th0 = float(rng.uniform(0.25, 2.0))
    def stuff(c, th):
        poc = softmax_log((1 - c) * np.log(pg) + c * np.log(po))
        q = rep_stereo(pg, poc, th)
        s = np.log(q)
        return kl(pg, q), kl(q, pg), float(s.max() - pg @ s)
    A = np.array([stuff(c, th0) for c in cs])
    Bth = np.array([stuff(1.0, th) for th in ths])
    o["t4_fwd_mono_c_viol"] = int(np.any(np.diff(A[:, 0]) < -1e-12))
    o["t4_rev_mono_c_viol"] = int(np.any(np.diff(A[:, 1]) < -1e-12))
    o["t4_fwd_mono_th_viol"] = int(np.any(np.diff(Bth[:, 0]) < -1e-12))
    o["t4_rev_mono_th_viol"] = int(np.any(np.diff(Bth[:, 1]) < -1e-12))
    o["t4_gap_nonmono_c"] = int(np.any(np.diff(A[:, 2]) < -1e-12))
    o["t4_gap_nonmono_th"] = int(np.any(np.diff(Bth[:, 2]) < -1e-12))
    # miscalibration component alpha KL(pg||q) of the gap is the monotone part
    return o


def t4_gaussian():
    dy = 1e-3
    y = np.arange(-20000, 20001) * dy
    out = dict(grid_step=dy, grid_half_width=20.0, cases=[])
    errs = dict(mean_shift=0.0, gap_factor=0.0, kl=0.0, rev_kl=0.0, gamma=0.0, hyper=0.0)
    alpha = 1.0
    for d in (0.5, 1.0, 2.0):
        mg, mo = d / 2, -d / 2
        lpg = -0.5 * (y - mg) ** 2 - 0.5 * math.log(2 * math.pi)
        lpo = -0.5 * (y - mo) ** 2 - 0.5 * math.log(2 * math.pi)
        pg = np.exp(lpg)
        for th in (0.25, 0.5, 1.0, 2.0):
            lq = lpg + th * (lpg - lpo)
            lq = lq - math.log(np.sum(np.exp(lq)) * dy)
            q = np.exp(lq)
            lqo = lpo + th * (lpo - lpg)
            lqo = lqo - math.log(np.sum(np.exp(lqo)) * dy)
            qo = np.exp(lqo)
            mq = float(np.sum(y * q) * dy)
            mqo = float(np.sum(y * qo) * dy)
            KLn = float(np.sum(pg * (lpg - lq)) * dy)
            rKLn = float(np.sum(q * (lq - lpg)) * dy)
            # Gamma = alpha (log q_max - E_p log q)
            Gn = alpha * (float(lq.max()) - float(np.sum(pg * lq) * dy))
            hyp = alpha * (float(np.sum(q * lq) * dy) - float(np.sum(pg * lq) * dy))
            errs["mean_shift"] = max(errs["mean_shift"], abs(mq - (mg + th * d)))
            errs["gap_factor"] = max(errs["gap_factor"], abs((mq - mqo) - (1 + 2 * th) * d))
            errs["kl"] = max(errs["kl"], abs(KLn - th * th * d * d / 2))
            errs["rev_kl"] = max(errs["rev_kl"], abs(rKLn - th * th * d * d / 2))
            errs["gamma"] = max(errs["gamma"], abs(Gn - alpha * (0.5 + th * th * d * d / 2)))
            errs["hyper"] = max(errs["hyper"], abs(hyp - alpha * th * th * d * d / 2))
            out["cases"].append(dict(d=d, theta=th, mean_q=mq, gap=mq - mqo, KL=KLn, Gamma=Gn))
    out["max_abs_err"] = errs
    return out


# ----------------------------------------------------------------------------
# T5 multi-item profiles
# ----------------------------------------------------------------------------

def joint_from_items(items):
    pj = np.array([1.0])
    sj = np.array([0.0])
    for pk, sk in items:
        pj = np.multiply.outer(pj, pk).ravel()
        sj = np.add.outer(sj, sk).ravel()
    return pj, sj


def marginals(pi, sizes):
    P = pi.reshape(sizes)
    K = len(sizes)
    return [P.sum(axis=tuple(j for j in range(K) if j != k)) for k in range(K)]


def infconv(items, b):
    """Common-lambda formula: sum_k Lambda_k'(lam) = b, V = sum_k [lam b_k - Lambda_k(lam)]."""
    mus = [float(pk @ sk) for pk, sk in items]
    g = lambda lam: sum(float(tilt(pk, sk, lam) @ sk) - mu for (pk, sk), mu in zip(items, mus)) - b
    hi = 1.0
    while g(hi) < 0:
        hi *= 2
        if hi > 1e12:
            raise ValueError("infconv: b within rounding of Gamma")
    lam = optimize.brentq(g, 0.0, hi, xtol=1e-14)
    bks = [float(tilt(pk, sk, lam) @ sk) - mu for (pk, sk), mu in zip(items, mus)]
    V = sum(lam * bk - cgf(pk, sk, lam) for (pk, sk), bk in zip(items, bks))
    return V, lam, bks


def infconv_numeric(items, b):
    gams = np.array([float(sk.max() - pk @ sk) for pk, sk in items])
    x0 = b * gams / gams.sum()
    fun = lambda x: sum(rate_reverse(pk, sk, xi)[0] for (pk, sk), xi in zip(items, x))
    jac = lambda x: np.array([rate_reverse(pk, sk, xi)[1] for (pk, sk), xi in zip(items, x)])
    res = optimize.minimize(fun, x0, jac=jac, method="SLSQP", bounds=[(0, g * (1 - 1e-9)) for g in gams],
                            constraints=[{"type": "eq", "fun": lambda x: x.sum() - b}],
                            options={"ftol": 1e-15, "maxiter": 1000})
    return float(res.fun)


def t5_instance(seed):
    rng = np.random.default_rng(seed)
    K = int(rng.integers(2, 5))
    sizes = [int(v) for v in rng.integers(2, 7, K)]
    items = [(rand_simplex(rng, mk), rng.normal(0, float(np.exp(rng.uniform(-1, 1))), mk)) for mk in sizes]
    pj, sj = joint_from_items(items)
    gam = float(sj.max() - pj @ sj)
    o = dict(K=K, joint_size=len(pj))
    e1, e2, e3 = [], [], []
    for f in (0.1, 0.5, 0.9):
        b = f * gam
        Vj, lamj = rate_reverse(pj, sj, b)
        Vi, lami, _ = infconv(items, b)
        Vn = infconv_numeric(items, b)
        e1.append(abs(Vj - Vi) / max(1.0, Vj))
        e2.append(abs(Vn - Vi) / max(1.0, Vi))
        e3.append(abs(lamj - lami) / max(1.0, lamj))
    o.update(t5_joint_vs_infconv=max(e1), t5_numeric_vs_infconv=max(e2), t5_lambda_err=max(e3))
    mus = [float(pk @ sk) for pk, sk in items]
    v1 = v2 = 0
    s1 = s2 = np.inf
    for pi in random_policies(rng, pj, sj, 120):
        margs = marginals(pi, sizes)
        Kj = kl(pi, pj)
        Km = sum(kl(mk, pk) for mk, (pk, sk) in zip(margs, items))
        b = float(pi @ sj) - float(pj @ sj)
        Vb = rate_reverse(pj, sj, min(max(b, 0.0), gam))[0]
        s1 = min(s1, Kj - Km)
        s2 = min(s2, Km - Vb)
        v1 += int(Kj - Km < -TOL_BOUND)
        v2 += int(Km - Vb < -TOL_BOUND * max(1.0, Vb))
    o.update(t5_viol_joint_ge_marg=v1, t5_viol_marg_ge_V=v2, t5_min_slack_joint_marg=float(s1),
             t5_min_slack_marg_V=float(s2))
    # correlated (non-product) target: marginal-sum bound can fail, T1 joint bound cannot
    pc = rand_simplex(rng, len(pj))
    pcm = marginals(pc, sizes)
    sc = sj
    vfail = 0
    vjoint = 0
    npol = 0
    for pi in random_policies(rng, pc, sc, 120):
        npol += 1
        margs = marginals(pi, sizes)
        Kj = kl(pi, pc)
        Km = sum(kl(mk, pk) for mk, pk in zip(margs, pcm))
        vfail += int(Kj < Km - 1e-12)
        b = float(pi @ sc) - float(pc @ sc)
        gc = float(sc.max() - pc @ sc)
        if b > 0:
            vjoint += int(Kj < rate_reverse(pc, sc, min(b, gc))[0] - 1e-9)
    o.update(t5_corr_policies=npol, t5_corr_marg_bound_fails=vfail, t5_corr_joint_bound_viol=vjoint)
    return o


def t5_counterexample():
    p = np.array([0.45, 0.05, 0.05, 0.45])   # order 00, 01, 10, 11
    pi = np.array([0.0, 0.0, 0.0, 1.0])
    margs_p = [np.array([0.5, 0.5])] * 2
    margs_pi = [np.array([0.0, 1.0])] * 2
    Kj = kl(pi, p)
    Km = sum(kl(a, b) for a, b in zip(margs_pi, margs_p))
    return dict(p=p.tolist(), pi=pi.tolist(), KL_joint=Kj, KL_marginal_sum=Km)


# ----------------------------------------------------------------------------
# estimators: plug-in, Miller-Madow-type correction, bootstrap bias correction
# ----------------------------------------------------------------------------

def kl_counts(npi, npp):
    a = npi / npi.sum()
    b = npp / npp.sum()
    return kl(a, b)


def kl_mm(npi, npp):
    ni, nq = npi.sum(), npp.sum()
    a = npi / ni
    b = npp / nq
    m = a > 0
    if np.any(b[m] <= 0):
        return np.inf
    corr = (m.sum() - 1) / (2 * ni) + (float(np.sum(a[m] / b[m])) - 1) / (2 * nq)
    return kl(a, b) - corr


def estimator_study(rng, n_pairs=12, reps=2000, boot_reps=400, n_boot=100):
    m = 8
    res = {}
    for n in (200, 500, 2000):
        rows = []
        for _ in range(n_pairs):
            p = 0.6 * rng.dirichlet(np.full(m, 2.0)) + 0.4 / m
            pi = 0.6 * rng.dirichlet(np.full(m, 2.0)) + 0.4 / m
            true = kl(pi, p)
            pl, mm, bt, Hpl, Hmm = [], [], [], [], []
            dropped = 0
            for r in range(reps):
                ci = rng.multinomial(n, pi).astype(float)
                cp = rng.multinomial(n, p).astype(float)
                v = kl_counts(ci, cp)
                if not np.isfinite(v):
                    dropped += 1
                    continue
                pl.append(v)
                mm.append(kl_mm(ci, cp))
                ph = cp / n
                Hpl.append(entropy(ph))
                Hmm.append(entropy(ph) + ((cp > 0).sum() - 1) / (2 * n))
                if r < boot_reps:
                    bi = rng.multinomial(n, ci / n, size=n_boot).astype(float)
                    bp = rng.multinomial(n, cp / n, size=n_boot).astype(float)
                    bv = np.array([kl_counts(x, y) for x, y in zip(bi, bp)])
                    bv = bv[np.isfinite(bv)]
                    bt.append(2 * v - bv.mean())
            rows.append(dict(true=true, plugin=np.mean(pl) - true, mm=np.mean(mm) - true,
                             boot=np.mean(bt) - true, H_plugin=np.mean(Hpl) - entropy(p),
                             H_mm=np.mean(Hmm) - entropy(p), dropped=dropped,
                             first_order=(m - 1) / (2 * n) + (float(np.sum(pi / p)) - 1) / (2 * n)))
        res[str(n)] = dict(
            mean_true_KL=float(np.mean([r["true"] for r in rows])),
            mean_abs_bias_plugin=float(np.mean([abs(r["plugin"]) for r in rows])),
            mean_abs_bias_mm=float(np.mean([abs(r["mm"]) for r in rows])),
            mean_abs_bias_boot=float(np.mean([abs(r["boot"]) for r in rows])),
            mean_first_order_bias_formula=float(np.mean([r["first_order"] for r in rows])),
            mean_bias_plugin=float(np.mean([r["plugin"] for r in rows])),
            mean_abs_bias_entropy_plugin=float(np.mean([abs(r["H_plugin"]) for r in rows])),
            mean_abs_bias_entropy_mm=float(np.mean([abs(r["H_mm"]) for r in rows])),
            dropped_reps=int(sum(r["dropped"] for r in rows)))
    return dict(settings=dict(m=m, n_pairs=n_pairs, reps=reps, boot_reps=boot_reps, n_boot=n_boot,
                              sample_sizes=[200, 500, 2000],
                              distributions="0.6*Dirichlet(2)+0.4*uniform for both p and pi"),
                results=res)


# ----------------------------------------------------------------------------
# aggregation
# ----------------------------------------------------------------------------

def _safe(args):
    fn, seed = args
    try:
        return fn(seed)
    except Exception as exc:              # recorded, never silently dropped
        import traceback
        fr = [f"{x.name}:{x.lineno}" for x in traceback.extract_tb(exc.__traceback__)][-4:]
        return {"__error__": "%s: %s @ %s" % (type(exc).__name__, str(exc)[:120], " < ".join(reversed(fr))),
                "__seed__": int(seed)}


def aggregate(rows):
    errs = [r for r in rows if "__error__" in r]
    rows = [r for r in rows if "__error__" not in r]
    keys = rows[0].keys()
    out = {}
    for k in keys:
        vals = [r[k] for r in rows]
        if isinstance(vals[0], str):
            out[k] = {v: vals.count(v) for v in sorted(set(vals))}
            continue
        vals = np.array(vals, float)
        if k.startswith("min_") or "_min_slack" in k:
            out[k] = float(np.nanmin(vals))
        elif k.startswith(("n_",)) or "viol" in k or "fail" in k or "nonmono" in k or k.endswith("_not_min") \
                or k in ("beyond_gamma_inf", "t5_corr_policies", "n_hyper_policies"):
            out[k] = int(np.nansum(vals))
        elif k in ("m", "argmax_size", "K", "joint_size", "t3_bstar"):
            out[k] = dict(min=float(np.nanmin(vals)), max=float(np.nanmax(vals)))
        else:
            out[k] = float(np.nanmax(vals))
            if k.startswith(("quad_rel", "cub_rel", "t4_quad_rel", "endpoint_err")):
                out[k + "__median"] = float(np.nanmedian(vals))
    out["n_failed_instances"] = len(errs)
    out["failed_instances"] = errs[:20]
    return out


# ----------------------------------------------------------------------------
# figure
# ----------------------------------------------------------------------------

def make_figure(outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
        "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.2,
        "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.dpi": 300, "axes.titlelocation": "left",
    })
    OI = dict(blue="#0072B2", orange="#E69F00", green="#009E73", verm="#D55E00", sky="#56B4E9",
              purple="#CC79A7", black="#000000", grey="#7F7F7F")
    Y = np.arange(1, 8, dtype=float)
    sig, mu_g = 1.2, 4.6

    def dnorm(mu):
        return normalize(np.exp(-(Y - mu) ** 2 / (2 * sig ** 2)))

    pg = dnorm(mu_g)
    info = {"example": dict(scale_points=7, sigma=sig, mu_g=mu_g, alpha=1.0, c=0.0)}
    fig, axes = plt.subplots(1, 3, figsize=(183 / 25.4, 64 / 25.4))
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.2, top=0.86, wspace=0.42)

    # (a) frontier for several distinctiveness levels at theta = 1
    ax = axes[0]
    ds = [0.25, 0.5, 1.0, 1.5]
    cmap = plt.get_cmap("viridis")
    cols = [cmap(v) for v in (0.85, 0.6, 0.35, 0.1)]
    info["panel_a"] = []
    for d, col in zip(ds, cols):
        po = dnorm(mu_g - d * sig)
        q = rep_stereo(pg, po, 1.0)
        s = np.log(q)
        gam = float(s.max() - pg @ s)
        bs = np.linspace(0, gam * (1 - 1e-6), 300)
        V = np.array([rate_reverse(pg, s, b)[0] for b in bs])
        end = -math.log(pg[argmax_set(s)].sum())
        ax.plot(bs, V, color=col, label="d = %g" % d)
        ax.plot([gam], [end], "o", ms=3.2, color=col, mec="white", mew=0.4, zorder=3)
        info["panel_a"].append(dict(d=d, Gamma=gam, endpoint_KL=end))
    ax.set_xlabel("Believability gain over real members, $b$")
    ax.set_ylabel("Minimum fidelity loss $V(b)$ (nats)")
    ax.set_title("Hyper-believability has a fidelity price")
    xm = max(r["Gamma"] for r in info["panel_a"])
    ax.set_xlim(-0.03, xm * 1.45)
    ax.set_ylim(bottom=-0.05)
    ax.legend(loc="lower right", title="distinctiveness", title_fontsize=6, handlelength=1.4)

    # (b) real-member deficit and imitation cost vs distinctiveness, theta = 1
    ax = axes[1]
    dgrid = np.linspace(0, 2.0, 81)
    G, Kf, Kr = [], [], []
    for d in dgrid:
        po = dnorm(mu_g - d * sig)
        q = rep_stereo(pg, po, 1.0)
        s = np.log(q)
        G.append(float(s.max() - pg @ s))
        Kf.append(kl(pg, q))
        Kr.append(kl(q, pg))
    G, Kf, Kr = map(np.array, (G, Kf, Kr))
    mono = dict(Gamma=bool(np.all(np.diff(G) >= -1e-12)), KL_p_q=bool(np.all(np.diff(Kf) >= -1e-12)),
                KL_q_p=bool(np.all(np.diff(Kr) >= -1e-12)))
    info["panel_b"] = dict(theta=1.0, d_max=2.0, monotone=mono, Gamma_at_0=float(G[0]), Gamma_at_2=float(G[-1]),
                           KLpq_at_2=float(Kf[-1]), KLqp_at_2=float(Kr[-1]))
    ax.plot(dgrid, G, color=OI["blue"], label="real-member deficit $\\Gamma$")
    ax.plot(dgrid, Kf, color=OI["orange"], ls="--", label="miscalibration KL$(p\\Vert q)$")
    ax.plot(dgrid, Kr, color=OI["verm"], ls=":", label="imitation cost KL$(q\\Vert p)$")
    ax.legend(loc="upper left", handlelength=2.0)
    ax.set_xlabel("Group distinctiveness $d$ (s.d. units)")
    ax.set_ylabel("Log-odds or nats")
    if all(mono.values()):
        ax.set_title("Distinctive groups pay on both counts")
    else:
        ax.set_title("Deficit and imitation cost vs distinctiveness")
    ax.set_ylim(bottom=-0.05)
    ax.set_xlim(-0.05, 2.1)

    # (c) sharpening path in (b, KL) space, d = 1, theta = 1
    ax = axes[2]
    d = 1.0
    po = dnorm(mu_g - d * sig)
    q = rep_stereo(pg, po, 1.0)
    lq = np.log(q)
    s = lq
    Bp = float(pg @ s)
    gam = float(s.max() - Bp)
    betas = np.concatenate([np.linspace(0, 1, 101), np.linspace(1.01, 8, 300)])
    pib = [softmax_log(be * lq) for be in betas]
    xb = np.array([float(x @ s) - Bp for x in pib])
    yr = np.array([kl(x, pg) for x in pib])
    yf = np.array([kl(pg, x) for x in pib])
    gb = lambda be: float(softmax_log(be * lq) @ lq) - float(pg @ lq)
    bstar = optimize.brentq(gb, -5, 5, xtol=1e-12)
    bfr = np.linspace(0, gam * (1 - 1e-6), 300)
    Vfr = np.array([rate_reverse(pg, s, b)[0] for b in bfr])
    ax.plot(np.concatenate([[xb.min()], [0.0], bfr]), np.concatenate([[0.0], [0.0], Vfr]), color=OI["black"], lw=1.0,
            label="frontier $V(b)$")
    ax.plot(xb, yr, color=OI["blue"], label="sharpening path, KL$(\\pi_\\beta\\Vert p)$")
    ax.plot(xb, yf, color=OI["orange"], ls="--", label="sharpening path, KL$(p\\Vert\\pi_\\beta)$")
    for be, mk, lab in ((0.0, "s", "$\\beta=0$"), (bstar, "D", "$\\beta^*$"), (1.0, "o", "$\\beta=1$")):
        x = softmax_log(be * lq)
        bx = float(x @ s) - Bp
        ax.plot([bx], [kl(x, pg)], mk, ms=3.2, color=OI["blue"], mec="white", mew=0.4, zorder=4)
        ax.plot([bx], [kl(pg, x)], mk, ms=3.2, color=OI["orange"], mec="white", mew=0.4, zorder=4)
    xs = {be: float(softmax_log(be * lq) @ s) - Bp for be in (0.0, bstar, 1.0)}
    ymax = float(max(yr.max(), min(yf.max(), 3.0)))
    ax.text(xs[0.0] + 0.03, ymax * 1.05, "$\\beta=0$", fontsize=6, ha="left", va="top")
    ax.text(xs[bstar] - 0.03, ymax * 1.05, "$\\beta^*$", fontsize=6, ha="right", va="top")
    ax.text(xs[1.0] + 0.03, ymax * 1.05, "$\\beta=1$", fontsize=6, ha="left", va="top")
    for be in (0.0, bstar, 1.0):
        ax.axvline(xs[be], color=OI["grey"], lw=0.4, ls="-", zorder=0, alpha=0.5)
    ax.legend(loc="center left", bbox_to_anchor=(0.04, 0.66), handlelength=2.0)
    ax.set_ylim(-0.03 * ymax, ymax * 1.08)
    ax.set_xlabel("Believability gain over real members, $b$")
    ax.set_ylabel("Fidelity loss (nats)")
    ax.set_title("Sharpening leaves the frontier")
    info["panel_c"] = dict(d=d, theta=1.0, beta_star=float(bstar), beta_max=8.0, Gamma=gam,
                           b_at_beta1=xs[1.0], revKL_at_beta1=kl(q, pg), fwdKL_at_beta1=kl(pg, q),
                           min_gap_path_minus_frontier=float(min(
                               yr[i] - rate_reverse(pg, s, max(xb[i], 0.0))[0] for i in range(len(xb))
                               if xb[i] < gam * (1 - 1e-6))))
    for ax, lab in zip(axes, "abc"):
        ax.text(-0.22, 1.12, lab, transform=ax.transAxes, fontsize=8, fontweight="bold", va="top", ha="left")
    for ax in axes:
        ax.margins(x=0.04)
    fig.savefig(os.path.join(outdir, "fig_theory.png"), dpi=300)
    fig.savefig(os.path.join(outdir, "fig_theory.pdf"))
    # bbox collision check
    r = fig.canvas.get_renderer()
    texts = [(t, t.get_window_extent(r)) for t in fig.findobj(matplotlib.text.Text)
             if t.get_text().strip() and t.get_visible()]
    over = 0
    pairs = []
    for i, (a, ba) in enumerate(texts):
        for bt, bb in texts[i + 1:]:
            if ba.overlaps(bb):
                over += 1
                pairs.append([a.get_text()[:30], bt.get_text()[:30]])
    fb = fig.bbox
    outside = [t.get_text()[:30] for t, b in texts if b.x0 < fb.x0 - 1 or b.x1 > fb.x1 + 1 or b.y0 < fb.y0 - 1 or b.y1 > fb.y1 + 1]
    info["bbox_check"] = dict(text_overlaps=over, overlap_pairs=pairs, outside_figure=outside)
    info["font_family_used"] = matplotlib.font_manager.findfont(
        matplotlib.font_manager.FontProperties(family=["sans-serif"]))
    plt.close(fig)
    return info


# ----------------------------------------------------------------------------
# LaTeX table
# ----------------------------------------------------------------------------

def fmt(x):
    if isinstance(x, (int, np.integer)):
        return "%d" % x
    if x == 0:
        return "0"
    if not np.isfinite(x):
        return str(x)
    e = int(math.floor(math.log10(abs(x))))
    mant = x / 10 ** e
    return "$%.1f\\times10^{%d}$" % (mant, e)


def write_table(J, path):
    a, b, c, d = J["T1"], J["T2_T3"], J["T4"], J["T5"]
    g = J["T4_gaussian"]["max_abs_err"]
    rows = [
        ("T1", "reverse-KL frontier: closed form vs direct solver (max abs.)", fmt(a["max_rev_abs"])),
        ("T1", "reverse-KL frontier: closed form vs direct solver (max rel.)", fmt(a["max_rev_rel"])),
        ("T1", "dual $\\sup_{\\lambda\\ge0}$ vs root-based value (max abs.)", fmt(a["max_dual"])),
        ("T1", "minimiser: TV(direct solution, exponential tilt) (max)", fmt(a["max_argmin_tv"])),
        ("T1", "$V'(b)=\\lambda^*(b)$, finite difference (max rel.)", fmt(a["max_slope_rel"])),
        ("T1", "quadratic approx., median rel. error, $b=\\epsilon\\min(\\Gamma,\\sigma)$, $\\epsilon=10^{-2},10^{-3},10^{-4}$",
         ", ".join(fmt(a["quad_rel_%g__median" % e]) for e in (0.01, 0.001, 0.0001))),
        ("T1", "cubic-corrected approx., median rel. error, same $b$",
         ", ".join(fmt(a["cub_rel_%g__median" % e]) for e in (0.01, 0.001, 0.0001))),
        ("T1", "quadratic / cubic approx., max rel. error at $\\epsilon=10^{-4}$",
         "%s, %s" % (fmt(a["quad_rel_0.0001"]), fmt(a["cub_rel_0.0001"]))),
        ("T1", "endpoint $|V(\\Gamma(1-\\epsilon))+\\log p(A)|$, $\\epsilon=10^{-4},10^{-8}$; at $\\Gamma$ (max)",
         "%s, %s; %s" % (fmt(a["endpoint_err_0.0001"]), fmt(a["endpoint_err_1e-08"]), fmt(a["endpoint_at_gamma_err"]))),
        ("T1, P1", "most negative (direct $-$ closed form), reverse / forward",
         "%s, %s" % (fmt(a["min_rev_signed"]), fmt(a["min_fwd_signed"]))),
        ("T1", "violations of KL$\\ge V(b)\\ge 2b^2/R^2$ (count)",
         "%d, %d" % (a["n_viol_kl_ge_V"], a["n_viol_V_ge_hoeff"])),
        ("T1", "violations of TV$\\ge T(b)\\ge b/R$ (count)", "%d, %d" % (a["n_viol_tv_ge_T"], a["n_viol_T_ge_bR"])),
        ("P1", "forward-KL frontier: closed form vs direct solver (max rel.)", fmt(a["max_fwd_rel"])),
        ("P1", "violations of KL$(p\\Vert\\pi)\\ge W(b)\\ge2b^2/R^2$ (count)",
         "%d, %d" % (a["n_viol_fkl_ge_W"], a["n_viol_W_ge_hoeff"])),
        ("P2", "TV frontier: greedy formula vs linear program (max abs.)", fmt(a["max_tv_lp"])),
        ("T2", "gap identity (max rel.)", fmt(b["t2_gap_err"])),
        ("T2", "stereotype-copy identity $B(q)-B(p)$ (max rel.)", fmt(b["t2_stereo_copy_err"])),
        ("T3", "$dB/d\\beta$, $d\\,\\mathrm{KL}(p\\Vert\\pi_\\beta)/d\\beta$, $dH/d\\beta$ (max rel.)",
         ", ".join(fmt(b[k]) for k in ("t3_dB_err", "t3_dF_err", "t3_dH_err"))),
        ("T3", "monotonicity violations for $\\beta>\\max(\\beta^*,0)$ (count)", "%d" % b["t3_beyond_viol"]),
        ("T3", "instances with non-monotone KL$(\\pi_\\beta\\Vert p)$ beyond $\\beta^*$ (count)", "%d" % b["t3_rev_nonmonotone"]),
        ("P3", "tilt path: $dK/dt=t\\,dB/dt$ and on-frontier (max rel.)",
         "%s, %s" % (fmt(b["t3_tilt_deriv_err"]), fmt(b["t3_tilt_on_frontier_err"]))),
        ("T4", "KL$(p_g\\Vert q)=K(\\theta)-\\theta K'(0)$ (max rel.)", fmt(c["t4_fwd_identity_err"])),
        ("T4", "KL$(q\\Vert p_g)=\\theta K'(\\theta)-K(\\theta)$ (max rel.)", fmt(c["t4_rev_identity_err"])),
        ("T4", "monotonicity violations of both KLs in $\\theta$ and $c$ (count)",
         "%d" % (c["t4_fwd_mono_c_viol"] + c["t4_rev_mono_c_viol"] + c["t4_fwd_mono_th_viol"] + c["t4_rev_mono_th_viol"])),
        ("T4", "instances with $\\Gamma$ non-monotone in $c$ / in $\\theta$ (count)",
         "%d, %d" % (c["t4_gap_nonmono_c"], c["t4_gap_nonmono_th"])),
        ("T4", "Gaussian: mean shift, gap factor, KL, $\\Gamma$ (max abs.)",
         ", ".join(fmt(g[k]) for k in ("mean_shift", "gap_factor", "kl", "gamma"))),
        ("T5", "joint frontier vs common-$\\lambda$ formula (max rel.)", fmt(d["t5_joint_vs_infconv"])),
        ("T5", "numerical infimal convolution vs formula (max rel.)", fmt(d["t5_numeric_vs_infconv"])),
        ("T5", "product $p$: violations of KL$\\ge\\sum_k$KL$_k\\ge V(b)$ (count)",
         "%d, %d" % (d["t5_viol_joint_ge_marg"], d["t5_viol_marg_ge_V"])),
        ("T5", "correlated $p$: marginal-sum bound failures / joint-bound violations",
         "%d / %d of %d" % (d["t5_corr_marg_bound_fails"], d["t5_corr_joint_bound_viol"], d["t5_corr_policies"])),
    ]
    lines = ["\\begin{table}[ht]", "\\centering", "\\footnotesize",
             "\\caption{Numerical verification of the theory (generated by \\texttt{theory\\_verify.py} from "
             "\\texttt{theory\\_verification.json}). Errors are maxima over all random instances; "
             "counts are summed over all instances and random policies.}",
             "\\label{tab:theory-verification}", "\\begin{tabular}{llr}", "\\hline",
             "Result & Check & Value \\\\", "\\hline"]
    for r in rows:
        lines.append("%s & %s & %s \\\\" % r)
    lines += ["\\hline", "\\end{tabular}", "\\end{table}"]
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-inst", type=int, default=1200)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--out", default=".")
    ap.add_argument("--fig-only", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    if args.fig_only:
        info = make_figure(args.out)
        with open(os.path.join(args.out, "figure_info.json"), "w") as fh:
            json.dump(info, fh, indent=1, default=float)
        print(json.dumps(info["bbox_check"]))
        return
    ss = np.random.SeedSequence(SEED)
    seeds = {k: [int(x.generate_state(1)[0]) for x in ss.spawn(args.n_inst)] for k in ("T1", "T23", "T4", "T5")}
    J = dict(settings=dict(seed=SEED, n_instances_per_result=args.n_inst, Y_size_range=[3, 50],
                           p_floor=P_FLOOR, tol_bound=TOL_BOUND,
                           T1_b_fractions_of_Gamma=[0.05, 0.3, 0.7, 0.95], T1_random_policies_per_instance=150,
                           T3_beta_grid=[0.05, 6.0, 60], T3_fd_step=1e-5, T3_tilt_t_grid=[0.05, 3.0, 30],
                           T4_theta_grid=[0, 3, 31], T4_c_grid=[0, 3, 31],
                           T5_items=[2, 4], T5_item_sizes=[2, 6], T5_random_policies_per_instance=120,
                           score_kinds="gauss / ties (forced tied maxima) / heavy-tailed t2",
                           optimiser="scipy SLSQP (ftol 1e-15, two starts), HiGHS linprog for TV"),
             environment=dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                              platform=platform.platform(), host=platform.node()))
    with mp.Pool(args.workers) as pool:
        for key, fn in (("T1", t1_instance), ("T2_T3", t23_instance), ("T4", t4_instance), ("T5", t5_instance)):
            ts = time.time()
            rows = pool.map(_safe, [(fn, sd) for sd in seeds["T23" if key == "T2_T3" else key]], chunksize=4)
            J[key] = aggregate(rows)
            J[key]["n_instances"] = len(rows)
            J[key]["seconds"] = round(time.time() - ts, 1)
            print(key, "done in", J[key]["seconds"], "s", flush=True)
    J["T4_gaussian"] = t4_gaussian()
    J["T5_counterexample"] = t5_counterexample()
    J["estimators"] = estimator_study(np.random.default_rng(SEED + 7))
    J["figure"] = make_figure(args.out)
    J["runtime_seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(args.out, "theory_verification.json"), "w") as fh:
        json.dump(J, fh, indent=1, default=float)
    write_table(J, os.path.join(args.out, "theory_verification_table.tex"))
    print("total", J["runtime_seconds"], "s")


if __name__ == "__main__":
    main()
