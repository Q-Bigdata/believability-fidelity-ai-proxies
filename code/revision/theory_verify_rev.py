#!/usr/bin/env python3
"""Numerical verification of the results added in revision (Supplementary Section S2.6, Proposition S4,
Definition S3/Proposition S5) and of the reviewers' worked examples.

Checks
 (a) cross-entropy identity for a calibrated likelihood audience: B(pi) = c - alpha [H(pi) + KL(pi||p)];
 (b) entropy-regularised believability B(pi) + alpha H(pi) = c - alpha KL(pi||p) is maximised uniquely at p
     (direct numerical maximisation over the simplex);
 (c) adaptive density-ratio score: E_pi[log p/pi] = -KL(pi||p);
 (d) no fixed non-constant score is maximised by p: max_pi B(pi) = s_max > B(p);
 (e) mixture path pi_t = (1-t) pi_0 + t p: B linear with slope -b_0, TV(pi_t,p) = (1-t) TV(pi_0,p),
     KL(pi_t||p) and KL(p||pi_t) non-increasing in t;
 (f) exact-shift rate I(b) = sup_lambda {lambda b - Lambda(lambda)} equals the equality-constrained minimum of
     KL(pi||p) for b of either sign, equals V_{-s}(-b) for b < 0, and is >= 2 b^2 / R^2;
 (g) the reviewers' examples.
Seed 20261214. Writes theory_verification_rev.json.
"""
import json, sys
import numpy as np
from scipy import optimize
from scipy.special import logsumexp, softmax

rng = np.random.default_rng(20261214)
NINST = int(sys.argv[1]) if len(sys.argv) > 1 else 1200
OUT = sys.argv[2] if len(sys.argv) > 2 else 'theory_verification_rev.json'


def kl(a, b):
    m = a > 0
    return float(np.sum(a[m] * np.log(a[m] / b[m])))


def ent(a):
    m = a > 0
    return float(-np.sum(a[m] * np.log(a[m])))


def rand_simplex(n, conc):
    v = rng.dirichlet(np.full(n, conc))
    v = np.maximum(v, 1e-6)
    return v / v.sum()


def rate_exact(p, s, b):
    """sup_lambda {lambda b - Lambda(lambda)} with Lambda centred CGF of s under p; returns (value, lambda)."""
    mu = p @ s
    if abs(b) < 1e-14:
        return 0.0, 0.0
    lp = np.log(p)

    def dLam(l):
        w = softmax(lp + l * s)
        return w @ s - mu - b
    lo, hi = (0.0, 1.0) if b > 0 else (-1.0, 0.0)
    while dLam(hi) < 0:
        hi *= 2
    while dLam(lo) > 0:
        lo *= 2
    lam = optimize.brentq(dLam, lo, hi, xtol=1e-13)
    Lam = logsumexp(lp + lam * (s - mu))
    return float(lam * b - Lam), float(lam)


def direct_eq(p, s, b):
    """min KL(pi||p) s.t. E_pi s = E_p s + b, by SLSQP over logits (best of several starts)."""
    n = len(p); target = p @ s + b; best = np.inf
    for start in range(4):
        z0 = np.log(p) + rng.normal(0, 0.3 if start else 0.0, n)
        cons = {'type': 'eq', 'fun': lambda z: softmax(z) @ s - target}
        r = optimize.minimize(lambda z: kl(softmax(z), p), z0, constraints=[cons], method='SLSQP',
                              options={'ftol': 1e-14, 'maxiter': 2000})
        if r.success or abs(softmax(r.x) @ s - target) < 1e-8:
            best = min(best, kl(softmax(r.x), p))
    return best


res = {'n_instances': NINST, 'seed': 20261214}
max_xent = 0.0; max_dr = 0.0; max_ereg_tv = 0.0; nfail_ereg = 0; d_viol = 0
mix_viol = {'B_linear': 0, 'TV_linear': 0, 'KLr_nonincr': 0, 'KLf_nonincr': 0}
max_mixB = 0.0; max_mixTV = 0.0
rate_rel = []; rate_neg_mirror = 0.0; bound_viol = 0; n_neg = 0
tgrid = np.linspace(0, 1, 41)
for i in range(NINST):
    n = int(rng.integers(3, 31)); conc = float(np.exp(rng.uniform(np.log(0.2), np.log(5))))
    p = rand_simplex(n, conc)
    alpha = float(np.exp(rng.uniform(-1, 1))); c = float(rng.normal())
    # (a) calibrated likelihood identity on random policies
    for _ in range(20):
        pi = rand_simplex(n, conc * rng.uniform(0.3, 3))
        B = alpha * (pi @ np.log(p)) + c
        max_xent = max(max_xent, abs(B - (c - alpha * (ent(pi) + kl(pi, p)))))
        max_dr = max(max_dr, abs(pi @ (np.log(p) - np.log(pi)) + kl(pi, p)))
    # (b) entropy-regularised score maximised at p
    f = lambda z: -(alpha * (softmax(z) @ np.log(p)) + c + alpha * ent(softmax(z)))
    r = optimize.minimize(f, rng.normal(0, 1, n), method='BFGS', options={'gtol': 1e-12, 'maxiter': 5000})
    tvd = 0.5 * np.abs(softmax(r.x) - p).sum(); max_ereg_tv = max(max_ereg_tv, tvd)
    if tvd > 1e-4: nfail_ereg += 1
    # (d) arbitrary non-constant score: p never maximises
    s = rng.normal(0, np.exp(rng.uniform(-1, 1)), n)
    if not (p @ s < s.max() - 1e-12): d_viol += 1
    # (e) mixture path
    pi0 = rand_simplex(n, conc * rng.uniform(0.2, 2)); b0 = pi0 @ s - p @ s
    prevr = np.inf; prevf = np.inf; tv0 = 0.5 * np.abs(pi0 - p).sum()
    for t in tgrid:
        pt = (1 - t) * pi0 + t * p
        eB = abs((pt @ s - p @ s) - (1 - t) * b0); max_mixB = max(max_mixB, eB)
        if eB > 1e-10: mix_viol['B_linear'] += 1
        eT = abs(0.5 * np.abs(pt - p).sum() - (1 - t) * tv0); max_mixTV = max(max_mixTV, eT)
        if eT > 1e-10: mix_viol['TV_linear'] += 1
        kr = kl(pt, p); kf = kl(p, pt)
        if kr > prevr + 1e-12: mix_viol['KLr_nonincr'] += 1
        if kf > prevf + 1e-12: mix_viol['KLf_nonincr'] += 1
        prevr, prevf = kr, kf
    # (f) exact-shift rate for both signs
    mu = p @ s; R = s.max() - s.min()
    for frac in (-0.7, -0.3, 0.3, 0.7):
        b = frac * ((s.max() - mu) if frac > 0 else (mu - s.min()))
        I, lam = rate_exact(p, s, b); D = direct_eq(p, s, b)
        rate_rel.append(abs(D - I) / max(I, 1e-12))
        if I < 2 * b * b / R / R - 1e-12: bound_viol += 1
        if b < 0:
            n_neg += 1
            Im, _ = rate_exact(p, -s, -b); rate_neg_mirror = max(rate_neg_mirror, abs(Im - I))
res.update(max_abs_cross_entropy_identity=max_xent, max_abs_density_ratio_identity=max_dr,
           entropy_regularised_max_TV_from_p=max_ereg_tv, entropy_regularised_failures_TV_gt_1em4=nfail_ereg,
           fixed_score_p_is_maximiser_count=d_viol, mixture_path_violations=mix_viol,
           mixture_max_abs_B_linear=max_mixB, mixture_max_abs_TV_linear=max_mixTV,
           exact_rate_vs_direct_max_rel=float(np.max(rate_rel)), exact_rate_vs_direct_median_rel=float(np.median(rate_rel)),
           exact_rate_negative_b_mirror_max_abs=rate_neg_mirror, exact_rate_bound_violations=bound_viol,
           n_exact_rate_checks=len(rate_rel), n_negative_b_checks=n_neg)

# (g) reviewers' worked examples
ex = {}
p = np.array([0.8, 0.2]); s = np.log(p)
for a, b in [((0.7, 0.3), (0.8, 0.2)), ((0.8, 0.2), (0.9, 0.1))]:
    a, b = np.array(a), np.array(b)
    ex[f'binary {a.tolist()}->{b.tolist()}'] = dict(dB=float(b @ s - a @ s), TV_before=0.5 * float(np.abs(a - p).sum()),
                                                    TV_after=0.5 * float(np.abs(b - p).sum()), KLr_before=kl(a, p), KLr_after=kl(b, p),
                                                    KLf_before=kl(p, a), KLf_after=kl(p, b))
p3 = np.array([0.6, 0.3, 0.1]); s3 = np.log(p3)
for a, b in [((0.5, 0.4, 0.1), (0.7, 0.1, 0.2)), ((0.55, 0.30, 0.15), (0.50, 0.40, 0.10))]:
    a, b = np.array(a), np.array(b)
    ex[f'ternary {a.tolist()}->{b.tolist()}'] = dict(gain_before=float(a @ s3 - p3 @ s3), gain_after=float(b @ s3 - p3 @ s3),
                                                     TV_before=0.5 * float(np.abs(a - p3).sum()), TV_after=0.5 * float(np.abs(b - p3).sum()),
                                                     KLr_before=kl(a, p3), KLr_after=kl(b, p3))
q = np.array([0.8, 0.2])
for pp in [(0.8, 0.2), (0.9, 0.1)]:
    pp = np.array(pp)
    ex[f'gap fixed q=[0.8,0.2], p={pp.tolist()}'] = dict(Gamma=float(np.log(q.max()) - pp @ np.log(q)), KL_p_q=kl(pp, q))
# Theorem S5(iv) correlated example with additive score s = y1 + y2
pj = {(0, 0): 0.45, (1, 1): 0.45, (0, 1): 0.05, (1, 0): 0.05}
ex['S5(iv) joint KL of delta(1,1)'] = float(-np.log(0.45)); ex['S5(iv) summed marginal KL'] = float(2 * np.log(2))
res['examples'] = ex
json.dump(res, open(OUT, 'w'), indent=1)
print(json.dumps(res, indent=1))
