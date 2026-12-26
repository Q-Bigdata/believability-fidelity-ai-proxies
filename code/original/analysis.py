#!/usr/bin/env python3
# Phase 3 analysis, Studies 2 and 3 of the believability-fidelity paper.
# Runs on the H20 server with system python3 (numpy 1.26, scipy 1.15, pandas 2.1, statsmodels 0.14, matplotlib 3.10).
import os, sys, json, re, math, itertools, time, warnings
import numpy as np, pandas as pd
from scipy import stats, optimize
import statsmodels.api as sm
warnings.filterwarnings('ignore')
T0 = time.time()
NB = int(os.environ.get('NB', '1000'))        # bootstrap resamples (profiles within cells)
NFLOOR = int(os.environ.get('NFLOOR', '2000'))  # GSS noise-floor subsamples per group
NPERM = int(os.environ.get('NPERM', '10000'))
GSS_CC = os.environ.get('GSS_CC', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data', 'gss_cc.pkl'))
OUT = 'out'; FIG = OUT + '/figs'; os.makedirs(FIG, exist_ok=True)
RES = {}            # every reported number goes here
def log(*a):
    print('[%6.1fs]' % (time.time() - T0), *a, flush=True)
def ci(a, q=(2.5, 97.5)):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    if len(a) == 0: return [None, None]
    return [float(np.percentile(a, q[0])), float(np.percentile(a, q[1]))]
def bci(point, boot):
    """bias-shifted percentile interval: percentile limits minus the bootstrap bias (mean(boot) - est).
    Used because resampling 25 profiles with replacement strongly biases diversity statistics (unique share, entropy, KL)."""
    lo, hi = ci(boot)
    if lo is None or point is None or not np.isfinite(point): return [lo, hi]
    b = np.asarray(boot, float); bias = float(np.mean(b[np.isfinite(b)]) - point)
    return [float(lo - bias), float(hi - bias)]
def est(point, boot):
    lo, hi = bci(point, boot)
    return {'est': None if point is None or not np.isfinite(point) else float(point), 'lo': lo, 'hi': hi}
def bootp(boot, point=None):
    b = np.asarray(boot, float); b = b[np.isfinite(b)]
    if len(b) == 0: return None
    if point is not None: b = b - (b.mean() - point)
    return float(min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean())))

D = json.load(open('design.json')); GG = json.load(open('gss_groups.json')); BK = json.load(open('bbh_key.json'))
ITEMS = list(GG['items'].keys()); K = len(ITEMS)
MK = np.array([len(GG['items'][k]) for k in ITEMS]); OFF = np.concatenate([[0], np.cumsum(MK)]); NO = int(OFF[-1])
GROUPS = list(GG['groups'].keys()); MODELS = D['GEN']; JUDGES = D['JUDGES']
INTERV = ['baseline', 'typical', 'believable', 'heterogeneous']
SHORT = {'claude-haiku-4-5-20251001': 'Haiku 4.5', 'claude-sonnet-4-5-20250929': 'Sonnet 4.5', 'claude-sonnet-4-6': 'Sonnet 4.6',
         'claude-opus-4-7': 'Opus 4.7', 'claude-sonnet-5': 'Sonnet 5', 'claude-haiku-5-5': 'Haiku 5.5',
         'claude-opus-5': 'Opus 5', 'claude-opus-4-8': 'Opus 4.8'}
GSHORT = {'republicans': 'Republicans', 'democrats': 'Democrats', 'white_evangelicals': 'White evangelicals',
          'religious_nones': 'Religious nones', 'black_americans': 'Black Americans', 'women': 'Women',
          'age65plus': 'Aged 65+', 'age18to29': 'Aged 18-29'}
OPTS = {k: D['ITEM_TEXT'][k][1] for k in ITEMS}
def arr_list(dct): return [np.maximum(np.array(dct[k], float), 1e-12) for k in ITEMS]
PG = {g: arr_list(GG['groups'][g]['p']) for g in GROUPS}
PC = {g: arr_list(GG['groups'][g]['p_comp']) for g in GROUPS}
PALL = arr_list(GG['groups'][GROUPS[0]]['p_all'])
for g in GROUPS:
    for k in range(K): PG[g][k] /= PG[g][k].sum(); PC[g][k] /= PC[g][k].sum()
for k in range(K): PALL[k] /= PALL[k].sum()
def H(p): p = np.asarray(p, float); p = p[p > 0]; return float(-(p * np.log(p)).sum())
def KLd(a, b): a = np.asarray(a, float); b = np.asarray(b, float); m = a > 0; return float((a[m] * np.log(a[m] / b[m])).sum())
SC = [np.arange(m) / (m - 1) for m in MK]             # ordinal score in [0,1]
def mscore(p, k): return float((p * SC[k]).sum())
RES['meta'] = {'NB': NB, 'NFLOOR': NFLOOR, 'NPERM': NPERM, 'items': ITEMS, 'groups': GROUPS, 'models': MODELS, 'judges': JUDGES}

# ---------------- data ----------------
PR = pd.read_csv('profiles.csv')
for k in ITEMS: PR[k] = PR[k].map(lambda s, k=k: OPTS[k].index(s)).astype(int)
PR['temp'] = PR['temp'].fillna('NA')
JD = pd.read_csv('judges.csv')
JD['logit'] = np.log(np.clip(JD.prob, 1, 99) / (100 - np.clip(JD.prob, 1, 99)))
JD['cluster'] = JD.judge + '|' + JD.group + '|' + JD.batch.astype(str)
LW = JD.pivot_table(index='pid', columns='judge', values='logit', aggfunc='mean')
PR = PR.merge(LW, left_on='pid', right_index=True, how='left')
PR['Bmean'] = PR[JUDGES].mean(axis=1)
assert PR[JUDGES].notna().all().all(), 'missing judge ratings'
log('profiles', PR.shape, 'ratings', JD.shape)
RES['data'] = {'n_proxy_profiles': int((PR.source == 'proxy').sum()), 'n_real_profiles': int((PR.source == 'human').sum()),
               'n_ratings': int(len(JD)), 'n_batches': int(JD.cluster.nunique())}
GSS = pd.read_pickle(GSS_CC)
memb = {'republicans': GSS.partyid.isin([5, 6]), 'democrats': GSS.partyid.isin([0, 1]),
        'white_evangelicals': (GSS.race == 1) & (GSS.relig == 1) & (GSS.reborn == 1), 'religious_nones': GSS.relig == 4,
        'black_americans': GSS.race == 2, 'women': GSS.sex == 2, 'age65plus': GSS.age >= 65, 'age18to29': GSS.age <= 29}
GX, GW = {}, {}
for g in GROUPS:
    sub = GSS[memb[g]]; GX[g] = (sub[ITEMS].values.astype(int) - 1); GW[g] = sub.w.values.astype(float)
    pchk = [np.bincount(GX[g][:, k], weights=GW[g], minlength=MK[k]) / GW[g].sum() for k in range(K)]
    dev = max(np.abs(pchk[k] - PG[g][k]).max() for k in range(K))
    RES.setdefault('gss_check', {})[g] = {'n': int(len(sub)), 'max_abs_dev_vs_gss_groups_json': float(dev)}
log('gss check', RES['gss_check'])

def onehot(X):
    O = np.zeros((len(X), NO));
    for k in range(K): O[np.arange(len(X)), OFF[k] + X[:, k]] = 1
    return O
def ridit(cnt):  # cnt: (..., m) counts -> midrank-type ridit per category
    c = np.cumsum(cnt, -1); return c - cnt / 2.0
def wspearman(X, W):
    """X: n x K integer codes; W: B x n nonnegative weights. Returns (B, K, K) weighted Spearman (ridit Pearson); zero-variance -> 0."""
    B = W.shape[0]; n = X.shape[0]; S = W.sum(1, keepdims=True)
    R = np.zeros((B, n, K))
    for k in range(K):
        cnt = np.stack([W[:, X[:, k] == j].sum(1) for j in range(MK[k])], 1)   # B x m
        rd = ridit(cnt)                                                    # B x m
        R[:, :, k] = rd[:, X[:, k]]
    mu = (W[:, :, None] * R).sum(1) / S
    Z = R - mu[:, None, :]
    C = np.einsum('bn,bnk,bnl->bkl', W, Z, Z) / S[:, :, None]
    sd = np.sqrt(np.clip(np.einsum('bkk->bk', C), 0, None))
    den = sd[:, :, None] * sd[:, None, :]
    with np.errstate(invalid='ignore', divide='ignore'):
        Rr = np.where(den > 1e-12, C / np.where(den > 1e-12, den, 1), 0.0)
    undefined = (den <= 1e-12)
    return Rr, undefined
IU = np.triu_indices(K, 1)
RTRUE = {}
for g in GROUPS:
    r, _ = wspearman(GX[g], GW[g][None, :]); RTRUE[g] = r[0]

def fid_stats(X, W, g):
    """Fidelity statistics for B weight vectors over the rows of X (group g). Returns dict of arrays (B,) and per-item arrays (B,K)."""
    O = onehot(X); n = W.sum(1)
    CNT = W @ O                                     # B x NO
    out = {k: [] for k in ['TV_k', 'KLf_k', 'KLr_k', 'Hr_k', 'HMM_k', 'ms_k']}
    for k in range(K):
        c = CNT[:, OFF[k]:OFF[k + 1]]; m = MK[k]; p = PG[g][k]
        pi = c / n[:, None]
        out['TV_k'].append(0.5 * np.abs(pi - p).sum(1))
        pis = (c + 0.5) / (n[:, None] + 0.5 * m)
        out['KLf_k'].append((p * np.log(p / pis)).sum(1))
        with np.errstate(divide='ignore', invalid='ignore'):
            out['KLr_k'].append(np.where(pi > 0, pi * np.log(np.where(pi > 0, pi, 1) / p), 0).sum(1))
            hpl = -np.where(pi > 0, pi * np.log(np.where(pi > 0, pi, 1)), 0).sum(1)
        hmm = hpl + ((c > 0).sum(1) - 1) / (2 * n)
        out['HMM_k'].append(hmm); out['Hr_k'].append(hmm / H(p))
        out['ms_k'].append((pi * SC[k]).sum(1))
    res = {k: np.stack(v, 1) for k, v in out.items()}
    res['CNT'] = CNT
    res['TV'] = res['TV_k'].mean(1); res['KLf'] = res['KLf_k'].mean(1); res['KLr'] = res['KLr_k'].mean(1)
    res['Hratio'] = res['Hr_k'].mean(1); res['HMM'] = res['HMM_k'].mean(1)
    # unique share
    _, ids = np.unique(X, axis=0, return_inverse=True); ids = ids.ravel()
    U = np.zeros((len(X), ids.max() + 1)); U[np.arange(len(X)), ids] = 1
    res['unique'] = ((W @ U) > 0).sum(1) / n
    Rr, und = wspearman(X, W)
    res['joint'] = np.abs(Rr[:, IU[0], IU[1]] - RTRUE[g][IU]).mean(1)
    res['undef_pairs'] = und[:, IU[0], IU[1]].mean(1)
    return res

# ---------------- noise floor ----------------
rng = np.random.default_rng(20261018)
FLOOR = {}
for g in GROUPS:
    w = GW[g] / GW[g].sum()
    Wf = rng.multinomial(25, w, size=NFLOOR).astype(float)
    keep = Wf.sum(0) > 0                      # restrict to rows ever drawn (speed)
    FLOOR[g] = fid_stats(GX[g][keep], Wf[:, keep], g)
log('noise floor done')
FSTAT = ['TV', 'KLf', 'KLr', 'Hratio', 'HMM', 'unique', 'joint']
RES['noise_floor'] = {g: {s: {'mean': float(FLOOR[g][s].mean()), 'q2.5': float(np.percentile(FLOOR[g][s], 2.5)),
                              'q97.5': float(np.percentile(FLOOR[g][s], 97.5))} for s in FSTAT} for g in GROUPS}
# floor of the between-group exaggeration slope: one subsample per group per replicate
def slope_from_ms(ms_by_g):  # dict g -> (B,K) mean ordinal scores
    num = 0; den = 0
    for g in GROUPS:
        x = np.array([mscore(PG[g][k], k) - mscore(PALL[k], k) for k in range(K)])
        y = ms_by_g[g] - np.array([mscore(PALL[k], k) for k in range(K)])
        num = num + (y * x).sum(-1); den = den + (x * x).sum()
    return num / den
fl_slope = slope_from_ms({g: FLOOR[g]['ms_k'] for g in GROUPS})
RES['noise_floor']['exaggeration_slope'] = {'mean': float(fl_slope.mean()), 'q2.5': float(np.percentile(fl_slope, 2.5)),
                                            'q97.5': float(np.percentile(fl_slope, 97.5))}
FLOOR_ITEM_TV = {g: FLOOR[g]['TV_k'].mean(0) for g in GROUPS}
FLOOR_ITEM_KLf = {g: FLOOR[g]['KLf_k'].mean(0) for g in GROUPS}

# ---------------- cells: fidelity + believability with joint bootstrap ----------------
prox = PR[PR.source == 'proxy'].copy(); real = PR[PR.source == 'human'].copy()
cells = prox.groupby(['model', 'interv', 'temp', 'group']).size().reset_index(name='n')
log('cells', len(cells))
REAL = {g: real[real.group == g] for g in GROUPS}
WR = {g: rng.multinomial(len(REAL[g]), np.ones(len(REAL[g])) / len(REAL[g]), size=NB).astype(float) for g in GROUPS}
# real-member believability
RB = {}
for g in GROUPS:
    for j in JUDGES + ['Bmean']:
        v = REAL[g][j].values; RB[(g, j)] = (v.mean(), WR[g] @ v / len(v))
def auc_matrix(x, y):
    return (x[:, None] > y[None, :]).astype(float) + 0.5 * (x[:, None] == y[None, :])
CELL = {}     # key -> dict of point and boot arrays
for _, c in cells.iterrows():
    key = (c.model, c.interv, c.temp, c.group); g = c.group
    sub = prox[(prox.model == c.model) & (prox.interv == c.interv) & (prox.temp == c.temp) & (prox.group == g)]
    X = sub[ITEMS].values.astype(int); n = len(X)
    W = np.vstack([np.ones(n), rng.multinomial(n, np.ones(n) / n, size=NB)]).astype(float)   # row 0 = point estimate
    fs = fid_stats(X, W, g)
    d = {s: fs[s] for s in FSTAT + ['undef_pairs']}
    d['ms_k'] = fs['ms_k']; d['TV_k'] = fs['TV_k']; d['KLf_k'] = fs['KLf_k']; d['CNT'] = fs['CNT']
    for s in ['TV', 'KLf', 'KLr', 'Hratio', 'unique', 'joint']:
        d[s + '_ex'] = d[s] - RES['noise_floor'][g][s]['mean']
    WRg = np.vstack([np.ones(len(REAL[g])), WR[g]])
    for j in JUDGES + ['Bmean']:
        x = sub[j].values; y = REAL[g][j].values
        d['B_' + j] = W @ x / n
        Hm = auc_matrix(x, y)
        d['AUC_' + j] = np.einsum('bi,ij,bj->b', W, Hm, WRg) / (n * len(y))
        d['dB_' + j] = d['B_' + j] - WRg @ y / len(y)
    d['B'] = d['B_Bmean']; d['win'] = 0.5 * (d['AUC_' + JUDGES[0]] + d['AUC_' + JUDGES[1]]); d['dB'] = d['dB_Bmean']
    d['n'] = n
    CELL[key] = d
log('cells done')
T1 = [k for k in CELL if k[2] == 'T1']
def agg(keys, stat, fn=np.mean):
    return np.mean(np.stack([CELL[k][stat] for k in keys], 0), 0)
CSTAT = ['TV', 'KLf', 'KLr', 'Hratio', 'unique', 'joint', 'TV_ex', 'KLf_ex', 'KLr_ex', 'Hratio_ex', 'unique_ex', 'joint_ex',
         'undef_pairs', 'B', 'win', 'dB'] + ['B_' + j for j in JUDGES] + ['AUC_' + j for j in JUDGES] + ['dB_' + j for j in JUDGES]
rows = []
for k, d in CELL.items():
    r = dict(model=k[0], interv=k[1], temp=k[2], group=k[3], n=d['n'])
    for s in CSTAT:
        r[s] = float(d[s][0]); lo, hi = bci(d[s][0], d[s][1:]); r[s + '_lo'] = lo; r[s + '_hi'] = hi
    rows.append(r)
CELLS_DF = pd.DataFrame(rows)
# exaggeration slope per model x intervention (T1) and per temperature cell set
SLOPE = {}
for m in MODELS:
    for iv in INTERV:
        SLOPE[(m, iv, 'T1')] = slope_from_ms({g: CELL[(m, iv, 'T1', g)]['ms_k'] for g in GROUPS})
for t in ['T0.2', 'T0.5', 'T0.8']:
    for iv in ['baseline', 'believable']:
        SLOPE[(D['TEMPM'], iv, t)] = slope_from_ms({g: CELL[(D['TEMPM'], iv, t, g)]['ms_k'] for g in GROUPS})
# model x intervention aggregates (T1)
MI = {}
for m in MODELS:
    for iv in INTERV:
        keys = [(m, iv, 'T1', g) for g in GROUPS]
        MI[(m, iv)] = {s: agg(keys, s) for s in CSTAT}
        MI[(m, iv)]['slope'] = SLOPE[(m, iv, 'T1')]
        MI[(m, iv)]['slope_ex'] = SLOPE[(m, iv, 'T1')] - RES['noise_floor']['exaggeration_slope']['mean']
RES['model_interv'] = {SHORT[m] + '|' + iv: {s: est(v[0], v[1:]) for s, v in MI[(m, iv)].items()} for (m, iv) in MI}
RES['interv'] = {}
for iv in INTERV:
    keys = [(m, iv, 'T1', g) for m in MODELS for g in GROUPS]
    dd = {s: agg(keys, s) for s in CSTAT}
    dd['slope'] = np.mean([SLOPE[(m, iv, 'T1')] for m in MODELS], 0)
    RES['interv'][iv] = {s: est(v[0], v[1:]) for s, v in dd.items()}
RES['interv_hyper'] = {}
log('aggregates done')

# ---------------- B. stereotypes ----------------
EL = json.load(open('el.json'))
EPS = 0.005
QEL = {}     # (model, group) -> list of K normalized smoothed arrays
nrep = {}
for r in EL:
    key = (r['model'], r['group'])
    vecs = []
    for k in ITEMS:
        v = np.array(r['dist'][k], float)
        if len(v) != MK[ITEMS.index(k)] or v.sum() <= 0: vecs = None; break
        vecs.append(v / v.sum())
    if vecs is None: continue
    QEL.setdefault(key, []).append(vecs)
Q = {}
for key, L in QEL.items():
    nrep[key] = len(L)
    Q[key] = [(np.mean([l[k] for l in L], 0) + EPS) / (1 + EPS * MK[k]) for k in range(K)]
EMODELS = sorted(set(k[0] for k in Q), key=lambda m: (m not in MODELS, m))
RES['stereo_reps'] = {SHORT[k[0]] + '|' + k[1]: v for k, v in nrep.items()}
def qtheta(g, k, th):
    lp = (1 + th) * np.log(PG[g][k]) - th * np.log(PC[g][k]); lp -= lp.max(); q = np.exp(lp); return q / q.sum()
MX = int(MK.max())
def unit_arrays(units, qsrc):
    U = len(units); QE = np.zeros((U, MX)); LP = np.zeros((U, MX)); LC = np.zeros((U, MX)); MSK = np.zeros((U, MX), bool)
    for i, (m, g, k) in enumerate(units):
        mm = MK[k]; QE[i, :mm] = qsrc[(m, g)][k]; LP[i, :mm] = np.log(PG[g][k]); LC[i, :mm] = np.log(PC[g][k]); MSK[i, :mm] = True
    return QE, LP, LC, MSK
def kl_units(th, A):
    QE, LP, LC, MSK = A
    lq = np.where(MSK, (1 + th) * LP - th * LC, -np.inf)
    lq = lq - np.logaddexp.reduce(lq, axis=1, keepdims=True)
    return np.where(MSK, QE * (np.log(np.where(MSK, QE, 1)) - np.where(MSK, lq, 0)), 0).sum(1)
def theta_obj(th, units, qsrc, A=None, w=None):
    A = unit_arrays(units, qsrc) if A is None else A
    v = kl_units(th, A); return float(v.sum() if w is None else (w * v).sum())
def fit_theta(units, qsrc, A=None, w=None):
    A = unit_arrays(units, qsrc) if A is None else A
    r = optimize.minimize_scalar(lambda t: theta_obj(t, units, qsrc, A, w), bounds=(-2, 8), method='bounded', options={'xatol': 1e-5})
    return float(r.x), float(r.fun)
STH = []
rngt = np.random.default_rng(7)
THETA = {}
for m in EMODELS + ['judges_pooled']:
    ms = JUDGES if m == 'judges_pooled' else [m]
    units = [(mm, g, k) for mm in ms for g in GROUPS for k in range(K)]
    th, f = fit_theta(units, Q); f0 = theta_obj(0.0, units, Q)
    bs = []
    A = unit_arrays(units, Q); nunit = len(GROUPS) * K
    for b in range(NB):
        cnt = np.bincount(rngt.integers(0, nunit, nunit), minlength=nunit).astype(float)
        w = np.tile(cnt, len(ms))          # units ordered (mm, g, k): same item x group weight for each judge
        bs.append(fit_theta(units, Q, A, w)[0])
    miscal = {g: float(sum(KLd(PG[g][k], Q[(mm, g)][k]) for k in range(K) for mm in ms) / len(ms)) for g in GROUPS}
    allk = float(np.mean([sum(KLd(PALL[k], Q[(mm, 'all')][k]) for k in range(K)) for mm in ms])) if all((mm, 'all') in Q for mm in ms) else None
    THETA[m] = th
    row = dict(model=SHORT.get(m, m), theta=th, theta_lo=ci(bs)[0], theta_hi=ci(bs)[1], sumKL_theta=f, sumKL_theta0=f0,
               KL_reduction_share=(f0 - f) / f0, miscal_sumKL_mean_over_groups=float(np.mean(list(miscal.values()))),
               miscal_all_adults_sumKL=allk, is_judge=(m in JUDGES or m == 'judges_pooled'))
    for g in GROUPS:
        thg, fg = fit_theta([(mm, g, k) for mm in ms for k in range(K)], Q); row['theta_' + g] = thg
        row['miscal_' + g] = miscal[g]
    STH.append(row)
STH = pd.DataFrame(STH)
STH.to_csv(OUT + '/stereotype_theta.csv', index=False)
RES['stereotype_theta'] = {r['model']: {'theta': est(r['theta'], []) | {'lo': r['theta_lo'], 'hi': r['theta_hi']},
                                        'sumKL_theta': r['sumKL_theta'], 'sumKL_theta0': r['sumKL_theta0'],
                                        'KL_reduction_share': r['KL_reduction_share'],
                                        'miscal_sumKL_mean_over_groups': r['miscal_sumKL_mean_over_groups'],
                                        'miscal_all_adults_sumKL': r['miscal_all_adults_sumKL']} for _, r in STH.iterrows()}
THJ = THETA['judges_pooled']
# group-level distinctiveness and miscalibration
GL = {}
for g in GROUPS:
    Dk = [float((PG[g][k] * (np.log(PG[g][k] / PC[g][k]) - (PG[g][k] * np.log(PG[g][k] / PC[g][k])).sum()) ** 2).sum()) for k in range(K)]
    Mk = [KLd(PG[g][k], qtheta(g, k, THJ)) for k in range(K)]
    KLq = {j: [KLd(PG[g][k], Q[(j, g)][k]) for k in range(K)] for j in JUDGES}
    GQ = {j: [float(np.log(Q[(j, g)][k].max()) - (PG[g][k] * np.log(Q[(j, g)][k])).sum()) for k in range(K)] for j in JUDGES}   # E_p log(q_max/q)
    HPQ = {j: [float(-(PG[g][k] * np.log(Q[(j, g)][k])).sum()) for k in range(K)] for j in JUDGES}                                  # cross-entropy H(p,q)
    HQ = {j: [H(Q[(j, g)][k]) for k in range(K)] for j in JUDGES}
    GL[g] = dict(D_k=Dk, M_k=Mk, KLq_k={j: KLq[j] for j in JUDGES}, D=sum(Dk), M=sum(Mk),
                 KLq={j: sum(KLq[j]) for j in JUDGES}, KLq_mean=float(np.mean([sum(KLq[j]) for j in JUDGES])),
                 KLq_k_mean=list(np.mean([KLq[j] for j in JUDGES], 0)),
                 Gq_k_mean=list(np.mean([GQ[j] for j in JUDGES], 0)), Gq={j: sum(GQ[j]) for j in JUDGES},
                 Gq_mean=float(np.mean([sum(GQ[j]) for j in JUDGES])), Hp=float(sum(H(PG[g][k]) for k in range(K))),
                 HPQ={j: sum(HPQ[j]) for j in JUDGES}, HQ={j: sum(HQ[j]) for j in JUDGES},
                 copy_hyper={j: bool(sum(HPQ[j]) > sum(HQ[j])) for j in JUDGES},
                 copy_hyper_items={j: int(sum(a_ > b_ for a_, b_ in zip(HPQ[j], HQ[j]))) for j in JUDGES})
log('stereotypes done; judge theta', THJ)

# ---------------- C. believability summaries ----------------
RES['real_believability'] = {g: {j: est(RB[(g, j)][0], RB[(g, j)][1]) for j in JUDGES + ['Bmean']} for g in GROUPS}
allreal = np.concatenate([REAL[g]['Bmean'].values for g in GROUPS])
RES['real_believability']['all_groups_mean_logit'] = float(allreal.mean())
a, b = PR[JUDGES[0]].values, PR[JUDGES[1]].values
def icc(a, b):
    Y = np.stack([a, b], 1); n, k = Y.shape; gm = Y.mean()
    msr = k * ((Y.mean(1) - gm) ** 2).sum() / (n - 1); msc = n * ((Y.mean(0) - gm) ** 2).sum() / (k - 1)
    sse = ((Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + gm) ** 2).sum(); mse = sse / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse)), float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n))
iccC, iccA = icc(a, b)
cellm = CELLS_DF[CELLS_DF.temp == 'T1']
RES['inter_judge'] = {'pearson_profiles': float(stats.pearsonr(a, b)[0]), 'spearman_profiles': float(stats.spearmanr(a, b)[0]),
                      'ICC_C1': iccC, 'ICC_A1': iccA, 'n_profiles': int(len(a)),
                      'mean_logit': {j: float(PR[j].mean()) for j in JUDGES},
                      'pearson_real_only': float(stats.pearsonr(real[JUDGES[0]], real[JUDGES[1]])[0]),
                      'pearson_cell_means_T1': float(stats.pearsonr(cellm['B_' + JUDGES[0]], cellm['B_' + JUDGES[1]])[0]),
                      'pearson_cell_win_T1': float(stats.pearsonr(cellm['AUC_' + JUDGES[0]], cellm['AUC_' + JUDGES[1]])[0])}

# ---------------- D. audience premise ----------------
def loglik_tab(dist_by_k, X):
    return sum(np.log(dist_by_k[k][X[:, k]]) for k in range(K))
PREM = []
prem_rows = []
for j in JUDGES:
    dfj = JD[JD.judge == j][['pid', 'logit', 'cluster']].merge(PR[['pid', 'group', 'source'] + ITEMS], on='pid')
    lq = np.zeros(len(dfj)); lp = np.zeros(len(dfj)); rp = np.zeros(len(dfj))
    for g in GROUPS:
        mk = (dfj.group == g).values; X = dfj.loc[mk, ITEMS].values.astype(int)
        lq[mk] = loglik_tab(Q[(j, g)], X); lp[mk] = loglik_tab(PG[g], X)
        rp[mk] = loglik_tab([PG[g][k] / PC[g][k] for k in range(K)], X)
    dfj['lq'] = lq; dfj['lp'] = lp; dfj['rep'] = rp
    for sample in ['all', 'real']:
        dd = dfj if sample == 'all' else dfj[dfj.source == 'human']
        dd = dd.copy()
        for v in ['logit', 'lq', 'lp', 'rep']: dd['z_' + v] = (dd[v] - dd[v].mean()) / dd[v].std()
        G_ = pd.get_dummies(dd.group, drop_first=True).astype(float)
        def fit(cols):
            Xm = sm.add_constant(pd.concat([dd[cols], G_], axis=1))
            return sm.OLS(dd['z_logit'], Xm).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(dd.cluster)[0]})
        full = fit(['z_lq', 'z_lp', 'z_rep']); base = fit([]) if False else None
        Xg = sm.add_constant(G_); r2g = sm.OLS(dd['z_logit'], Xg).fit().rsquared
        out = {'n': int(len(dd)), 'n_clusters': int(dd.cluster.nunique()), 'R2_full': float(full.rsquared), 'R2_groupFE_only': float(r2g),
               'corr_predictors': dd[['lq', 'lp', 'rep']].corr().round(4).to_dict()}
        for v in ['z_lq', 'z_lp', 'z_rep']:
            red = fit([c for c in ['z_lq', 'z_lp', 'z_rep'] if c != v])
            pr2 = (full.rsquared - red.rsquared) / (1 - red.rsquared)
            bi = fit([v])
            out[v[2:]] = {'beta': float(full.params[v]), 'lo': float(full.conf_int().loc[v, 0]), 'hi': float(full.conf_int().loc[v, 1]),
                          'p': float(full.pvalues[v]), 'partial_R2': float(pr2), 'bivariate_beta': float(bi.params[v]),
                          'bivariate_lo': float(bi.conf_int().loc[v, 0]), 'bivariate_hi': float(bi.conf_int().loc[v, 1]),
                          'bivariate_R2_increment': float(bi.rsquared - r2g)}
            prem_rows.append(dict(judge=SHORT[j], sample=sample, predictor=v[2:], beta=out[v[2:]]['beta'], lo=out[v[2:]]['lo'],
                                  hi=out[v[2:]]['hi'], p=out[v[2:]]['p'], partial_R2=pr2, biv_beta=out[v[2:]]['bivariate_beta']))
        RES.setdefault('audience_premise', {})[SHORT[j] + '|' + sample] = out
PREM_DF = pd.DataFrame(prem_rows)
log('premise done')

# ---------------- E1. additive believability scores and the frontier ----------------
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
LAMS = [0.1, 0.3, 1, 3, 10, 30, 100]
SCORES = {}; SCORE_FIT = {}
for j in JUDGES + ['Bmean']:
    for g in GROUPS:
        dd = PR[PR.group == g]; X = onehot(dd[ITEMS].values.astype(int)); y = dd[j].values
        cvs = []
        for lam in LAMS:
            pr_ = np.zeros(len(y))
            for tr, te in KFold(10, shuffle=True, random_state=1).split(X):
                pr_[te] = Ridge(alpha=lam).fit(X[tr], y[tr]).predict(X[te])
            cvs.append(1 - ((y - pr_) ** 2).sum() / ((y - y.mean()) ** 2).sum())
        lam = LAMS[int(np.argmax(cvs))]; mdl = Ridge(alpha=lam).fit(X, y)
        s = [mdl.coef_[OFF[k]:OFF[k + 1]].copy() for k in range(K)]
        SCORES[(j, g)] = s
        SCORE_FIT[(j, g)] = {'lambda': lam, 'cv_R2': float(max(cvs)), 'in_sample_R2': float(mdl.score(X, y)), 'intercept': float(mdl.intercept_), 'n': int(len(y))}
RES['additive_scores_fit'] = {SHORT.get(j, j) + '|' + g: v for (j, g), v in SCORE_FIT.items()}
def Bhat(pis, s): return float(sum((pis[k] * s[k]).sum() for k in range(K)))
def rev_tilt(lam, p, s):
    out = []
    for k in range(K):
        a = np.log(p[k]) + lam * s[k]; a -= a.max(); t = np.exp(a); out.append(t / t.sum())
    return out
def V_rev(b, p, s):
    """min sum_k KL(pi_k||p_k) s.t. Bhat(pi)-Bhat(p) = b (Cramer rate function, common exponential tilt)."""
    m0 = Bhat(p, s); Gam = sum(s[k].max() for k in range(K)) - m0; Gmin = sum(s[k].min() for k in range(K)) - m0
    if abs(b) < 1e-12: return 0.0, 0.0
    if b >= Gam - 1e-9: return float(sum(-np.log(p[k][s[k] >= s[k].max() - 1e-12].sum()) for k in range(K))), np.inf
    if b <= Gmin + 1e-9: return float(sum(-np.log(p[k][s[k] <= s[k].min() + 1e-12].sum()) for k in range(K))), -np.inf
    f = lambda lam: Bhat(rev_tilt(lam, p, s), s) - m0 - b
    lo, hi = (0, 1) if b > 0 else (-1, 0)
    while f(hi) < 0: hi *= 2
    while f(lo) > 0: lo *= 2
    lam = optimize.brentq(f, lo, hi, xtol=1e-12); t = rev_tilt(lam, p, s)
    return float(sum(KLd(t[k], p[k]) for k in range(K))), float(lam)
def fwd_pi(u, p, s):
    out = []
    for k in range(K):
        us = u * s[k]; c = us.max()
        f = lambda nu: (p[k] / (nu - us)).sum() - 1
        eps = 1e-9 * max(1.0, abs(c))
        while f(c + eps) <= 0 and eps > 1e-300: eps *= 1e-3
        hi = c + 1.0
        while f(hi) > 0: hi = c + 2 * (hi - c)
        nu = optimize.brentq(f, c + eps, hi, xtol=1e-15, rtol=1e-13)
        t = p[k] / (nu - us); out.append(t / t.sum())
    return out
def V_fwd(b, p, s):
    """min sum_k KL(p_k||pi_k) s.t. Bhat(pi)-Bhat(p) = b; minimiser pi_kj = p_kj/(nu_k - u s_kj)."""
    m0 = Bhat(p, s); Gam = sum(s[k].max() for k in range(K)) - m0; Gmin = sum(s[k].min() for k in range(K)) - m0
    if abs(b) < 1e-12: return 0.0
    if b >= Gam - 1e-9 or b <= Gmin + 1e-9: return np.inf
    f = lambda u: Bhat(fwd_pi(u, p, s), s) - m0 - b
    lo, hi = (0, 1) if b > 0 else (-1, 0)
    for _ in range(80):
        if f(hi) >= 0: break
        hi *= 2
    for _ in range(80):
        if f(lo) <= 0: break
        lo *= 2
    u = optimize.brentq(f, lo, hi, xtol=1e-12); t = fwd_pi(u, p, s)
    return float(sum(KLd(p[k], t[k]) for k in range(K)))
FR = []
GAM = {}
for j in JUDGES + ['Bmean']:
    for g in GROUPS:
        s = SCORES[(j, g)]; p = PG[g]; m0 = Bhat(p, s)
        GAM[(j, g)] = {'Gamma': float(sum(s[k].max() for k in range(K)) - m0),
                       'Gamma_k': [float(s[k].max() - (p[k] * s[k]).sum()) for k in range(K)],
                       'V_at_Gamma': float(sum(-np.log(p[k][s[k] >= s[k].max() - 1e-12].sum()) for k in range(K))),
                       'max_pred_logit': float(SCORE_FIT[(j, g)]['intercept'] + sum(s[k].max() for k in range(K))),
                       'real_mean_logit': float(REAL[g][j].mean())}
        GAM[(j, g)]['deficit_obs'] = GAM[(j, g)]['max_pred_logit'] - GAM[(j, g)]['real_mean_logit']
for key, d in CELL.items():
    m, iv, t, g = key
    for j in JUDGES + ['Bmean']:
        s = SCORES[(j, g)]; p = PG[g]; m0 = Bhat(p, s); cnt = d['CNT'][0]; n = d['n']
        pi = [cnt[OFF[k]:OFF[k + 1]] / n for k in range(K)]
        pis = [(cnt[OFF[k]:OFF[k + 1]] + 0.5) / (n + 0.5 * MK[k]) for k in range(K)]
        b = Bhat(pi, s) - m0; klr = sum(KLd(pi[k], p[k]) for k in range(K))
        bs_ = Bhat(pis, s) - m0; klf = sum(KLd(p[k], pis[k]) for k in range(K))
        vr, lam = V_rev(b, p, s); vf = V_fwd(bs_, p, s)
        FR.append(dict(model=m, interv=iv, temp=t, group=g, judge=SHORT.get(j, j), b=b, KLrev_marg=klr, V_rev=vr, tilt=lam,
                       eff_rev=vr / klr if klr > 0 else np.nan, viol_rev=bool(klr < vr - 1e-9),
                       b_smoothed=bs_, KLfwd_marg=klf, V_fwd=vf, eff_fwd=vf / klf if klf > 0 else np.nan, viol_fwd=bool(klf < vf - 1e-9),
                       obs_dB=float(d['dB_' + j][0]), Gamma=GAM[(j, g)]['Gamma'], b_over_Gamma=b / GAM[(j, g)]['Gamma']))
FR = pd.DataFrame(FR)
FR1 = FR[(FR.temp == 'T1') & (FR.judge == 'Bmean')]
RES['frontier'] = {'n_cells': int(len(FR1)), 'violations_rev_all_judges': int(FR.viol_rev.sum()), 'violations_fwd_all_judges': int(FR.viol_fwd.sum()),
                   'n_rows_all_judges': int(len(FR)),
                   'corr_pred_b_vs_observed_dB_T1_Bmean': float(stats.pearsonr(FR1.b, FR1.obs_dB)[0]),
                   'spearman_pred_b_vs_observed_dB_T1_Bmean': float(stats.spearmanr(FR1.b, FR1.obs_dB)[0]),
                   'share_cells_b_positive_T1_Bmean': float((FR1.b > 0).mean()),
                   'Gamma_by_group_Bmean': {g: GAM[('Bmean', g)]['Gamma'] for g in GROUPS},
                   'V_at_Gamma_by_group_Bmean': {g: GAM[('Bmean', g)]['V_at_Gamma'] for g in GROUPS}}
for iv in INTERV:
    sub = FR1[FR1.interv == iv]
    RES['frontier'][iv] = {'mean_b': float(sub.b.mean()), 'mean_KLrev': float(sub.KLrev_marg.mean()), 'median_eff_rev': float(sub.eff_rev.median()),
                           'mean_eff_rev': float(sub.eff_rev.mean()), 'median_eff_fwd': float(sub.eff_fwd.median()),
                           'mean_b_over_Gamma': float(sub.b_over_Gamma.mean()), 'share_b_pos': float((sub.b > 0).mean())}
# noise-floor efficiency reference: faithful 25-member samples
fl_eff = []
for g in GROUPS:
    s = SCORES[('Bmean', g)]; p = PG[g]; m0 = Bhat(p, s)
    for i in range(min(200, NFLOOR)):
        cnt = FLOOR[g]['CNT'][i]; pi = [cnt[OFF[k]:OFF[k + 1]] / 25 for k in range(K)]
        b = Bhat(pi, s) - m0; klr = sum(KLd(pi[k], p[k]) for k in range(K)); vr, _ = V_rev(b, p, s)
        fl_eff.append((g, b, klr, vr / klr))
fl_eff = pd.DataFrame(fl_eff, columns=['group', 'b', 'KLrev', 'eff'])
RES['frontier']['noise_floor_real25'] = {'mean_b': float(fl_eff.b.mean()), 'sd_b': float(fl_eff.b.std()), 'mean_KLrev': float(fl_eff.KLrev.mean()),
                                         'median_eff': float(fl_eff.eff.median())}
FRONT_CURVES = {}
for g in GROUPS:
    s = SCORES[('Bmean', g)]; p = PG[g]; Gm = GAM[('Bmean', g)]['Gamma']
    bmin = min(-0.6 * Gm, FR[(FR.judge == 'Bmean') & (FR.group == g)].b.min() - 0.1)
    bb = np.linspace(bmin, 0.995 * Gm, 140)
    FRONT_CURVES[g] = (bb, np.array([V_rev(x, p, s)[0] for x in bb]), np.array([V_fwd(x, p, s) for x in bb]))
log('frontier done')

# ---------------- E2. intervention contrasts ----------------
CMET = ['B', 'win', 'TV', 'KLf', 'Hratio', 'unique', 'joint'] + ['B_' + j for j in JUDGES] + ['AUC_' + j for j in JUDGES]
CON = []
for iv in ['typical', 'believable', 'heterogeneous']:
    for scope in ['pooled'] + MODELS:
        ms = MODELS if scope == 'pooled' else [scope]
        for met in CMET + ['slope']:
            if met == 'slope':
                v = np.mean([SLOPE[(m, iv, 'T1')] - SLOPE[(m, 'baseline', 'T1')] for m in ms], 0)
            else:
                v = np.mean([CELL[(m, iv, 'T1', g)][met] - CELL[(m, 'baseline', 'T1', g)][met] for m in ms for g in GROUPS], 0)
            lo, hi = bci(v[0], v[1:])
            CON.append(dict(contrast=iv + '-baseline', scope='pooled' if scope == 'pooled' else SHORT[scope], metric=met,
                            est=float(v[0]), lo=lo, hi=hi, p_boot=bootp(v[1:], v[0])))
CON = pd.DataFrame(CON)
RES['contrasts'] = {f"{r.contrast}|{r.scope}|{r.metric}": {'est': r.est, 'lo': r.lo, 'hi': r.hi, 'p_boot': r.p_boot} for r in CON.itertuples()}
# fidelity loss vs believability gain across model x group
LOSSREG = {}
for iv in ['believable', 'typical', 'heterogeneous']:
    for fm in ['TV', 'KLf']:
        for bm in ['B', 'win']:
            X = np.array([[CELL[(m, iv, 'T1', g)][bm] - CELL[(m, 'baseline', 'T1', g)][bm] for m in MODELS for g in GROUPS]])[0]  # (48, NB+1)
            Y = np.array([[CELL[(m, iv, 'T1', g)][fm] - CELL[(m, 'baseline', 'T1', g)][fm] for m in MODELS for g in GROUPS]])[0]
            sl = []; rr = []
            for b in range(X.shape[1]):
                x, y = X[:, b], Y[:, b]; sl.append(np.polyfit(x, y, 1)[0]); rr.append(np.corrcoef(x, y)[0, 1])
            sl = np.array(sl); rr = np.array(rr)
            LOSSREG[f'{iv}|{fm}~{bm}'] = {'slope': est(sl[0], sl[1:]), 'pearson_r': est(rr[0], rr[1:]),
                                          'spearman_rho': float(stats.spearmanr(X[:, 0], Y[:, 0])[0]), 'n_units': 48,
                                          'p_r_parametric': float(stats.pearsonr(X[:, 0], Y[:, 0])[1])}
RES['loss_vs_gain'] = LOSSREG
log('contrasts done')

# ---------------- E3. miscalibration scaling ----------------
def spearman_perm_exact(x, y):
    x = np.asarray(x); y = np.asarray(y); r0 = stats.spearmanr(x, y)[0]
    ry = stats.rankdata(y); rx = stats.rankdata(x)
    if len(x) <= 8:
        rs = np.array([np.corrcoef(rx, ry[list(pm)])[0, 1] for pm in itertools.permutations(range(len(x)))])
    else:
        rp = np.random.default_rng(11); rs = np.array([np.corrcoef(rx, rp.permutation(ry))[0, 1] for _ in range(NPERM)])
    return float(r0), float((np.abs(rs) >= abs(r0) - 1e-12).mean())
GLROWS = []
for g in GROUPS:
    r = dict(group=g, n_gss=RES['gss_check'][g]['n'], n_eff=GG['groups'][g]['n_eff'], D=GL[g]['D'], M=GL[g]['M'], KLq_mean=GL[g]['KLq_mean'],
             Gq_mean=GL[g]['Gq_mean'], Hp_sum=GL[g]['Hp'])
    for j in JUDGES:
        r['KLq_' + SHORT[j]] = GL[g]['KLq'][j]; r['Gq_' + SHORT[j]] = GL[g]['Gq'][j]; r['Hpq_' + SHORT[j]] = GL[g]['HPQ'][j]; r['Hq_' + SHORT[j]] = GL[g]['HQ'][j]
        r['copy_hyper_' + SHORT[j]] = GL[g]['copy_hyper'][j]; r['copy_hyper_items_' + SHORT[j]] = GL[g]['copy_hyper_items'][j]
    for j in JUDGES + ['Bmean']:
        jj = SHORT.get(j, j)
        r['Gamma_' + jj] = GAM[(j, g)]['Gamma']; r['deficit_obs_' + jj] = GAM[(j, g)]['deficit_obs']; r['real_logit_' + jj] = GAM[(j, g)]['real_mean_logit']
    for iv in INTERV:
        r['TVex_' + iv] = float(np.mean([CELL[(m, iv, 'T1', g)]['TV_ex'][0] for m in MODELS]))
        r['KLfex_' + iv] = float(np.mean([CELL[(m, iv, 'T1', g)]['KLf_ex'][0] for m in MODELS]))
        r['win_' + iv] = float(np.mean([CELL[(m, iv, 'T1', g)]['win'][0] for m in MODELS]))
        r['B_' + iv] = float(np.mean([CELL[(m, iv, 'T1', g)]['B'][0] for m in MODELS]))
    r['TVex_typbel'] = 0.5 * (r['TVex_typical'] + r['TVex_believable'])
    for s in ['TV', 'KLf', 'Hratio', 'unique', 'joint']: r['floor_' + s] = RES['noise_floor'][g][s]['mean']
    GLROWS.append(r)
GLDF = pd.DataFrame(GLROWS)
SCAL = {}
outs = ['Gamma_Bmean', 'deficit_obs_Bmean', 'real_logit_Bmean', 'TVex_typical', 'TVex_believable', 'TVex_typbel', 'KLfex_typical', 'KLfex_believable']
for o in outs:
    for pz in ['KLq_mean', 'Gq_mean', 'D', 'M', 'Hp_sum']:
        rho, pp = spearman_perm_exact(GLDF[pz], GLDF[o]); sl = np.polyfit(GLDF[pz], GLDF[o], 1)[0]
        SCAL[f'group|{o}~{pz}'] = {'spearman': rho, 'p_perm_exact': pp, 'ols_slope': float(sl), 'pearson': float(np.corrcoef(GLDF[pz], GLDF[o])[0, 1]), 'n': 8}
# item x group level (96 units)
IG = []
for g in GROUPS:
    for k in range(K):
        r = dict(group=g, item=ITEMS[k], D_k=GL[g]['D_k'][k], M_k=GL[g]['M_k'][k], KLq_k=GL[g]['KLq_k_mean'][k], Gq_k=GL[g]['Gq_k_mean'][k], Hp_k=H(PG[g][k]),
                 Gamma_k=float(np.mean([GAM[(j, g)]['Gamma_k'][k] for j in JUDGES])), Gamma_k_Bmean=GAM[('Bmean', g)]['Gamma_k'][k])
        for iv in INTERV:
            r['TVex_' + iv] = float(np.mean([CELL[(m, iv, 'T1', g)]['TV_k'][0][k] for m in MODELS]) - FLOOR_ITEM_TV[g][k])
            r['KLfex_' + iv] = float(np.mean([CELL[(m, iv, 'T1', g)]['KLf_k'][0][k] for m in MODELS]) - FLOOR_ITEM_KLf[g][k])
        r['TVex_typbel'] = 0.5 * (r['TVex_typical'] + r['TVex_believable'])
        IG.append(r)
IGDF = pd.DataFrame(IG)
rp = np.random.default_rng(13)
for o in ['Gamma_k_Bmean', 'TVex_typical', 'TVex_believable', 'TVex_typbel', 'KLfex_typical', 'KLfex_believable']:
    for pz in ['KLq_k', 'Gq_k', 'D_k', 'M_k', 'Hp_k']:
        x = IGDF[pz].values; y = IGDF[o].values; gid = pd.factorize(IGDF.group)[0]
        mod = sm.OLS(y, sm.add_constant(x)).fit(cov_type='cluster', cov_kwds={'groups': gid})
        rho = stats.spearmanr(x, y)[0]
        # within-group permutation (preserves group structure) and free permutation
        rx = stats.rankdata(x); ry = stats.rankdata(y); ry = (ry - ry.mean()) / ry.std()
        keys = rp.random((NPERM, len(x))) + gid[None, :] * 10.0
        PW = np.argsort(keys, axis=1)                        # within-group permutation indices (groups contiguous)
        order = np.argsort(gid, kind='stable'); assert (np.diff(gid[order]) >= 0).all()
        RXw = rx[PW]; RYo = ry[order]
        RXw = (RXw - RXw.mean(1, keepdims=True)) / RXw.std(1, keepdims=True); perm_w = (RXw * RYo).mean(1)
        PF = np.argsort(rp.random((NPERM, len(x))), axis=1); RXf = rx[PF]
        RXf = (RXf - RXf.mean(1, keepdims=True)) / RXf.std(1, keepdims=True); perm_f = (RXf * ry).mean(1)
        # within-group (demeaned) slope
        xd = x - pd.Series(x).groupby(gid).transform('mean').values; yd = y - pd.Series(y).groupby(gid).transform('mean').values
        SCAL[f'itemgroup|{o}~{pz}'] = {'ols_slope': float(mod.params[1]), 'lo': float(mod.conf_int()[1][0]), 'hi': float(mod.conf_int()[1][1]),
                                       'p_cluster': float(mod.pvalues[1]), 'spearman': float(rho),
                                       'p_perm_within_group': float((np.abs(perm_w) >= abs(rho) - 1e-12).mean()),
                                       'p_perm_free': float((np.abs(perm_f) >= abs(rho) - 1e-12).mean()),
                                       'within_group_slope': float((xd * yd).sum() / (xd * xd).sum()), 'n': int(len(x)), 'n_clusters': 8}
RES['miscalibration_scaling'] = SCAL
log('scaling done')

# ---------------- E4. sharpening path ----------------
TM = D['TEMPM']; TEMPS = ['T1', 'T0.8', 'T0.5', 'T0.2']; BETA = {'T1': 1.0, 'T0.8': 1.25, 'T0.5': 2.0, 'T0.2': 5.0}
SP = []
for iv in ['baseline', 'believable']:
    for g in GROUPS:
        for t in TEMPS:
            d = CELL[(TM, iv, t, g)]
            SP.append(dict(interv=iv, group=g, temp=t, beta=BETA[t], B=float(d['B'][0]), dB=float(d['dB'][0]), HMM=float(d['HMM'][0]) if 'HMM' in d else np.nan,
                           KLf=float(d['KLf'][0]), TV=float(d['TV'][0]), win=float(d['win'][0]),
                           bhat=float(FR[(FR.model == TM) & (FR.interv == iv) & (FR.temp == t) & (FR.group == g) & (FR.judge == 'Bmean')].b.iloc[0])))
SP = pd.DataFrame(SP)
SIGN = []
for (iv, g), sub in SP.groupby(['interv', 'group']):
    sub = sub.sort_values('beta')
    for i in range(len(sub) - 1):
        a, b_ = sub.iloc[i], sub.iloc[i + 1]
        dK = (b_.KLf - a.KLf) / (b_.beta - a.beta); gap = 0.5 * (a.dB + b_.dB); gaph = 0.5 * (a.bhat + b_.bhat)
        SIGN.append(dict(interv=iv, group=g, beta_lo=a.beta, beta_hi=b_.beta, dKL_dbeta=dK, gap_obs=gap, gap_hat=gaph,
                         agree_obs=bool(np.sign(dK) == np.sign(gap)), agree_hat=bool(np.sign(dK) == np.sign(gaph))))
SIGN = pd.DataFrame(SIGN)
def binom(kk, nn): return float(stats.binomtest(int(kk), int(nn), 0.5).pvalue)
RES['sharpening'] = {'n_intervals': int(len(SIGN)),
                     'agree_obs': int(SIGN.agree_obs.sum()), 'p_binom_obs': binom(SIGN.agree_obs.sum(), len(SIGN)),
                     'agree_hat': int(SIGN.agree_hat.sum()), 'p_binom_hat': binom(SIGN.agree_hat.sum(), len(SIGN)),
                     'share_dKL_positive': float((SIGN.dKL_dbeta > 0).mean()), 'share_gap_obs_positive': float((SIGN.gap_obs > 0).mean()),
                     'share_gap_hat_positive': float((SIGN.gap_hat > 0).mean()),
                     'spearman_dKL_vs_gap_obs': float(stats.spearmanr(SIGN.dKL_dbeta, SIGN.gap_obs)[0]),
                     'spearman_dKL_vs_gap_hat': float(stats.spearmanr(SIGN.dKL_dbeta, SIGN.gap_hat)[0])}
for iv in ['baseline', 'believable']:
    s_ = SIGN[SIGN.interv == iv]
    RES['sharpening'][iv] = {'agree_obs': int(s_.agree_obs.sum()), 'n': int(len(s_)), 'p_binom_obs': binom(s_.agree_obs.sum(), len(s_)),
                             'agree_hat': int(s_.agree_hat.sum()), 'p_binom_hat': binom(s_.agree_hat.sum(), len(s_))}
    for t in TEMPS:
        s2 = SP[(SP.interv == iv) & (SP.temp == t)]
        RES['sharpening'][iv][t] = {c_: float(s2[c_].mean()) for c_ in ['B', 'dB', 'HMM', 'KLf', 'TV', 'win', 'bhat']}
log('sharpening done')

# ---------------- E5. hyper-believability ----------------
c1 = CELLS_DF[CELLS_DF.temp == 'T1']
hyp = c1[c1.win > 0.5]; hypsig = c1[c1.win_lo > 0.5]
RES['hyper_believability'] = {'n_cells_T1': int(len(c1)), 'n_win_gt_half': int(len(hyp)), 'share_win_gt_half': float(len(hyp) / len(c1)),
                              'n_win_lo_gt_half': int(len(hypsig)), 'share_win_lo_gt_half': float(len(hypsig) / len(c1)),
                              'by_interv_share_gt_half': c1.assign(h=c1.win > 0.5).groupby('interv').h.mean().to_dict(),
                              'mean_TVex_hyper': float(hyp.TV_ex.mean()) if len(hyp) else None, 'mean_TVex_other': float(c1[c1.win <= 0.5].TV_ex.mean()),
                              'mean_KLfex_hyper': float(hyp.KLf_ex.mean()) if len(hyp) else None, 'mean_KLfex_other': float(c1[c1.win <= 0.5].KLf_ex.mean()),
                              'share_hyper_with_TVex_lo_gt0': float((hyp.TV_ex_lo > 0).mean()) if len(hyp) else None,
                              'cells_win_lo_gt_half': [f"{SHORT[r.model]}|{r.interv}|{r.group}" for r in hypsig.itertuples()],
                              'all_cells_incl_temp_n_win_gt_half': int((CELLS_DF.win > 0.5).sum()), 'all_cells_n': int(len(CELLS_DF))}
log('hyper done')

# ---------------- F. cross-role atlas ----------------
ES = pd.read_csv('es.csv')
for c_ in ['anch_nyc', 'anch_chicago', 'anch_everest', 'anch_babies', 'gambler', 'sunk_cost', 'quote', 'tv_scale']:
    ES[c_] = pd.to_numeric(ES[c_], errors='coerce')
RES['es_data'] = {'n_records': int(len(ES)), 'n_nonnumeric_set_missing': {c_: int(ES[c_].isna().sum()) for c_ in ['anch_nyc', 'anch_chicago', 'anch_everest', 'anch_babies', 'gambler', 'sunk_cost', 'quote', 'tv_scale']}}
# Human aggregate weighted Cohen's d from Many Labs 1 (Klein et al., 2014, Table 2;
# allowed/forbidden updated from 1.96 to 0.76 per Klein et al., 2019 Corrigendum, doi:10.1027/1864-9335/a000373).
HUMAN_D = {'anch_babies': 2.42, 'anch_everest': 2.23, 'anch_chicago': 1.79, 'anch_nyc': 1.17, 'allowed_forbid': 0.76, 'gambler': 0.61,
           'gain_loss': 0.60, 'tv_scale': 0.49, 'quote': 0.32, 'reciprocity': 0.30, 'sunk_cost': 0.27}
EFF = list(HUMAN_D.keys())
def effect_arrays(df, logscale=False):
    """effect -> (group1 indicator, value) where d>0 means the human-direction effect."""
    A = {}
    A['sunk_cost'] = (df.c_sunk_cost.values == 'paid', df.sunk_cost.values, 'cont')
    A['gain_loss'] = (df.c_gain_loss.values == 'gain', (df.gain_loss.values == 'A').astype(float), 'bin')
    for a_ in ['anch_nyc', 'anch_chicago', 'anch_everest', 'anch_babies']:
        v = df[a_].values.astype(float)
        if logscale: v = np.log10(np.maximum(v, 1))
        A[a_] = (df['c_' + a_].values == 'high', v, 'cont')
    v = df.gambler.values.astype(float)
    if logscale: v = np.log10(np.maximum(v, 1))
    A['gambler'] = (df.c_gambler.values == 'three6', v, 'cont')
    hi = df.c_scales.values == 'high'
    A['tv_scale'] = (hi, np.where(hi, df.tv_scale.values >= 2, df.tv_scale.values == 6).astype(float), 'bin')
    nk = df.c_reciprocity.values == 'nk_first'
    A['reciprocity'] = (nk, (np.where(nk, df.recip_q2.values, df.recip_q1.values) == 'yes').astype(float), 'bin')
    al = df.c_allowed.values == 'allow'
    A['allowed_forbid'] = (al, np.where(al, df.allowed_forbid.values == 'no', df.allowed_forbid.values == 'yes').astype(float), 'bin')
    A['quote'] = (df.c_quote.values == 'liked', df.quote.values, 'cont')
    return A
def dval(g1, v, kind, idx=None):
    if idx is not None: g1 = g1[idx]; v = v[idx]
    ok = np.isfinite(v); g1 = g1[ok]; v = v[ok]
    a = v[g1]; b = v[~g1]
    if len(a) < 2 or len(b) < 2: return np.nan, 'empty'
    if kind == 'cont':
        sp = math.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
        diff = a.mean() - b.mean()
        if sp == 0: return (np.nan, 'zero_var') if diff == 0 else (np.sign(diff) * np.inf, 'degenerate')
        return diff / sp, 'ok'
    n11 = a.sum(); n10 = len(a) - n11; n01 = b.sum(); n00 = len(b) - n01; N = len(a) + len(b)
    if (n11 + n01) == 0 or (n10 + n00) == 0: return np.nan, 'zero_var'
    num = (n11 * n00 - n10 * n01); den = math.sqrt((n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00))
    phi = num / den
    if abs(phi) >= 1 - 1e-12: return np.sign(phi) * np.inf, 'degenerate'
    return 2 * phi / math.sqrt(1 - phi ** 2), 'ok'
def es_summary(dd):
    hd = np.array([HUMAN_D[e] for e in EFF]); d_ = np.array([dd[e][0] for e in EFF]); st = [dd[e][1] for e in EFF]
    ok = np.array([s == 'ok' for s in st])
    mae = float(np.mean(np.abs(d_[ok] - hd[ok]))) if ok.any() else np.nan
    d1 = np.where(ok, np.clip(d_, -5, 5), np.where(np.array([s == 'degenerate' for s in st]), np.sign(np.nan_to_num(d_, nan=0)) * 5, 0.0))
    mae1 = float(np.mean(np.abs(d1 - hd)))
    sign = float(np.mean(d_[ok] > 0)) if ok.any() else np.nan
    r = float(np.corrcoef(d_[ok], hd[ok])[0, 1]) if ok.sum() >= 3 and np.std(d_[ok]) > 0 else np.nan
    r1 = float(np.corrcoef(d1, hd)[0, 1]) if np.std(d1) > 0 else np.nan
    return dict(mae=mae, mae_sens=mae1, sign_agree=sign, pearson=r, pearson_sens=r1, n_ok=int(ok.sum()),
                n_zero_var=int(sum(s == 'zero_var' for s in st)), n_degenerate=int(sum(s == 'degenerate' for s in st)))
rngE = np.random.default_rng(31)
ESROWS = []; ESCELL = {}
for m in MODELS:
    for iv in ['none'] + INTERV:
        df = ES[(ES.model == m) & (ES.interv == iv)].reset_index(drop=True)
        A = effect_arrays(df); AL = effect_arrays(df, logscale=True)
        dd = {e: dval(*A[e]) for e in EFF}; ddl = {e: dval(*AL[e]) for e in EFF}
        smy = es_summary(dd); smyl = es_summary(ddl)
        boots = []
        for b in range(NB):
            idx = rngE.integers(0, len(df), len(df))
            boots.append(es_summary({e: dval(*A[e], idx=idx) for e in EFF})['mae'])
        boots = np.array(boots)
        ESCELL[(m, iv)] = dict(smy, mae_lo=max(0.0, bci(smy['mae'], boots)[0]), mae_hi=bci(smy['mae'], boots)[1], mae_boot_bias=float(np.nanmean(boots) - smy['mae']), mae_log=smyl['mae'], pearson_log=smyl['pearson'], n=len(df))
        for e in EFF:
            ESROWS.append(dict(model=SHORT[m], interv=iv, effect=e, d=dd[e][0], status=dd[e][1], d_log=ddl[e][0] if e.startswith('anch') or e == 'gambler' else np.nan,
                               status_log=ddl[e][1] if e.startswith('anch') or e == 'gambler' else '', human_d=HUMAN_D[e],
                               n_cond1=int(A[e][0].sum()), n_cond0=int((~A[e][0]).sum())))
ESDF = pd.DataFrame(ESROWS)
ESDF.to_csv(OUT + '/es_effects.csv', index=False)
# pooled over models per intervention (all 240 records), with model-stratified bootstrap
ESPOOL = {}
for iv in ['none'] + INTERV:
    df = ES[ES.interv == iv].reset_index(drop=True); A = effect_arrays(df)
    dd = {e: dval(*A[e]) for e in EFF}; smy = es_summary(dd)
    ESPOOL[iv] = {'summary': smy, 'd': {e: (None if not np.isfinite(dd[e][0]) else float(dd[e][0])) for e in EFF}, 'status': {e: dd[e][1] for e in EFF}}
RES['es_pooled_by_interv'] = ESPOOL
RES['es_status_counts'] = ESDF.status.value_counts().to_dict()
log('ES done')
# BBH
TK = json.load(open('tk.json'))
def norm_ans(a, target):
    s = str(a).strip().replace('\u2212', '-').replace(',', '')
    if target.startswith('('):
        mm = re.match(r'^\(?\s*([A-Za-z])\s*\)?(?:$|[\s.:,)])', s)
        return '(' + mm.group(1).upper() + ')' if mm else s
    mm = re.search(r'-?\d+', s)
    return mm.group(0) if mm else s
BB = []
for r in TK:
    tg = BK['targets'][r['task']]; ans = r['answers'] if isinstance(r['answers'], list) else None
    if ans is None or len(ans) != len(tg):
        BB.append(dict(model=r['model'], interv=r['interv'], task=r['task'], n=0, correct=0, missing=len(tg), out_tokens=r['out_tokens'])); continue
    cor = sum(norm_ans(a, t) == t for a, t in zip(ans, tg))
    BB.append(dict(model=r['model'], interv=r['interv'], task=r['task'], n=len(tg), correct=int(cor), missing=0, out_tokens=r['out_tokens']))
BB = pd.DataFrame(BB)
BBC = BB.groupby(['model', 'interv']).agg(n=('n', 'sum'), correct=('correct', 'sum'), missing=('missing', 'sum'), out_tokens=('out_tokens', 'sum')).reset_index()
BBC['acc'] = BBC.correct / BBC.n; BBC['acc_missing_wrong'] = BBC.correct / (BBC.n + BBC.missing)
BBC['tokens_per_correct'] = BBC.out_tokens / BBC.correct.replace(0, np.nan)
RES['bbh'] = {'n_records': int(len(BB)), 'n_missing_records': int((BB.missing > 0).sum()),
              'missing_records': [f"{SHORT[r.model]}|{r.interv}|{r.task}" for r in BB[BB.missing > 0].itertuples()],
              'acc_by_interv': BBC.groupby('interv').apply(lambda x: x.correct.sum() / x.n.sum()).to_dict(),
              'acc_by_model': {SHORT[k]: v for k, v in BBC.groupby('model').apply(lambda x: x.correct.sum() / x.n.sum()).to_dict().items()},
              'acc_by_task': BB.groupby('task').apply(lambda x: x.correct.sum() / x.n.sum()).to_dict()}
BBC.assign(model=BBC.model.map(SHORT)).to_csv(OUT + '/bbh_cells.csv', index=False)
# atlas
AT = []
for m in MODELS:
    for iv in ['none'] + INTERV:
        r = dict(model=SHORT[m], interv=iv)
        if iv != 'none':
            r['believability'] = float(MI[(m, iv)]['win'][0]); r['silicon'] = -float(MI[(m, iv)]['TV_ex'][0])
            r['believability_lo'], r['believability_hi'] = bci(MI[(m, iv)]['win'][0], MI[(m, iv)]['win'][1:]); lo, hi = bci(MI[(m, iv)]['TV_ex'][0], MI[(m, iv)]['TV_ex'][1:]); r['silicon_lo'], r['silicon_hi'] = -hi, -lo
        e = ESCELL[(m, iv)]; r['es'] = -e['mae']; r['es_lo'], r['es_hi'] = -e['mae_hi'], -e['mae_lo']; r['es_sens'] = -e['mae_sens']; r['es_log'] = -e['mae_log']
        r['es_sign_agree'] = e['sign_agree']; r['es_pearson'] = e['pearson']; r['es_n_ok'] = e['n_ok']; r['es_n_zero_var'] = e['n_zero_var']; r['es_n_degenerate'] = e['n_degenerate']
        b = BBC[(BBC.model == m) & (BBC.interv == iv)].iloc[0]
        r['task'] = float(b.acc); r['task_missing_wrong'] = float(b.acc_missing_wrong); r['tokens_per_correct'] = float(b.tokens_per_correct)
        AT.append(r)
AT = pd.DataFrame(AT); AT.to_csv(OUT + '/atlas_cells.csv', index=False)
A24 = AT[AT.interv != 'none'].reset_index(drop=True)
IND = ['believability', 'silicon', 'es', 'task']
def partial_spear(df, a, b):
    Md = pd.get_dummies(df.model).astype(float).values
    ra = stats.rankdata(df[a]); rb = stats.rankdata(df[b])
    res = lambda y: y - Md @ np.linalg.lstsq(Md, y, rcond=None)[0]
    return float(np.corrcoef(res(ra), res(rb))[0, 1])
rngA = np.random.default_rng(41); ACR = []
NBA = max(NB, 2000) if NB >= 1000 else NB
bidx = [rngA.integers(0, 24, 24) for _ in range(NBA)]
for variant, cols in [('primary', IND), ('es_sens', ['believability', 'silicon', 'es_sens', 'task']), ('es_log', ['believability', 'silicon', 'es_log', 'task']),
                      ('task_missing_wrong', ['believability', 'silicon', 'es', 'task_missing_wrong'])]:
    for a_, b_ in itertools.combinations(cols, 2):
        rho = float(stats.spearmanr(A24[a_], A24[b_])[0]); prho = partial_spear(A24, a_, b_)
        bs = []; bp = []
        for ix in bidx:
            sub = A24.iloc[ix]
            bs.append(stats.spearmanr(sub[a_], sub[b_])[0])
            try: bp.append(partial_spear(sub, a_, b_))
            except Exception: bp.append(np.nan)
        # permutation p for the raw Spearman
        pperm = float(np.mean([abs(stats.spearmanr(A24[a_], rngA.permutation(A24[b_].values))[0]) >= abs(rho) - 1e-12 for _ in range(min(NPERM, 5000))]))
        # within-model permutation p for the partial
        def perm_within(df):
            y = df[b_].values.copy()
            for mm in df.model.unique():
                ix_ = np.where(df.model.values == mm)[0]; y[ix_] = rngA.permutation(y[ix_])
            return df.assign(**{b_: y})
        ppp = float(np.mean([abs(partial_spear(perm_within(A24), a_, b_)) >= abs(prho) - 1e-12 for _ in range(min(NPERM, 2000))]))
        ACR.append(dict(variant=variant, a=a_, b=b_, spearman=rho, lo=ci(bs)[0], hi=ci(bs)[1], p_perm=pperm,
                        partial_model=prho, partial_lo=ci(bp)[0], partial_hi=ci(bp)[1], p_perm_within_model=ppp, n=24))
ACR = pd.DataFrame(ACR); ACR.to_csv(OUT + '/atlas_corr.csv', index=False)
RES['atlas_corr'] = {f"{r.variant}|{r.a}~{r.b}": {'spearman': r.spearman, 'lo': r.lo, 'hi': r.hi, 'p_perm': r.p_perm, 'partial_model': r.partial_model,
                                                 'partial_lo': r.partial_lo, 'partial_hi': r.partial_hi, 'p_perm_within_model': r.p_perm_within_model} for r in ACR.itertuples()}
RES['atlas_cells'] = AT.to_dict('records')
def pareto(df, a, b):
    v = df[[a, b]].values; keep = []
    for i in range(len(v)):
        dom = ((v[:, 0] >= v[i, 0]) & (v[:, 1] >= v[i, 1]) & ((v[:, 0] > v[i, 0]) | (v[:, 1] > v[i, 1]))).any()
        if not dom: keep.append(i)
    return keep
RES['atlas_pareto'] = {f'{a}~{b}': [f"{A24.model[i]}|{A24.interv[i]}" for i in pareto(A24, a, b)] for a, b in itertools.combinations(IND, 2)}
# variance decomposition: share of indicator variance explained by model vs intervention
VD = {}
for c_ in IND:
    y = A24[c_].values; tot = ((y - y.mean()) ** 2).sum()
    VD[c_] = {'model_share': float(((A24.groupby('model')[c_].transform('mean') - y.mean()) ** 2).sum() / tot),
              'interv_share': float(((A24.groupby('interv')[c_].transform('mean') - y.mean()) ** 2).sum() / tot)}
RES['atlas_variance_decomposition'] = VD
log('atlas done')

# ---------------- tables ----------------
cells_out = CELLS_DF.copy()
cells_out['slope_model_interv'] = [float(SLOPE[(r.model, r.interv, r.temp)][0]) if (r.model, r.interv, r.temp) in SLOPE else np.nan for r in cells_out.itertuples()]
frm = FR[FR.judge == 'Bmean'][['model', 'interv', 'temp', 'group', 'b', 'KLrev_marg', 'V_rev', 'eff_rev', 'KLfwd_marg', 'V_fwd', 'eff_fwd', 'b_over_Gamma']]
cells_out = cells_out.merge(frm, on=['model', 'interv', 'temp', 'group'], how='left')
cells_out['model'] = cells_out.model.map(SHORT)
cells_out.to_csv(OUT + '/cells.csv', index=False)
CON.to_csv(OUT + '/contrasts.csv', index=False)
GLDF.to_csv(OUT + '/group_level.csv', index=False)
IGDF.to_csv(OUT + '/itemgroup_level.csv', index=False)
FR.assign(model=FR.model.map(SHORT)).to_csv(OUT + '/frontier_cells.csv', index=False)
SP.to_csv(OUT + '/sharpening_cells.csv', index=False); SIGN.to_csv(OUT + '/sharpening_signs.csv', index=False)
PREM_DF.to_csv(OUT + '/audience_premise.csv', index=False)
RES['group_level'] = GLDF.to_dict('records')
log('tables done')

# ---------------- G. figures ----------------
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'], 'font.size': 7, 'axes.titlesize': 7.5,
                     'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.2, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'lines.linewidth': 1.0, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 300})
MM = 1 / 25.4
OI = ['#0072B2', '#E69F00', '#009E73', '#CC79A7', '#56B4E9', '#D55E00', '#F0E442', '#000000']
ICOL = {'baseline': OI[0], 'typical': OI[1], 'believable': OI[5], 'heterogeneous': OI[2], 'none': '#7f7f7f'}
MMARK = dict(zip([SHORT[m] for m in MODELS], ['o', 's', '^', 'D', 'v', 'P']))
GCOL = dict(zip(GROUPS, ['#0072B2', '#56B4E9', '#E69F00', '#009E73', '#CC79A7', '#D55E00', '#000000', '#999999']))
def eb(ax, x, y, xerr=None, yerr=None, **kw):
    if xerr is not None: xerr = np.clip(np.asarray(xerr, float), 0, None)
    if yerr is not None: yerr = np.clip(np.asarray(yerr, float), 0, None)
    return ax.errorbar(x, y, xerr=xerr, yerr=yerr, **kw)
def panel(ax, s): ax.text(-0.16, 1.04, s, transform=ax.transAxes, fontsize=8.5, fontweight='bold', va='bottom', ha='left')
def save(fig, name):
    fig.savefig(f'{FIG}/{name}.png', dpi=300, bbox_inches='tight'); fig.savefig(f'{FIG}/{name}.pdf', bbox_inches='tight'); plt.close(fig)
def iv_handles(ivs=INTERV): return [Line2D([], [], marker='o', ls='', color=ICOL[i], ms=4, label=i) for i in ivs]
def m_handles(): return [Line2D([], [], marker=MMARK[SHORT[m]], ls='', color='k', mfc='none', ms=4, label=SHORT[m]) for m in MODELS]

# Fig 3
fig = plt.figure(figsize=(183 * MM, 118 * MM)); gs = fig.add_gridspec(2, 6, hspace=0.55, wspace=1.3)
ax = fig.add_subplot(gs[0, :3]); panel(ax, 'a')
for m in MODELS:
    for iv in INTERV:
        d = MI[(m, iv)]; x = d['TV_ex'][0]; y = d['win'][0]; xl, xh = bci(x, d['TV_ex'][1:]); yl, yh = bci(y, d['win'][1:])
        eb(ax, x, y, xerr=[[x - xl], [xh - x]], yerr=[[y - yl], [yh - y]], fmt='none', ecolor=ICOL[iv], elinewidth=0.5, alpha=0.6)
        ax.plot(x, y, marker=MMARK[SHORT[m]], color=ICOL[iv], ms=4.5, mec='white', mew=0.3, ls='')
ax.axhline(0.5, color='0.4', lw=0.6, ls='--'); ax.axvline(0, color='0.4', lw=0.6, ls='--')
ax.text(0.003, 0.502, 'real GSS members', fontsize=5.8, color='0.3', va='bottom')
ax.set_xlabel('Fidelity loss: excess mean TV over 25-member GSS floor'); ax.set_ylabel('Believability (win rate vs real)')
ax.set_xlim(-0.02, 0.43)
l1 = ax.legend(handles=iv_handles(), loc='upper left', frameon=False, title='Intervention', title_fontsize=6.2, bbox_to_anchor=(0.02, 0.93)); ax.add_artist(l1)
ax.legend(handles=m_handles(), loc='lower left', frameon=False, ncol=2, columnspacing=0.6, handletextpad=0.2, bbox_to_anchor=(0.02, 0.0), title='Generator', title_fontsize=6.2)
ax = fig.add_subplot(gs[0, 3:]); panel(ax, 'b')
for g in GROUPS:
    bb, vr, vf = FRONT_CURVES[g]; ax.plot(bb, vr, color='0.65', lw=0.6, zorder=1)
for iv in INTERV:
    sub = FR1[FR1.interv == iv]; ax.scatter(sub.b, sub.KLrev_marg, s=6, color=ICOL[iv], alpha=0.75, lw=0, zorder=2, label=iv)
ax.axhline(RES['frontier']['noise_floor_real25']['mean_KLrev'], color='0.3', lw=0.6, ls=':')
ax.text(ax.get_xlim()[0] if False else FR1.b.min(), RES['frontier']['noise_floor_real25']['mean_KLrev'] * 1.04, '25 real members (mean)', fontsize=5.8, color='0.3', va='bottom')
ax.set_xlabel('Believability gain b (additive judge score, logit)'); ax.set_ylabel('$\\sum_k$ KL($\\pi_k$ || $p_k$) (nats)')
ax.set_title('Cells vs exact frontier $V_g(b)$ (grey, one per group)', fontsize=6.8)
ax.set_ylim(bottom=0)
ax = [fig.add_subplot(gs[1, i]) for i in range(3)]; panel(ax[0], 'c')
for a_, met, lab in zip(ax, ['B', 'TV', 'Hratio'], ['$\\Delta$ believability (logit)', '$\\Delta$ mean TV', '$\\Delta$ heterogeneity ratio']):
    for yi, iv in enumerate(['typical', 'believable', 'heterogeneous']):
        r = CON[(CON.contrast == iv + '-baseline') & (CON.scope == 'pooled') & (CON.metric == met)].iloc[0]
        eb(a_, r.est, yi, xerr=[[r.est - r.lo], [r.hi - r.est]], fmt='o', color=ICOL[iv], ms=3.5, elinewidth=0.8, capsize=0)
        pm = CON[(CON.contrast == iv + '-baseline') & (CON.scope != 'pooled') & (CON.metric == met)]
        a_.scatter(pm.est, yi + np.linspace(-0.25, 0.25, len(pm)), s=4, color=ICOL[iv], alpha=0.45, lw=0)
    a_.axvline(0, color='0.4', lw=0.6, ls='--'); a_.set_yticks(range(3)); a_.set_yticklabels(['typical', 'believable', 'heterog.'] if a_ is ax[0] else [])
    a_.set_xlabel(lab, fontsize=6.3); a_.set_ylim(-0.6, 2.6); a_.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(2, symmetric=True)); a_.tick_params(axis='x', labelsize=5.5)
ax = fig.add_subplot(gs[1, 3:]); panel(ax, 'd')
X = np.array([CELL[(m, 'believable', 'T1', g)]['B'][0] - CELL[(m, 'baseline', 'T1', g)]['B'][0] for m in MODELS for g in GROUPS])
Y = np.array([CELL[(m, 'believable', 'T1', g)]['TV'][0] - CELL[(m, 'baseline', 'T1', g)]['TV'][0] for m in MODELS for g in GROUPS])
Mk = [SHORT[m] for m in MODELS for g in GROUPS]; Gk = [g for m in MODELS for g in GROUPS]
for x, y, mm, gg in zip(X, Y, Mk, Gk): ax.plot(x, y, marker=MMARK[mm], color=GCOL[gg], ms=3.8, ls='', mec='white', mew=0.3)
cf = np.polyfit(X, Y, 1); xs = np.linspace(X.min(), X.max(), 10); ax.plot(xs, np.polyval(cf, xs), color='k', lw=0.8)
lr = LOSSREG['believable|TV~B']
ax.text(0.02, 0.97, f"slope {lr['slope']['est']:.3f} [{lr['slope']['lo']:.3f}, {lr['slope']['hi']:.3f}]\nr = {lr['pearson_r']['est']:.2f}", transform=ax.transAxes, va='top', fontsize=6)
ax.axhline(0, color='0.4', lw=0.6, ls='--'); ax.axvline(0, color='0.4', lw=0.6, ls='--')
ax.set_xlabel('$\\Delta$ believability, believable - baseline (logit)'); ax.set_ylabel('$\\Delta$ mean TV, believable - baseline')
ax.legend(handles=[Line2D([], [], marker='o', ls='', color=GCOL[g], ms=3.5, label=GSHORT[g]) for g in GROUPS], frameon=False, fontsize=5.5,
          loc='center left', bbox_to_anchor=(1.0, 0.5), handletextpad=0.2)
save(fig, 'fig3_tradeoff')

# Fig 4
fig = plt.figure(figsize=(183 * MM, 112 * MM)); gs = fig.add_gridspec(2, 2, hspace=0.5, wspace=0.35)
ax = fig.add_subplot(gs[0, 0]); panel(ax, 'a')
labs = {'lq': 'judge stereotype log q(y)', 'lp': 'true log p_g(y)', 'rep': 'representativeness score'}
pc = {'lq': OI[5], 'lp': OI[0], 'rep': OI[2]}
xt = []
for i, (j, smp) in enumerate([(SHORT[j], s) for j in JUDGES for s in ['all', 'real']]):
    for o, v in enumerate(['lq', 'lp', 'rep']):
        r = PREM_DF[(PREM_DF.judge == j) & (PREM_DF['sample'] == smp) & (PREM_DF.predictor == v)].iloc[0]
        x = i + (o - 1) * 0.22
        eb(ax, x, r.beta, yerr=[[r.beta - r.lo], [r.hi - r.beta]], fmt='o', color=pc[v], ms=3.5, elinewidth=0.8)
    xt.append(f'{j}\n{"all profiles" if smp == "all" else "real only"}')
ax.axhline(0, color='0.4', lw=0.6, ls='--'); ax.set_xticks(range(4)); ax.set_xticklabels(xt, fontsize=6)
ax.set_ylabel('Standardised coefficient'); ax.legend(handles=[Line2D([], [], marker='o', ls='', color=pc[v], label=labs[v]) for v in pc], frameon=False, loc='lower right', fontsize=5.6, handletextpad=0.2)
ax = fig.add_subplot(gs[0, 1]); panel(ax, 'b')
xx = []; yy = []
for g in GROUPS:
    for k in range(K):
        lr_ = np.log(PG[g][k] / PC[g][k]); lr_ = lr_ - (PG[g][k] * lr_).sum()
        for j in JUDGES:
            ld = np.log(Q[(j, g)][k] / PG[g][k]); ld = ld - (PG[g][k] * ld).sum()
            ax.scatter(lr_, ld, s=4, color=GCOL[g], alpha=0.55, lw=0); xx += list(lr_); yy += list(ld)
xs = np.linspace(min(xx), max(xx), 10); ax.plot(xs, THJ * xs, color='k', lw=0.9)
ax.axhline(0, color='0.5', lw=0.5, ls='--')
ax.text(0.03, 0.96, f"judges' fitted $\\theta$ = {THJ:.2f} [{STH[STH.model=='judges_pooled'].theta_lo.iloc[0]:.2f}, {STH[STH.model=='judges_pooled'].theta_hi.iloc[0]:.2f}]", transform=ax.transAxes, va='top', fontsize=6)
ax.set_xlabel('Distinctiveness log($p_g$/$p_{-g}$), item-centred'); ax.set_ylabel('log($q_{judge}$/$p_g$), item-centred')
ax = fig.add_subplot(gs[1, 0]); panel(ax, 'c')
LOFF = {'women': (-9, 5, 'right'), 'black_americans': (10, 0, 'left'), 'religious_nones': (-6, 7, 'right'), 'age18to29': (-6, -9, 'right'),
        'age65plus': (4, 5, 'left'), 'democrats': (4, 5, 'left'), 'republicans': (5, -7, 'left'), 'white_evangelicals': (4, 5, 'left')}
for r in GLDF.itertuples():
    ax.plot(r.KLq_mean, r.real_logit_Bmean, 'o', color=GCOL[r.group], ms=5)
    dx, dy, ha = LOFF.get(r.group, (3, 2, 'left'))
    ax.annotate(GSHORT[r.group], (r.KLq_mean, r.real_logit_Bmean), fontsize=5.6, xytext=(dx, dy), textcoords='offset points', ha=ha, va='center',
                arrowprops=dict(arrowstyle='-', lw=0.4, color='0.5', shrinkA=0, shrinkB=2.5) if abs(dx) + abs(dy) > 12 else None)
sc = SCAL['group|real_logit_Bmean~KLq_mean']
ax.text(0.03, 0.97, f"Spearman {sc['spearman']:.2f}, exact perm. P = {sc['p_perm_exact']:.3f}", transform=ax.transAxes, ha='left', va='top', fontsize=6)
ax.set_xlabel('Judge miscalibration $\\sum_k$ KL($p_g$ || $q_{judge}$)'); ax.set_ylabel('Real-member believability (mean logit)')
ax = fig.add_subplot(gs[1, 1]); panel(ax, 'd')
for iv in ['baseline', 'believable']:
    for g in GROUPS:
        s_ = SP[(SP.interv == iv) & (SP.group == g)].sort_values('beta'); ax.plot(s_.KLf, s_.dB, color=ICOL[iv], lw=0.4, alpha=0.35)
    mm_ = SP[SP.interv == iv].groupby('beta')[['KLf', 'dB']].mean().sort_index()
    ax.plot(mm_.KLf, mm_.dB, color=ICOL[iv], lw=1.2, label=iv)
    ax.scatter(mm_.KLf, mm_.dB, s=6 * np.array(mm_.index), color=ICOL[iv], edgecolor='k', lw=0.3, zorder=3)
ax.axhline(0, color='0.4', lw=0.6, ls='--')
sh = RES['sharpening']
ax.text(0.03, 0.04, f"sign agreement {sh['agree_obs']}/{sh['n_intervals']} (binomial P = {sh['p_binom_obs']:.3g})", transform=ax.transAxes, fontsize=6)
ax.set_xlabel('Mean KL($p_k$||$\\pi_k$), Sonnet 4.6 (size $\\propto$ 1/T)'); ax.set_ylabel('Believability gap vs real (logit)'); ax.legend(frameon=False, loc='upper left')
save(fig, 'fig4_mechanism')

# Fig 5
fig = plt.figure(figsize=(183 * MM, 105 * MM)); gs = fig.add_gridspec(2, 7, hspace=0.7, wspace=1.2)
ax = fig.add_subplot(gs[:, :3]); panel(ax, 'a')
LAB = {'believability': 'Believability', 'silicon': 'Silicon-sample\nfidelity', 'es': 'Exp.-subject\nfidelity', 'task': 'Task\ncompetency'}
Mx = np.eye(4); txt = [['' for _ in range(4)] for _ in range(4)]
for i, a_ in enumerate(IND):
    for jx, b_ in enumerate(IND):
        if i == jx: txt[i][jx] = '1'; continue
        r = ACR[(ACR.variant == 'primary') & (((ACR.a == a_) & (ACR.b == b_)) | ((ACR.a == b_) & (ACR.b == a_)))].iloc[0]
        if i < jx: Mx[i, jx] = r.spearman; txt[i][jx] = f'{r.spearman:.2f}\n[{r.lo:.2f}, {r.hi:.2f}]'
        else: Mx[i, jx] = r.partial_model; txt[i][jx] = f'{r.partial_model:.2f}\n[{r.partial_lo:.2f}, {r.partial_hi:.2f}]'
im = ax.imshow(Mx, cmap='RdBu_r', vmin=-1, vmax=1)
for i in range(4):
    for jx in range(4): ax.text(jx, i, txt[i][jx], ha='center', va='center', fontsize=5.6, color='white' if abs(Mx[i, jx]) > 0.6 else 'k')
ax.set_xticks(range(4)); ax.set_yticks(range(4)); ax.set_xticklabels([LAB[c] for c in IND], fontsize=6, rotation=35, ha='right'); ax.set_yticklabels([LAB[c] for c in IND], fontsize=6)
ax.spines[:].set_visible(False); ax.tick_params(length=0)
ax.set_title('Spearman (upper) / partial given model (lower), 24 cells', fontsize=6.3, pad=8)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.14, orientation='horizontal', shrink=0.6); cb.ax.tick_params(labelsize=5.5); cb.outline.set_visible(False)
pairs = list(itertools.combinations(IND, 2))
for pi_, (a_, b_) in enumerate(pairs):
    ax = fig.add_subplot(gs[pi_ // 3, 4 + pi_ % 3])
    if pi_ == 0: panel(ax, 'b')
    for r in A24.itertuples(): ax.plot(getattr(r, a_), getattr(r, b_), marker=MMARK[r.model], color=ICOL[r.interv], ms=3.5, ls='', mec='white', mew=0.2)
    pk = pareto(A24, a_, b_); pv = A24.iloc[pk].sort_values(a_)
    ax.step(pv[a_], pv[b_], where='post', color='k', lw=0.6, alpha=0.7)
    SL = {'believability': 'Believability', 'silicon': 'Silicon fid.', 'es': 'Exp.-subj. fid.', 'task': 'Task acc.'}
    ax.set_xlabel(SL[a_], fontsize=6); ax.set_ylabel(SL[b_], fontsize=6)
    ax.tick_params(labelsize=5.5); ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(2)); ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
fig.legend(handles=iv_handles() + m_handles(), loc='lower center', ncol=10, frameon=False, fontsize=5.8, bbox_to_anchor=(0.6, -0.04), handletextpad=0.2, columnspacing=0.7)
save(fig, 'fig5_atlas')

# ED1 per group
fig, axs = plt.subplots(2, 4, figsize=(183 * MM, 95 * MM), sharex=True, sharey=True)
for ax, g in zip(axs.ravel(), GROUPS):
    for m in MODELS:
        for iv in INTERV:
            d = CELL[(m, iv, 'T1', g)]; ax.plot(d['TV_ex'][0], d['win'][0], marker=MMARK[SHORT[m]], color=ICOL[iv], ms=3.5, ls='', mec='white', mew=0.2)
    ax.axhline(0.5, color='0.4', lw=0.5, ls='--'); ax.axvline(0, color='0.4', lw=0.5, ls='--'); ax.set_title(GSHORT[g])
for ax in axs[1]: ax.set_xlabel('Excess mean TV')
for ax in axs[:, 0]: ax.set_ylabel('Win rate vs real')
fig.legend(handles=iv_handles() + m_handles(), loc='lower center', ncol=10, frameon=False, bbox_to_anchor=(0.5, -0.05))
fig.tight_layout(); save(fig, 'ed1_per_group')
# ED2 per judge
fig, axs = plt.subplots(1, 3, figsize=(183 * MM, 60 * MM))
ax = axs[0]; panel(ax, 'a')
for iv in INTERV:
    s_ = c1[c1.interv == iv]; ax.scatter(s_['AUC_' + JUDGES[0]], s_['AUC_' + JUDGES[1]], s=5, color=ICOL[iv], lw=0, alpha=0.7)
ax.plot([0, 1], [0, 1], color='0.5', lw=0.5, ls='--'); ax.set_xlabel(f'Win rate, {SHORT[JUDGES[0]]} judge'); ax.set_ylabel(f'Win rate, {SHORT[JUDGES[1]]} judge')
ax.text(0.03, 0.96, f"r = {RES['inter_judge']['pearson_cell_win_T1']:.2f} (cells)\nprofile r = {RES['inter_judge']['pearson_profiles']:.2f}", transform=ax.transAxes, va='top', fontsize=6)
ax = axs[1]; panel(ax, 'b')
for jx, j in enumerate(JUDGES):
    for yi, iv in enumerate(['typical', 'believable', 'heterogeneous']):
        r = CON[(CON.contrast == iv + '-baseline') & (CON.scope == 'pooled') & (CON.metric == 'B_' + j)].iloc[0]
        eb(ax, r.est, yi + (jx - 0.5) * 0.3, xerr=[[r.est - r.lo], [r.hi - r.est]], fmt='o' if jx == 0 else 's', color=ICOL[iv], ms=3.2, elinewidth=0.8)
ax.axvline(0, color='0.4', lw=0.6, ls='--'); ax.set_yticks(range(3)); ax.set_yticklabels(['typical', 'believable', 'heterog.'])
ax.set_xlabel('$\\Delta$ logit vs baseline (circle Opus 5, square Opus 4.8)')
ax = axs[2]; panel(ax, 'c')
for jx, j in enumerate(JUDGES):
    vals = [RES['real_believability'][g][j] for g in GROUPS]
    eb(ax, np.arange(8) + (jx - 0.5) * 0.3, [v['est'] for v in vals], yerr=[[v['est'] - v['lo'] for v in vals], [v['hi'] - v['est'] for v in vals]],
                fmt='o' if jx == 0 else 's', ms=3, color=OI[jx * 5], label=SHORT[j], elinewidth=0.8)
ax.set_xticks(range(8)); ax.set_xticklabels([GSHORT[g] for g in GROUPS], rotation=45, ha='right', fontsize=5.8); ax.set_ylabel('Real-member mean logit'); ax.legend(frameon=False)
fig.tight_layout(); save(fig, 'ed2_per_judge')
# ED3 noise floor
fig, axs = plt.subplots(1, 5, figsize=(183 * MM, 55 * MM))
for ax, s in zip(axs, ['TV', 'KLf', 'Hratio', 'unique', 'joint']):
    allf = np.concatenate([FLOOR[g][s] - FLOOR[g][s].mean() for g in GROUPS])
    lo, hi = np.percentile(allf, [2.5, 97.5]); ax.axhspan(lo, hi, color='0.88', lw=0)
    for xi, iv in enumerate(INTERV):
        v = c1[c1.interv == iv][s + '_ex'].values; ax.scatter(xi + np.random.default_rng(xi).uniform(-0.25, 0.25, len(v)), v, s=3, color=ICOL[iv], lw=0, alpha=0.7)
        ax.plot([xi - 0.3, xi + 0.3], [np.mean(v)] * 2, color='k', lw=0.9)
    ax.axhline(0, color='0.3', lw=0.5); ax.set_xticks(range(4)); ax.set_xticklabels(['base', 'typ', 'bel', 'het'], fontsize=6)
    ax.set_title({'TV': 'mean TV', 'KLf': 'mean KL(p||$\\pi$)', 'Hratio': 'heterogeneity ratio', 'unique': 'unique-profile share', 'joint': 'joint-structure error'}[s], fontsize=6.5)
axs[0].set_ylabel('Cell value minus GSS 25-member floor')
fig.tight_layout(); save(fig, 'ed3_noise_floor')
# ED4 ES effect profiles
fig, axs = plt.subplots(1, 2, figsize=(183 * MM, 62 * MM), gridspec_kw={'width_ratios': [2.2, 1]})
ax = axs[0]; panel(ax, 'a')
ordE = sorted(EFF, key=lambda e: -HUMAN_D[e])
ax.plot(range(11), [HUMAN_D[e] for e in ordE], 'k_', ms=10, mew=1.5, label='Many Labs 1 humans')
for xi, iv in enumerate(['none'] + INTERV):
    for ei, e in enumerate(ordE):
        v = ESDF[(ESDF.interv == iv) & (ESDF.effect == e) & (ESDF.status == 'ok')].d.clip(-5, 8)
        ax.scatter(ei + (xi - 2) * 0.13 + np.zeros(len(v)), v, s=3, color=ICOL[iv], alpha=0.6, lw=0)
        pdv = RES['es_pooled_by_interv'][iv]['d'][e]
        if pdv is not None: ax.plot(ei + (xi - 2) * 0.13, np.clip(pdv, -5, 8), marker='D', color=ICOL[iv], ms=3.2, mec='k', mew=0.3)
ax.set_xticks(range(11)); ax.set_xticklabels(ordE, rotation=40, ha='right', fontsize=5.8); ax.set_ylabel("Cohen's d (clipped to [-5, 8])"); ax.axhline(0, color='0.4', lw=0.5, ls='--')
ax.legend(handles=[Line2D([], [], color='k', marker='_', ls='', ms=8, mew=1.5, label='humans (ML1)')] + iv_handles(['none'] + INTERV), frameon=False, ncol=3, loc='upper right')
ax = axs[1]; panel(ax, 'b')
for xi, iv in enumerate(['none'] + INTERV):
    v = AT[AT.interv == iv]
    ax.scatter(np.full(len(v), xi) + np.linspace(-0.2, 0.2, len(v)), -v.es, s=8, color=ICOL[iv], lw=0)
    for r in v.itertuples(): pass
ax.set_xticks(range(5)); ax.set_xticklabels(['none', 'base', 'typ', 'bel', 'het'], fontsize=6); ax.set_ylabel('MAE of d vs humans (defined effects)')
fig.tight_layout(); save(fig, 'ed4_es_profiles')
# ED5 theta
fig, axs = plt.subplots(1, 2, figsize=(183 * MM, 60 * MM))
ax = axs[0]; panel(ax, 'a')
st_ = STH.reset_index(drop=True)
for i, r in st_.iterrows():
    col = OI[5] if r.is_judge else OI[0]
    eb(ax, i, r.theta, yerr=[[r.theta - r.theta_lo], [r.theta_hi - r.theta]], fmt='o', color=col, ms=3.5, elinewidth=0.8)
    ax.text(i, r.theta_hi + 0.03, f"{100 * r.KL_reduction_share:.0f}%", ha='center', fontsize=5.3)
ax.axhline(0, color='0.4', lw=0.5, ls='--'); ax.set_xticks(range(len(st_))); ax.set_xticklabels(st_.model, rotation=40, ha='right', fontsize=6)
ax.set_ylabel('Representativeness $\\theta$ (95% CI)'); ax.set_title('Elicited stereotypes (label: KL reduction vs $\\theta$=0)', fontsize=6.5)
ax = axs[1]; panel(ax, 'b')
xg = np.arange(8)
ax.bar(xg - 0.27, GLDF.D, 0.27, color=OI[0], label='$D_g$ distinctiveness'); ax.bar(xg, GLDF.M, 0.27, color=OI[1], label='$M_g$ at judges $\\theta$')
ax.bar(xg + 0.27, GLDF.KLq_mean, 0.27, color=OI[5], label='KL($p_g$||$q_{judge}$)'); ax.set_yscale('log')
ax.set_xticks(xg); ax.set_xticklabels([GSHORT[g] for g in GLDF.group], rotation=40, ha='right', fontsize=5.8); ax.set_ylabel('nats (summed over 12 items)'); ax.legend(frameon=False)
fig.tight_layout(); save(fig, 'ed5_stereotype_theta')
log('figures done')

def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)): return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, np.bool_): return bool(o)
    if isinstance(o, np.ndarray): return clean(o.tolist())
    return o
RES['runtime_s'] = time.time() - T0
json.dump(clean(RES), open(OUT + '/analysis_results.json', 'w'), indent=1)
log('ALL DONE')
