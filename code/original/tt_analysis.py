#!/usr/bin/env python3
"""Study 1: the human audience in the public Jones & Bergen three-party Turing test.

Runs on the H20 server (plain python3 3.11; numpy, scipy, pandas, scikit-learn,
statsmodels, matplotlib).  Inputs: the OSF jk7bw tables (main 5-minute study in
<TTDIR>/data, 15-minute replication in <TTDIR>/15_mins) and, if present, the
LLM-judge JSONL produced by the orchestration step (tt_llmjudge_raw.jsonl).
Outputs go to ./out.

Sections: (a) witness style features, (b) revealed believability score by
conditional logit, (c) believability versus fidelity per witness type,
(d) human-witness penalty, (e) interrogator reasons, (f) out-of-sample
replication on the 15-minute study, (g) machine-audience calibration.
"""
import os, sys, re, json, math, time
for _v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_v] = '1'
import numpy as np
import pandas as pd
from scipy import stats, optimize
from scipy.special import logsumexp
from scipy.spatial.distance import cdist
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from multiprocessing import Pool

TT = os.environ.get('TTDIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data', 'turing_test_osf'))
OUT = 'out'
os.makedirs(OUT, exist_ok=True)
SEED = 20261018
B = int(os.environ.get('NBOOT', 1000))
NPERM = int(os.environ.get('NPERM', 200))
NPROC = int(os.environ.get('NPROC', 16))
LLM = os.environ.get('LLMJSONL', 'tt_llmjudge_raw.jsonl')
K_BINS = 10
ZCLIP = 5.0
T0 = time.time()


def log(*a):
    print(f'[{time.time()-T0:7.1f}s]', *a, flush=True)


def rd(p, **k):
    return pd.read_csv(p, low_memory=False, **k)


def tobool(s):
    return s.astype(str).str.strip().str.lower().isin(['true', '1', 't', 'yes'])


SYSMAP = {'gpt-4.5_quinn': 'GPT-4.5-PERSONA', 'gpt-4.5_minimal': 'GPT-4.5-NO-PERSONA',
          'llama-405b_quinn': 'LLAMA-PERSONA', 'llama-405b_minimal': 'LLAMA-NO-PERSONA',
          'gpt-4o_minimal': 'GPT-4o-NO-PERSONA', 'eliza': 'ELIZA'}
SYS_MAIN = ['GPT-4.5-PERSONA', 'LLAMA-PERSONA', 'GPT-4.5-NO-PERSONA', 'LLAMA-NO-PERSONA',
            'GPT-4o-NO-PERSONA', 'ELIZA']
SYS15MAP = {81: 'ELIZA', 128: 'GPT-5-PERSONA', 130: 'GPT-5-PERSONA', 129: 'LLAMA-PERSONA',
            131: 'LLAMA-PERSONA'}
SYS_15 = ['GPT-5-PERSONA', 'LLAMA-PERSONA', 'ELIZA']

# ---------------------------------------------------------------- (a) features
CONTR_OMIT = set(('dont cant wont didnt doesnt isnt arent wasnt werent couldnt wouldnt '
                  'shouldnt havent hasnt hadnt im ive youre youve youll theyre theyve thats '
                  'whats theres wheres whos aint itll wouldve couldve shouldve yall').split())
SLANG = set(('lol lmao lmfao idk tbh ngl imo imho u ur ya yea yeh yah yep yup nah naw gonna '
             'wanna gotta haha hahaha hehe heh bruh bro omg btw rn fr smh ikr idc jk ty thx '
             'pls plz k kk cuz cus coz tho lowkey highkey deadass sus nvm wbu hbu wyd ofc '
             'prob def dunno kinda sorta yk ig istg fs bc').split())
SLANG_RE = re.compile(r"^(?:(?:ha){2,}h?|(?:he){2,}|lo+l|l+m+f?a+o+|a+h+a+)$")
FP = set(['i', 'me', 'my', 'mine', 'myself', "i'm", "i've", "i'd", "i'll", 'im', 'ive'])
HEDGE = re.compile(r"\b(?:maybe|perhaps|probably|possibly|might|i think|i guess|i suppose|"
                   r"not sure|kind of|sort of|i believe)\b")
REFUSAL = re.compile(r"\b(?:as an ai|language model|i'?m an ai|i am an ai|"
                     r"i'?m (?:just )?a (?:bot|chatbot|program)|"
                     r"i (?:cannot|can'?t|won'?t) (?:help|assist|provide|share|answer|do that|comply)|"
                     r"i'?m (?:not able|unable) to|i'?m not comfortable)")
PROF = re.compile(r"\b(?:fuck\w*|shit\w*|damn\w*|bitch\w*|ass|asshole\w*|crap\w*|wtf|stfu|"
                  r"hell|dick\w*|piss\w*|bullshit|bastard\w*)\b")
EMOJI = re.compile('[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B50\u2B55]')
EMOT = re.compile(r"(?:(?<=\s)|^)(?::'\(|[:;=][-o']?[\)\(\]\[dDpP/\\|oO3*]|<3|\^_?\^|-_-|[xX][dD]\b)")
TOK = re.compile(r"[a-z0-9]+(?:'[a-z]+)*")

FEATS = ['n_msgs', 'mean_chars', 'lower_start', 'no_term_punct', 'apos_omit', 'slang_rate',
         'emoji_rate', 'question_rate', 'log_latency', 'fp_rate', 'hedge_rate', 'refusal_rate',
         'profanity_rate']
FEAT_LABEL = {'n_msgs': 'Messages (n)', 'mean_chars': 'Characters per message',
              'lower_start': 'Lowercase start', 'no_term_punct': 'No terminal punctuation',
              'apos_omit': 'Apostrophe omission', 'slang_rate': 'Slang/abbreviation',
              'emoji_rate': 'Emoji/emoticon', 'question_rate': 'Questions',
              'log_latency': 'Response latency (log)', 'fp_rate': 'First-person pronouns',
              'hedge_rate': 'Hedges', 'refusal_rate': 'Refusal/AI disclosure',
              'profanity_rate': 'Profanity'}


def norm(s):
    return s.replace('\u2019', "'").replace('\u2018', "'")


def tokenize(s):
    return TOK.findall(norm(s).lower())


def is_slang(t):
    return (t in SLANG) or bool(SLANG_RE.match(t))


def featurize(roles, ts, texts):
    out = {k: np.nan for k in FEATS + ['n_tokens', 'n_contr', 'mean_latency_s']}
    W = [i for i, r in enumerate(roles) if r == 'W']
    out['n_msgs'] = len(W)
    if not W:
        return out
    wt = [texts[i] for i in W]
    out['mean_chars'] = float(np.mean([len(s) for s in wt]))
    ls = [m.group(0).islower() for m in (re.search('[A-Za-z]', s) for s in wt) if m]
    out['lower_start'] = float(np.mean(ls)) if ls else np.nan
    ne = [s.rstrip() for s in wt if s.strip()]
    out['no_term_punct'] = float(np.mean([s[-1] not in '.!?\u2026' for s in ne])) if ne else np.nan
    toks = []
    for s in wt:
        toks += tokenize(s)
    nt = len(toks)
    out['n_tokens'] = nt
    om = sum(t in CONTR_OMIT for t in toks)
    fu = sum(("'" in t) and (t.replace("'", '') in CONTR_OMIT) for t in toks)
    out['n_contr'] = om + fu
    out['apos_omit'] = (om + 0.5) / (om + fu + 1.0)
    low = ' '.join(norm(s).lower() for s in wt)
    if nt > 0:
        out['slang_rate'] = sum(is_slang(t) for t in toks) / nt
        out['fp_rate'] = sum(t in FP for t in toks) / nt
        out['hedge_rate'] = len(HEDGE.findall(low)) / nt
        out['profanity_rate'] = len(PROF.findall(low)) / nt
    out['emoji_rate'] = sum(len(EMOJI.findall(s)) + len(EMOT.findall(s)) for s in wt) / len(W)
    out['question_rate'] = float(np.mean(['?' in s for s in wt]))
    out['refusal_rate'] = float(np.mean([bool(REFUSAL.search(norm(s).lower())) for s in wt]))
    lat = []
    for k in range(1, len(roles)):
        if roles[k] == 'W' and roles[k - 1] == 'I':
            lat.append((ts[k] - ts[k - 1]) / np.timedelta64(1, 's'))
    if lat:
        out['mean_latency_s'] = float(np.mean(lat))
        out['log_latency'] = float(np.log1p(max(out['mean_latency_s'], 0.0)))
    return out


def conv_features(msg, conv_ids):
    msg = msg[msg.conversation_id.isin(conv_ids)].copy()
    if 'hidden' in msg:
        msg = msg[~tobool(msg.hidden)]
    msg['t'] = pd.to_datetime(msg.timestamp, utc=True)
    msg = msg.sort_values(['conversation_id', 't', 'id'])
    rows = []
    for cid, mm in msg.groupby('conversation_id', sort=False):
        f = featurize(mm.sender_role.values, mm.t.values, mm.content.fillna('').astype(str).values)
        f['conv_id'] = cid
        f['n_msgs_total'] = len(mm)
        rows.append(f)
    F = pd.DataFrame(rows)
    return F


# ---------------------------------------------------------------- loading
def finish_conv(g, conv, msg, study, exlog):
    """g: games with id, interrogator_id, human_witness_id, system, verdict, confidence."""
    # exclusion: fewer than 2 messages in a conversation (mirrors the authors' Rmd)
    cc = msg.groupby('conversation_id').size().rename('n_all').reset_index()
    cv = conv[conv.game_id.isin(g.id)].merge(cc, left_on='id', right_on='conversation_id', how='left')
    exlog['games_with_empty_conversation'] = int(cv[cv.n_all.isna()].game_id.nunique())
    mn = cv.dropna(subset=['n_all']).groupby('game_id').n_all.min()
    bad = set(mn[mn < 2].index)
    exlog['excluded_lt2_messages'] = int(len(bad & set(g.id)))
    g = g[~g.id.isin(bad)].copy()
    cv = conv[conv.game_id.isin(g.id)].copy()
    cv = cv.merge(g[['id', 'human_witness_id', 'interrogator_user_id', 'system', 'verdict', 'confidence',
                     'source']].rename(columns={'id': 'game_id', 'interrogator_user_id': 'interrogator'}),
                  on='game_id')
    cv['is_human'] = cv.witness_id.astype('int64') == cv.human_witness_id.astype('int64')
    ok = cv.groupby('game_id').agg(n=('label', 'size'), nh=('is_human', 'sum'),
                                   labs=('label', lambda x: ''.join(sorted(x))))
    good = ok[(ok.n == 2) & (ok.nh == 1) & (ok.labs == 'AB')].index
    exlog['excluded_malformed'] = int(len(set(g.id) - set(good)))
    g = g[g.id.isin(good)].copy()
    cv = cv[cv.game_id.isin(good)].copy()
    cv['type'] = np.where(cv.is_human, 'Human', cv.system)
    cv['judged_human'] = cv.label == cv.verdict
    F = conv_features(msg, cv.id)
    cv = cv.merge(F, left_on='id', right_on='conv_id', how='left')
    cv['n_msgs'] = cv['n_msgs'].fillna(0)
    cv['study'] = study
    cv = cv.rename(columns={'id': 'conversation_id'}).drop(columns=['conv_id'])
    exlog['n_games_analysed'] = int(g.id.nunique())
    exlog['n_interrogators'] = int(g.interrogator_user_id.nunique())
    exlog['witness_conversations_with_no_witness_message'] = int((cv.n_msgs == 0).sum())
    return g, cv


def load_main():
    d = TT + '/data/'
    game = rd(d + 'tt_game.csv'); ver = rd(d + 'tt_verdict.csv'); itg = rd(d + 'tt_interrogator.csv')
    wit = rd(d + 'tt_witness.csv', usecols=['id', 'witness_type', 'user_id', 'ai_model_id'])
    prof = rd(d + 'tt_profile.csv'); aim = rd(d + 'tt_aimodel.csv'); conv = rd(d + 'tt_conversation.csv')
    msg = rd(d + 'tt_message_anonymized.csv')
    ex = {'game_rows': len(game)}
    game = game[~tobool(game.is_test)]
    ex['non_test_games'] = len(game)
    v = ver.sort_values('id').groupby('game_id').tail(1)[['game_id', 'verdict', 'confidence', 'is_correct', 'reason']]
    g = game.merge(v, left_on='id', right_on='game_id')
    ex['games_with_verdict'] = len(g)
    g = g.merge(itg[['id', 'user_id']].rename(columns={'id': 'interrogator_id', 'user_id': 'interrogator_user_id'}),
                on='interrogator_id')
    g = g.merge(wit[wit.witness_type == 'H'][['id']].rename(columns={'id': 'human_witness_id'}), on='human_witness_id')
    g = g.merge(wit[wit.witness_type == 'A'][['id', 'ai_model_id']].rename(columns={'id': 'ai_witness_id'}),
                on='ai_witness_id')
    g = g.merge(prof[['user_id', 'expt_aware', 'source']].rename(columns={'user_id': 'interrogator_user_id'}),
                on='interrogator_user_id')
    g = g.merge(aim[['id', 'name']].rename(columns={'id': 'ai_model_id'}), on='ai_model_id', how='left')
    g['ai_model'] = g['name'].str.replace('_sona', '', regex=False).str.replace('_prolific', '', regex=False)
    g['system'] = g.ai_model.map(SYSMAP)
    ex['games_after_joins'] = len(g)
    aware = tobool(g.expt_aware)
    ex['excluded_expt_aware_games'] = int(aware.sum())
    ex['excluded_expt_aware_interrogators'] = int(g[aware].interrogator_user_id.nunique())
    g = g[~aware].copy()
    g, cv = finish_conv(g, conv, msg, 'main', ex)
    return g, cv, ex


def load_15():
    d = TT + '/15_mins/'
    game = rd(d + 'tt_game.csv'); itg = rd(d + 'tt_interrogator.csv')
    wit = rd(d + 'tt_witness.csv', usecols=['id', 'witness_type', 'user_id', 'ai_model_id'])
    prof = rd(d + 'tt_profile.csv'); conv = rd(d + 'tt_conversation.csv')
    msg = rd(d + 'tt_message_anonymized.csv'); tr = rd(d + 'tt_transcripts.csv')
    ex = {'game_rows': len(game)}
    game = game[~tobool(game.is_test) & (game.status == 'verdict')]
    ex['non_test_games_with_verdict_status'] = len(game)
    v = tr.groupby('game_id').agg(verdict=('verdict', 'first'), confidence=('confidence', 'first'),
                                  nver=('verdict', 'nunique')).reset_index()
    ex['games_inconsistent_verdict'] = int((v.nver > 1).sum())
    v = v[v.verdict.isin(['A', 'B'])]
    g = game.merge(v, left_on='id', right_on='game_id')
    ex['games_with_verdict'] = len(g)
    g = g.merge(itg[['id', 'user_id']].rename(columns={'id': 'interrogator_id', 'user_id': 'interrogator_user_id'}),
                on='interrogator_id')
    g['human_witness_id'] = g.human_witness_id.astype('int64')
    g = g.merge(wit[wit.witness_type == 'H'][['id']].rename(columns={'id': 'human_witness_id'}), on='human_witness_id')
    g = g.merge(wit[wit.witness_type == 'A'][['id', 'ai_model_id']].rename(columns={'id': 'ai_witness_id'}),
                on='ai_witness_id')
    g = g.merge(prof[['user_id', 'expt_aware', 'source']].rename(columns={'user_id': 'interrogator_user_id'}),
                on='interrogator_user_id')
    g['system'] = g.ai_model_id.map(SYS15MAP)
    ex['games_after_joins'] = len(g)
    ex['games_unmapped_system'] = int(g.system.isna().sum())
    g = g[g.system.notna()]
    aware = tobool(g.expt_aware)
    ex['excluded_expt_aware_games'] = int(aware.sum())
    g = g[~aware].copy()
    g, cv = finish_conv(g, conv, msg, '15min', ex)
    return g, cv, ex


# ---------------------------------------------------------------- statistics helpers
def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -35, 35)))


def logit_fit(X, y, w=None, ridge=1e-8, maxit=200):
    n, p = X.shape
    w = np.ones(n) if w is None else w
    b = np.zeros(p)
    for _ in range(maxit):
        mu = sig(X @ b)
        g = X.T @ (w * (y - mu)) - ridge * b
        H = (X * (w * mu * (1 - mu))[:, None]).T @ X + ridge * np.eye(p)
        st = np.linalg.solve(H, g)
        b += st
        if np.max(np.abs(st)) < 1e-10:
            break
    return b


def sandwich(X, y, b, w, groups):
    mu = sig(X @ b)
    H = (X * (w * mu * (1 - mu))[:, None]).T @ X
    Hi = np.linalg.pinv(H)
    S = X * (w * (y - mu))[:, None]
    G = pd.DataFrame(S).groupby(np.asarray(groups)).sum().values
    nG = G.shape[0]
    meat = G.T @ G * nG / (nG - 1)
    return Hi @ meat @ Hi


def ci(a, lo=2.5, hi=97.5):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return [None, None]
    return [float(np.percentile(a, lo)), float(np.percentile(a, hi))]


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [c - h, c + h]


def kappa(a, b):
    a = np.asarray(a); b = np.asarray(b)
    po = np.mean(a == b)
    cats = np.union1d(a, b)
    pe = sum(np.mean(a == c) * np.mean(b == c) for c in cats)
    return float((po - pe) / (1 - pe)) if pe < 1 else np.nan


def energy(X, Y, Dxx=None):
    dxy = cdist(X, Y).mean()
    dxx = cdist(X, X).mean() if Dxx is None else Dxx
    dyy = cdist(Y, Y).mean()
    return 2 * dxy - dxx - dyy


def tilt_frontier(p, m, b):
    """min KL(q||p) over q on support m with E_q[m] = E_p[m] + b (exponential tilt)."""
    mu0 = float(p @ m)
    target = mu0 + b
    if abs(b) < 1e-14:
        return 0.0
    if target >= m.max() - 1e-12 or target <= m.min() + 1e-12:
        return np.inf
    lp = np.log(p)

    def mean_l(l):
        a = lp + l * m
        w = np.exp(a - logsumexp(a))
        return w @ m - target
    lo, hi = (0.0, 1.0) if b > 0 else (-1.0, 0.0)
    while mean_l(hi) < 0:
        hi *= 2
    while mean_l(lo) > 0:
        lo *= 2
    lam = optimize.brentq(mean_l, lo, hi, xtol=1e-12)
    return float(lam * target - logsumexp(lp + lam * m))


def s_bins(sh, K=K_BINS):
    edges = np.quantile(sh, np.linspace(0, 1, K + 1)[1:-1])
    idx = np.digitize(sh, edges)
    cnt = np.bincount(idx, minlength=K).astype(float)
    p = (cnt + 0.5) / (cnt.sum() + 0.5 * K)
    m = np.array([sh[idx == k].mean() if cnt[k] > 0 else np.nan for k in range(K)])
    if np.isnan(m).any():
        ok = ~np.isnan(m)
        m[~ok] = np.interp(np.where(~ok)[0], np.where(ok)[0], m[ok])
    return edges, p, m


def kl_on_s(sh, ss, K=K_BINS):
    edges, p, m = s_bins(sh, K)
    q = np.bincount(np.digitize(ss, edges), minlength=K).astype(float)
    q /= q.sum()
    nz = q > 0
    kl = float(np.sum(q[nz] * np.log(q[nz] / p[nz])))
    b = float(q @ m - p @ m)
    R = float(m.max() - m.min())
    return dict(kl=kl, b_disc=b, R=R, bound=2 * b * b / (R * R), frontier=tilt_frontier(p, m, b))


# ---------------------------------------------------------------- study arrays
class Study:
    pass


def make_study(g, cv, mu, sd, feats):
    S = Study()
    cv = cv.sort_values(['game_id', 'label']).reset_index(drop=True)
    Z = (cv[feats].values - mu) / sd
    Z = np.where(np.isnan(Z), 0.0, Z)
    Z = np.clip(Z, -ZCLIP, ZCLIP)
    S.cv = cv
    S.Z = Z
    gi = cv.groupby('game_id').indices
    games = sorted(gi)
    A = np.array([gi[k][0] for k in games]); Bv = np.array([gi[k][1] for k in games])
    assert (cv.label.values[A] == 'A').all() and (cv.label.values[Bv] == 'B').all()
    S.games = np.array(games)
    S.A, S.B = A, Bv
    hum = np.where(cv.is_human.values[A], A, Bv); ai = np.where(cv.is_human.values[A], Bv, A)
    S.hum, S.ai = hum, ai
    S.sys = cv.system.values[A]
    S.inter = cv.interrogator.values[A]
    S.y = (cv.verdict.values[A] == 'A').astype(float)
    S.humwin = cv.judged_human.values[hum].astype(bool)
    conf = cv.confidence.values[A].astype(float)
    S.conf = conf
    S.w = np.abs(conf) / 100.0
    S.ysoft = np.clip((100.0 - conf) / 200.0, 0, 1)   # negative confidence = confidence in A
    S.D = Z[A] - Z[Bv]
    S.X = np.column_stack([np.ones(len(A)), S.D])
    return S


def strat_idx(S, rng, systems):
    idx = []
    for s in systems:
        ii = np.where(S.sys == s)[0]
        idx.append(rng.choice(ii, len(ii), replace=True))
    return np.concatenate(idx)


def rep_stats(S, idx, beta, systems):
    s_conv = S.Z @ beta
    hum = S.hum[idx]
    sh = s_conv[hum]; Zh = S.Z[hum]
    r = {'win|Human': S.humwin[idx].mean(), 's|Human': sh.mean()}
    Dxx = cdist(Zh, Zh).mean()
    u = beta / np.linalg.norm(beta)
    for s in systems:
        sel = idx[S.sys[idx] == s]
        ai = S.ai[sel]
        ss = s_conv[ai]
        r[f'win|{s}'] = 1 - S.humwin[sel].mean()
        r[f's|{s}'] = ss.mean()
        r[f'ds|{s}'] = ss.mean() - sh.mean()
        d = S.Z[ai].mean(0) - Zh.mean(0)
        par = float(d @ u)
        r[f'par|{s}'] = par
        r[f'orth|{s}'] = float(np.linalg.norm(d - par * u))
        r[f'norm|{s}'] = float(np.linalg.norm(d))
        r[f'cos|{s}'] = par / max(np.linalg.norm(d), 1e-12)
        for j in range(len(d)):
            r[f'smd{j}|{s}'] = float(d[j])
        r[f'energy|{s}'] = energy(Zh, S.Z[ai], Dxx)
        k = kl_on_s(sh, ss)
        for kk, vv in k.items():
            r[f'{kk}|{s}'] = vv
    return r


_G = {}


def _boot_worker(args):
    key, seed, refit = args
    S, systems, beta0 = _G[key]
    rng = np.random.default_rng(seed)
    idx = strat_idx(S, rng, systems)
    if refit:
        bfull = logit_fit(S.X[idx], S.y[idx])
        b = bfull[1:]
    else:
        b = beta0
    r = rep_stats(S, idx, b, systems)
    if refit:
        for j in range(len(bfull)):
            r[f'beta{j}'] = bfull[j]
    return r


def _c2st_worker(args):
    key, sysname, model, perm = args
    S = _G[key][0]
    hs = S.hum
    as_ = S.ai[S.sys == sysname]
    X = np.vstack([S.Z[hs], S.Z[as_]])
    lab = np.r_[np.zeros(len(hs)), np.ones(len(as_))]
    grp = np.r_[S.inter, S.inter[S.sys == sysname]]
    if perm >= 0:
        lab = np.random.default_rng(perm).permutation(lab)
    oof = np.zeros(len(lab))
    for tr, te in GroupKFold(5).split(X, lab, grp):
        if model == 'LR':
            clf = LogisticRegression(C=1.0, max_iter=5000)
        else:
            clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=3,
                                                 min_samples_leaf=20, early_stopping=False, random_state=0)
        clf.fit(X[tr], lab[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]
    auc = roc_auc_score(lab, oof)
    if perm >= 0:
        return (key, sysname, model, perm, auc, None, None)
    return (key, sysname, model, perm, auc, oof, lab)


# ---------------------------------------------------------------- outputs
TABLE = []


def T(section, item, metric, est, lo=None, hi=None, p=None, n=None, note=''):
    TABLE.append(dict(section=section, item=item, metric=metric, estimate=est, ci_lo=lo, ci_hi=hi,
                      p_value=p, n=n, note=note))


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        o = float(o)
        return o if math.isfinite(o) else None
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def main():
    R = {'settings': dict(seed=SEED, n_boot=B, n_perm=NPERM, k_bins=K_BINS, z_clip=ZCLIP, features=FEATS,
                          cv_folds_logit=10, cv_folds_c2st=5, data_dir=TT)}
    # ---------------- load
    g, cv, ex = load_main()
    log('main loaded', ex)
    g15, cv15, ex15 = load_15()
    log('15-min loaded', ex15)
    R['exclusions'] = {'main': ex, '15min': ex15}
    R['n_games_by_system'] = {'main': g.system.value_counts().to_dict(), '15min': g15.system.value_counts().to_dict()}

    # ---------------- (a) standardisation on human witnesses (main study)
    H = cv[cv.is_human]
    mu = H[FEATS].mean().values
    sd = H[FEATS].std(ddof=1).values
    keep = sd > 1e-9
    if not keep.all():
        log('dropping zero-variance features', [f for f, k in zip(FEATS, keep) if not k])
    feats = [f for f, k in zip(FEATS, keep) if k]
    mu, sd = mu[keep], sd[keep]
    R['standardisation'] = {f: dict(mean_human=float(m_), sd_human=float(s_), missing_share_all=float(cv[f].isna().mean()),
                                   clip_share_all=float(((np.abs((cv[f] - m_) / s_)) > ZCLIP).mean()))
                            for f, m_, s_ in zip(feats, mu, sd)}
    S = make_study(g, cv, mu, sd, feats)
    S15 = make_study(g15, cv15, mu, sd, feats)
    p = len(feats)
    names = ['position_A'] + feats
    # descriptive feature means (raw) by type
    desc = {}
    for st, c in [('main', S.cv), ('15min', S15.cv)]:
        desc[st] = {t: {f: float(c[c.type == t][f].mean()) for f in feats + ['mean_latency_s', 'n_tokens']}
                    for t in c.type.unique()}
    R['feature_means_raw'] = desc

    # ---------------- (b) conditional logit
    b_full = logit_fit(S.X, S.y)
    V = sandwich(S.X, S.y, b_full, np.ones(len(S.y)), S.inter)
    se = np.sqrt(np.diag(V))
    zst = b_full / se
    coef = {}
    for j, nm in enumerate(names):
        coef[nm] = dict(beta=b_full[j], se=se[j], lo=b_full[j] - 1.96 * se[j], hi=b_full[j] + 1.96 * se[j],
                        p=2 * stats.norm.sf(abs(zst[j])), odds_ratio=math.exp(b_full[j]))
        T('b_logit', nm, 'beta', b_full[j], b_full[j] - 1.96 * se[j], b_full[j] + 1.96 * se[j],
          2 * stats.norm.sf(abs(zst[j])), len(S.y), 'cluster-robust by interrogator')
    # likelihood-ratio test vs position-only
    ll = lambda X_, b_: float(np.sum(S.y * np.log(sig(X_ @ b_)) + (1 - S.y) * np.log(1 - sig(X_ @ b_))))
    b0 = logit_fit(S.X[:, :1], S.y)
    LR = 2 * (ll(S.X, b_full) - ll(S.X[:, :1], b0))
    # McFadden pseudo R2
    r2 = 1 - ll(S.X, b_full) / ll(S.X[:, :1], b0)
    # cross-validation by interrogator
    gkf = GroupKFold(10)
    oof = np.zeros(len(S.y)); oof_w = np.zeros(len(S.y)); oof_s = np.zeros(len(S.y)); oof_0 = np.zeros(len(S.y))
    fold_of_game = np.zeros(len(S.y), int)
    betas_cv = []
    for f, (tr, te) in enumerate(gkf.split(S.X, S.y, S.inter)):
        bb = logit_fit(S.X[tr], S.y[tr]); betas_cv.append(bb)
        oof[te] = sig(S.X[te] @ bb)
        oof_w[te] = sig(S.X[te] @ logit_fit(S.X[tr], S.y[tr], S.w[tr]))
        oof_s[te] = sig(S.X[te] @ logit_fit(S.X[tr], S.ysoft[tr]))
        oof_0[te] = sig(S.X[te, :1] @ logit_fit(S.X[tr, :1], S.y[tr]))
        fold_of_game[te] = f
    # cross-fitted s per conversation
    s_cf = np.zeros(len(S.cv))
    for gi_ in range(len(S.y)):
        bb = betas_cv[fold_of_game[gi_]][1:]
        for r_ in (S.A[gi_], S.B[gi_]):
            s_cf[r_] = S.Z[r_] @ bb
    beta = b_full[1:]
    S.cv['s_full'] = S.Z @ beta
    S.cv['s_cf'] = s_cf
    rng = np.random.default_rng(SEED)

    def cv_metrics(pred, tag):
        acc = float(np.mean((pred > 0.5) == (S.y == 1)))
        auc = float(roc_auc_score(S.y, pred))
        bs_acc, bs_auc = [], []
        for _ in range(B):
            ii = rng.integers(0, len(S.y), len(S.y))
            bs_acc.append(np.mean((pred[ii] > 0.5) == (S.y[ii] == 1)))
            if 0 < S.y[ii].mean() < 1:
                bs_auc.append(roc_auc_score(S.y[ii], pred[ii]))
        T('b_cv', tag, 'accuracy', acc, *ci(bs_acc), n=len(S.y), note='10-fold CV grouped by interrogator')
        T('b_cv', tag, 'AUC', auc, *ci(bs_auc), n=len(S.y), note='10-fold CV grouped by interrogator')
        ll_ = float(np.mean(S.y * np.log(pred) + (1 - S.y) * np.log(1 - pred)))
        return dict(accuracy=acc, accuracy_ci=ci(bs_acc), auc=auc, auc_ci=ci(bs_auc), mean_loglik=ll_)

    cvres = {'features_plus_position': cv_metrics(oof, 'features_plus_position'),
             'position_only': cv_metrics(oof_0, 'position_only'),
             'confidence_weighted': cv_metrics(oof_w, 'confidence_weighted'),
             'soft_label': cv_metrics(oof_s, 'soft_label')}
    # predicting which witness is human: accuracy of interrogators themselves
    acc_int = float(S.humwin.mean())
    # robustness fits
    b_w = logit_fit(S.X, S.y, S.w); V_w = sandwich(S.X, S.y, b_w, S.w, S.inter); se_w = np.sqrt(np.diag(V_w))
    b_s = logit_fit(S.X, S.ysoft); V_s = sandwich(S.X, S.ysoft, b_s, np.ones(len(S.y)), S.inter); se_s = np.sqrt(np.diag(V_s))
    rob = {}
    for tag, bb, ss in [('confidence_weighted', b_w, se_w), ('soft_label', b_s, se_s)]:
        rob[tag] = {nm: dict(beta=bb[j], lo=bb[j] - 1.96 * ss[j], hi=bb[j] + 1.96 * ss[j],
                             p=2 * stats.norm.sf(abs(bb[j] / ss[j]))) for j, nm in enumerate(names)}
        rob[tag]['corr_with_main_beta'] = float(np.corrcoef(bb[1:], beta)[0, 1])
        for j, nm in enumerate(names):
            T('b_logit_' + tag, nm, 'beta', bb[j], bb[j] - 1.96 * ss[j], bb[j] + 1.96 * ss[j],
              2 * stats.norm.sf(abs(bb[j] / ss[j])), len(S.y))
    R['b_believability_model'] = dict(n_games=len(S.y), n_interrogators=int(len(np.unique(S.inter))),
                                      coefficients=coef, LR_chi2_vs_position=LR, LR_df=p,
                                      LR_p=float(stats.chi2.sf(LR, p)), mcfadden_r2=r2,
                                      share_verdict_A=float(S.y.mean()), interrogator_accuracy=acc_int,
                                      interrogator_accuracy_ci=wilson(int(S.humwin.sum()), len(S.humwin)),
                                      cv=cvres, robustness=rob,
                                      beta_norm=float(np.linalg.norm(beta)),
                                      sd_s_human=float(S.cv.s_full[S.cv.is_human].std()),
                                      cv_beta_corr_with_full=[float(np.corrcoef(bb[1:], beta)[0, 1]) for bb in betas_cv])
    # style-only robustness: drop the two features partly controlled by the interrogator or the
    # platform (number of witness messages; response latency, which included imposed delays for AI)
    keepc = [0] + [j + 1 for j, f in enumerate(feats) if f not in ('n_msgs', 'log_latency')]
    Xs_ = S.X[:, keepc]
    b_st = logit_fit(Xs_, S.y)
    oof_st = np.zeros(len(S.y))
    for tr, te in gkf.split(Xs_, S.y, S.inter):
        oof_st[te] = sig(Xs_[te] @ logit_fit(Xs_[tr], S.y[tr]))
    Zst = S.Z[:, [j - 1 for j in keepc[1:]]]
    def ds_style(idx, bb):
        sc = Zst @ bb[1:]
        out_ = {}
        for s_ in SYS_MAIN:
            sel = idx[S.sys[idx] == s_]
            out_[s_] = sc[S.ai[sel]].mean() - sc[S.hum[idx]].mean()
        return out_
    pt = ds_style(np.arange(len(S.y)), b_st)
    bsl = []
    for _ in range(B):
        idx_ = strat_idx(S, rng, SYS_MAIN)
        bsl.append(ds_style(idx_, logit_fit(Xs_[idx_], S.y[idx_])))
    bsl = pd.DataFrame(bsl)
    style_only = dict(features=[feats[j - 1] for j in keepc[1:]],
                      coefficients={(['position_A'] + feats)[j]: float(b_st[k]) for k, j in enumerate(keepc)},
                      cv_accuracy=float(np.mean((oof_st > 0.5) == (S.y == 1))), cv_auc=float(roc_auc_score(S.y, oof_st)),
                      delta_s_vs_human={s_: dict(est=float(pt[s_]), ci=ci(bsl[s_]), p_le0=float(np.mean(bsl[s_] <= 0))) for s_ in SYS_MAIN})
    rob['style_only'] = style_only
    T('b_cv', 'style_only (no n_msgs, no latency)', 'AUC', style_only['cv_auc'], n=len(S.y))
    T('b_cv', 'style_only (no n_msgs, no latency)', 'accuracy', style_only['cv_accuracy'], n=len(S.y))
    for s_ in SYS_MAIN:
        T('b_style_only', s_, 'delta_s_vs_human', pt[s_], *ci(bsl[s_]), n=int(np.sum(S.sys == s_)))
    T('b_logit', 'LR test vs position-only', 'chi2', LR, p=float(stats.chi2.sf(LR, p)), n=len(S.y))
    log('logit done; CV acc', cvres['features_plus_position']['accuracy'], 'AUC', cvres['features_plus_position']['auc'])

    # ---------------- 15-min: apply unchanged
    S15.cv['s_full'] = S15.Z @ beta
    S15.cv['s_cf'] = S15.cv['s_full']
    pred15 = sig(S15.X @ b_full)
    pred15_nopos = sig(S15.D @ beta)
    bs1, bs2 = [], []
    for _ in range(B):
        ii = rng.integers(0, len(S15.y), len(S15.y))
        bs1.append(np.mean((pred15[ii] > 0.5) == (S15.y[ii] == 1)))
        bs2.append(roc_auc_score(S15.y[ii], pred15[ii]))
    b15 = logit_fit(S15.X, S15.y); V15 = sandwich(S15.X, S15.y, b15, np.ones(len(S15.y)), S15.inter)
    se15 = np.sqrt(np.diag(V15))
    R['f_replication'] = dict(n_games=len(S15.y), n_interrogators=int(len(np.unique(S15.inter))),
                              accuracy_main_model=float(np.mean((pred15 > 0.5) == (S15.y == 1))), accuracy_ci=ci(bs1),
                              auc_main_model=float(roc_auc_score(S15.y, pred15)), auc_ci=ci(bs2),
                              auc_main_model_no_position=float(roc_auc_score(S15.y, pred15_nopos)),
                              interrogator_accuracy=float(S15.humwin.mean()),
                              interrogator_accuracy_ci=wilson(int(S15.humwin.sum()), len(S15.humwin)),
                              refit_coefficients={nm: dict(beta=b15[j], lo=b15[j] - 1.96 * se15[j], hi=b15[j] + 1.96 * se15[j])
                                                  for j, nm in enumerate(names)},
                              refit_corr_with_main_beta=float(np.corrcoef(b15[1:], beta)[0, 1]))
    T('f_replication', 'main s model on 15-min verdicts', 'accuracy', R['f_replication']['accuracy_main_model'], *ci(bs1), n=len(S15.y))
    T('f_replication', 'main s model on 15-min verdicts', 'AUC', R['f_replication']['auc_main_model'], *ci(bs2), n=len(S15.y))
    T('f_replication', 'refit vs main beta', 'pearson_r', R['f_replication']['refit_corr_with_main_beta'], n=p)

    # ---------------- (c)/(f) bootstrap + C2ST in parallel
    _G['main'] = (S, SYS_MAIN, beta)
    _G['15'] = (S15, SYS_15, beta)
    tasks_b = [('main', SEED + i, True) for i in range(B)] + [('15', SEED + 50000 + i, False) for i in range(B)]
    tasks_c = []
    for key, systems in [('main', SYS_MAIN), ('15', SYS_15)]:
        for s in systems:
            for mdl in ['LR', 'HGB']:
                tasks_c.append((key, s, mdl, -1))
                tasks_c += [(key, s, mdl, SEED + 1000 * k + 7) for k in range(NPERM)]
    log('starting pool', len(tasks_b), 'bootstrap reps,', len(tasks_c), 'C2ST fits')
    with Pool(NPROC) as pool:
        boots = pool.map(_boot_worker, tasks_b, chunksize=8)
        c2 = pool.map(_c2st_worker, tasks_c, chunksize=4)
    log('pool done')
    bm = pd.DataFrame(boots[:B]); b15d = pd.DataFrame(boots[B:])
    # energy-distance permutation p-values
    def energy_perm(St, s, nperm):
        hs = St.hum; as_ = St.ai[St.sys == s]
        X = np.vstack([St.Z[hs], St.Z[as_]]); n1 = len(hs)
        Dm = cdist(X, X)
        def e(ix):
            a, b_ = ix[:n1], ix[n1:]
            return 2 * Dm[np.ix_(a, b_)].mean() - Dm[np.ix_(a, a)].mean() - Dm[np.ix_(b_, b_)].mean()
        obs = e(np.arange(len(X)))
        r_ = np.random.default_rng(SEED)
        null = [e(r_.permutation(len(X))) for _ in range(nperm)]
        return obs, (1 + np.sum(np.array(null) >= obs)) / (1 + nperm)

    c2d = {}
    for key, s, mdl, perm, auc, oofp, lab in c2:
        c2d.setdefault((key, s, mdl), {'null': []})
        if perm < 0:
            c2d[(key, s, mdl)].update(auc=auc, oof=oofp, lab=lab)
        else:
            c2d[(key, s, mdl)]['null'].append(auc)

    def per_type(St, bd, systems, key, label):
        point = rep_stats(St, np.arange(len(St.y)), beta, systems)
        res = {}
        types = ['Human'] + systems
        for t in types:
            n_g = int(len(St.y)) if t == 'Human' else int(np.sum(St.sys == t))
            k_w = int(St.humwin.sum()) if t == 'Human' else int(np.sum(~St.humwin[St.sys == t]))
            rr = dict(n_games=n_g, win_rate=point[f'win|{t}'], win_ci_boot=ci(bd[f'win|{t}']),
                      win_ci_wilson=wilson(k_w, n_g), mean_s=point[f's|{t}'], mean_s_ci=ci(bd[f's|{t}']))
            rr['win_vs_half_binom_p'] = float(stats.binomtest(k_w, n_g, 0.5).pvalue)
            c_ = St.cv
            rows = St.hum if t == 'Human' else St.ai[St.sys == t]
            rr['mean_s_crossfit'] = float(c_.s_cf.values[rows].mean())
            bs_ = [c_.s_cf.values[rng.choice(rows, len(rows))].mean() for _ in range(B)]
            rr['mean_s_crossfit_ci'] = ci(bs_)
            T(label, t, 'win_rate', rr['win_rate'], *rr['win_ci_boot'], p=rr['win_vs_half_binom_p'], n=n_g,
              note='Human = share of games in which the human witness was judged human')
            T(label, t, 'mean_s', rr['mean_s'], *rr['mean_s_ci'], n=n_g, note='beta refit in bootstrap' if key == 'main' else 'beta fixed (main model)')
            T(label, t, 'mean_s_crossfit', rr['mean_s_crossfit'], *rr['mean_s_crossfit_ci'], n=n_g)
            if t != 'Human':
                for q in ['ds', 'par', 'orth', 'norm', 'cos', 'energy', 'kl', 'b_disc', 'R', 'bound', 'frontier']:
                    rr[q] = point[f'{q}|{t}']; rr[q + '_ci'] = ci(bd[f'{q}|{t}'])
                rr['kl_bias_corrected'] = 2 * point[f'kl|{t}'] - float(np.nanmean(bd[f'kl|{t}']))
                rr['ds_boot_p_le0'] = float(np.mean(bd[f'ds|{t}'] <= 0))
                rr['par_boot_p_le0'] = float(np.mean(bd[f'par|{t}'] <= 0))
                rr['smd'] = {f: dict(est=point[f'smd{j}|{t}'], ci=ci(bd[f'smd{j}|{t}'])) for j, f in enumerate(feats)}
                rr['share_sq_dev_along_s'] = point[f'par|{t}'] ** 2 / point[f'norm|{t}'] ** 2
                eo, ep = energy_perm(St, t, NPERM)
                rr['energy_perm_p'] = float(ep)
                for mdl in ['LR', 'HGB']:
                    dd = c2d[(key, t, mdl)]
                    oofp, lab = dd['oof'], dd['lab']
                    bsa = []
                    i0, i1 = np.where(lab == 0)[0], np.where(lab == 1)[0]
                    for _ in range(B):
                        ii = np.r_[rng.choice(i0, len(i0)), rng.choice(i1, len(i1))]
                        bsa.append(roc_auc_score(lab[ii], oofp[ii]))
                    null = np.array(dd['null'])
                    rr[f'c2st_auc_{mdl}'] = dd['auc']; rr[f'c2st_auc_{mdl}_ci'] = ci(bsa)
                    rr[f'c2st_auc_{mdl}_perm_p'] = float((1 + np.sum(null >= dd['auc'])) / (1 + len(null)))
                    rr[f'c2st_auc_{mdl}_null_mean'] = float(null.mean()) if len(null) else None
                    T(label, t, f'c2st_auc_{mdl}', dd['auc'], *ci(bsa), p=rr[f'c2st_auc_{mdl}_perm_p'], n=n_g)
                for q, nm in [('ds', 'delta_s_vs_human'), ('par', 'overshoot_parallel'), ('orth', 'overshoot_orthogonal'),
                              ('cos', 'cos_dev_vs_s_gradient'), ('energy', 'energy_distance'), ('kl', 'KL_s_hist'),
                              ('frontier', 'tilt_frontier_KL'), ('bound', 'pinsker_bound_2b2_R2'), ('b_disc', 'b_discretised')]:
                    T(label, t, nm, rr[q], *rr[q + '_ci'], p=(rr['energy_perm_p'] if q == 'energy' else None), n=n_g)
                T(label, t, 'KL_s_hist_bias_corrected', rr['kl_bias_corrected'], n=n_g)
                for f in feats:
                    T(label + '_smd', t, f, rr['smd'][f]['est'], *rr['smd'][f]['ci'], n=n_g, note='mean z (human SD units) minus human mean')
                rr['hyper_human'] = bool((rr['ds_ci'][0] or -1) > 0 and rr['c2st_auc_LR_perm_p'] < 0.05 and (rr['par_ci'][0] or -1) > 0)
            res[t] = rr
        return res

    R['c_believability_fidelity'] = per_type(S, bm, SYS_MAIN, 'main', 'c_types')
    R['c_beta_bootstrap_ci'] = {nm: ci(bm[f'beta{j}']) for j, nm in enumerate(names)}
    R['f_replication']['types'] = per_type(S15, b15d, SYS_15, '15', 'f_types')
    log('types done')

    # ---------------- (d) human-witness penalty
    hc = S.cv.iloc[S.hum].reset_index(drop=True)
    ac = S.cv.iloc[S.ai].reset_index(drop=True)
    win = S.humwin.astype(float)
    sdh = hc.s_cf.std()
    xh = (hc.s_cf.values - hc.s_cf.mean()) / sdh
    xa = (ac.s_cf.values - hc.s_cf.mean()) / sdh
    X1 = np.column_stack([np.ones(len(win)), xh]); b1 = logit_fit(X1, win); se1 = np.sqrt(np.diag(sandwich(X1, win, b1, np.ones(len(win)), S.inter)))
    X2 = np.column_stack([np.ones(len(win)), xh, xa]); b2 = logit_fit(X2, win); se2 = np.sqrt(np.diag(sandwich(X2, win, b2, np.ones(len(win)), S.inter)))
    dec = pd.qcut(hc.s_cf, 10, labels=False)
    bins = []
    for k in range(10):
        m_ = dec == k
        kk = int(win[m_].sum()); nn = int(m_.sum())
        bins.append(dict(decile=k + 1, s_mean=float(hc.s_cf[m_].mean()), n=nn, win_rate=kk / nn, ci=wilson(kk, nn)))
    # curve band
    grid = np.linspace(np.percentile(hc.s_cf, 1), np.percentile(hc.s_cf, 99), 60)
    curves = []
    Xs = np.column_stack([np.ones(len(win)), hc.s_cf.values])
    for _ in range(B):
        ii = rng.integers(0, len(win), len(win))
        bb = logit_fit(Xs[ii], win[ii]); curves.append(sig(bb[0] + bb[1] * grid))
    bfit = logit_fit(Xs, win)
    lose = ~S.humwin
    Zh = S.Z[S.hum]
    diff = Zh[lose].mean(0) - Zh[~lose].mean(0)
    bsd = []
    for _ in range(B):
        ii = rng.integers(0, len(win), len(win))
        l_ = lose[ii]; z_ = Zh[ii]
        bsd.append(z_[l_].mean(0) - z_[~l_].mean(0))
    bsd = np.array(bsd)
    contrib = (Zh[lose].mean(0) - Zh[~lose].mean(0)) * beta
    lp = {}
    for j, f in enumerate(feats):
        tt = stats.ttest_ind(Zh[lose, j], Zh[~lose, j], equal_var=False)
        lp[f] = dict(z_diff_losers_minus_winners=float(diff[j]), ci=ci(bsd[:, j]), welch_p=float(tt.pvalue),
                     raw_mean_losers=float(hc[f][lose].mean()), raw_mean_winners=float(hc[f][~lose].mean()),
                     contribution_to_s_gap=float(contrib[j]))
        T('d_human_losers', f, 'z_diff_losers_minus_winners', diff[j], *ci(bsd[:, j]), p=float(tt.pvalue), n=int(len(win)))
    per_opp = {}
    for s in SYS_MAIN:
        m_ = S.sys == s
        kk = int((~S.humwin[m_]).sum()); nn = int(m_.sum())
        per_opp[s] = dict(share_human_judged_ai=kk / nn, ci=wilson(kk, nn), n=nn)
        T('d_human_penalty', 'opponent ' + s, 'share_human_judged_AI', kk / nn, *wilson(kk, nn), n=nn)
    s45 = R['c_believability_fidelity']['GPT-4.5-PERSONA']['mean_s']
    below = hc.s_full.values < s45
    k_ai = int(lose.sum())
    R['d_human_penalty'] = dict(
        n_human_witnesses=int(len(win)), share_judged_ai=k_ai / len(win), share_judged_ai_ci=wilson(k_ai, len(win)),
        logit_win_on_own_s=dict(beta_per_sd=b1[1], lo=b1[1] - 1.96 * se1[1], hi=b1[1] + 1.96 * se1[1],
                                odds_ratio=math.exp(b1[1]), or_ci=[math.exp(b1[1] - 1.96 * se1[1]), math.exp(b1[1] + 1.96 * se1[1])],
                                p=float(2 * stats.norm.sf(abs(b1[1] / se1[1])))),
        logit_win_on_own_and_opponent_s=dict(beta_own=b2[1], own_ci=[b2[1] - 1.96 * se2[1], b2[1] + 1.96 * se2[1]],
                                             beta_opp=b2[2], opp_ci=[b2[2] - 1.96 * se2[2], b2[2] + 1.96 * se2[2]],
                                             p_own=float(2 * stats.norm.sf(abs(b2[1] / se2[1]))),
                                             p_opp=float(2 * stats.norm.sf(abs(b2[2] / se2[2])))),
        auc_own_s_crossfit=float(roc_auc_score(win, hc.s_cf)),
        auc_own_s_full=float(roc_auc_score(win, hc.s_full)),
        deciles=bins, curve=dict(grid=grid, fit=sig(bfit[0] + bfit[1] * grid), lo=np.percentile(curves, 2.5, axis=0),
                                 hi=np.percentile(curves, 97.5, axis=0)),
        losers_vs_winners=lp, by_opponent=per_opp,
        share_humans_below_gpt45persona_mean_s=float(below.mean()),
        win_rate_humans_below_gpt45persona_mean_s=float(win[below].mean()),
        win_rate_humans_above_gpt45persona_mean_s=float(win[~below].mean()),
        n_below=int(below.sum()))
    T('d_human_penalty', 'all', 'share_human_judged_AI', k_ai / len(win), *wilson(k_ai, len(win)), n=int(len(win)))
    T('d_human_penalty', 'win ~ own s (per SD, crossfit)', 'log_odds', b1[1], b1[1] - 1.96 * se1[1], b1[1] + 1.96 * se1[1],
      float(2 * stats.norm.sf(abs(b1[1] / se1[1]))), int(len(win)))
    T('d_human_penalty', 'win ~ own s + opponent s: own', 'log_odds', b2[1], b2[1] - 1.96 * se2[1], b2[1] + 1.96 * se2[1],
      float(2 * stats.norm.sf(abs(b2[1] / se2[1]))), int(len(win)))
    T('d_human_penalty', 'win ~ own s + opponent s: opponent', 'log_odds', b2[2], b2[2] - 1.96 * se2[2], b2[2] + 1.96 * se2[2],
      float(2 * stats.norm.sf(abs(b2[2] / se2[2]))), int(len(win)))
    T('d_human_penalty', 'own s crossfit', 'AUC_for_human_judged_human', R['d_human_penalty']['auc_own_s_crossfit'], n=int(len(win)))
    log('penalty done')

    # ---------------- (e) reasons
    rc = rd(TT + '/data/reason_classifications_4o.csv'); scheme = rd(TT + '/data/3p_reason_scheme.csv')
    scheme['class'] = scheme['class'].str.strip()
    rc['class'] = rc['class'].astype(str).str.strip()
    rc = rc[rc.game_id.isin(S.games)].merge(scheme[['class', 'category', 'short_name']], on='class', how='left')
    rc['category'] = rc.category.fillna('Unmapped')
    outcome = pd.Series(S.humwin, index=S.games)
    rc['chose_human'] = rc.game_id.map(outcome)
    gcodes = rc.groupby('game_id')
    ng = rc.game_id.nunique()
    gl = pd.DataFrame({'game_id': sorted(rc.game_id.unique())})
    gl['chose_human'] = gl.game_id.map(outcome)
    rres = dict(n_games_coded=int(ng), n_codes=int(len(rc)), n_unmapped_codes=int((rc.category == 'Unmapped').sum()),
                n_games_chose_human=int(gl.chose_human.sum()), n_games_chose_ai=int((~gl.chose_human.astype(bool)).sum()),
                categories={}, classes={})
    for level, col in [('categories', 'category'), ('classes', 'short_name')]:
        for cat in rc[col].dropna().unique():
            has = set(rc[rc[col] == cat].game_id)
            ind = gl.game_id.isin(has).values
            ch = gl.chose_human.values.astype(bool)
            k1, n1 = int(ind[ch].sum()), int(ch.sum()); k0, n0 = int(ind[~ch].sum()), int((~ch).sum())
            tab = np.array([[k1, n1 - k1], [k0, n0 - k0]])
            pv = float(stats.fisher_exact(tab)[1]) if tab.min() < 5 else float(stats.chi2_contingency(tab)[1])
            rres[level][cat] = dict(share_all=float(ind.mean()), share_all_ci=wilson(int(ind.sum()), len(ind)),
                                    share_codes=float((rc[col] == cat).mean()),
                                    share_when_chose_human=k1 / n1, ci_chose_human=wilson(k1, n1),
                                    share_when_chose_ai=k0 / n0, ci_chose_ai=wilson(k0, n0), p_diff=pv)
            T('e_reasons_' + level, cat, 'share_games_all', ind.mean(), *wilson(int(ind.sum()), len(ind)), n=len(ind))
            T('e_reasons_' + level, cat, 'share_when_verdict_correct(chose human)', k1 / n1, *wilson(k1, n1), p=pv, n=n1)
            T('e_reasons_' + level, cat, 'share_when_verdict_wrong(chose AI)', k0 / n0, *wilson(k0, n0), p=pv, n=n0)
    R['e_reasons'] = rres
    log('reasons done')

    # ---------------- LLM-judge sample (written every run, deterministic)
    rs = np.random.default_rng(SEED + 7)
    samp = []
    for s in SYS_MAIN:
        ii = np.where(S.sys == s)[0]
        pick = rs.choice(ii, 50, replace=False)
        for k in pick:
            samp.append(dict(game_id=int(S.games[k]), system=s,
                             human_label=S.cv.label.values[S.hum[k]], verdict=S.cv.verdict.values[S.A[k]]))
    pd.DataFrame(samp).to_csv(f'{OUT}/llm_sample.csv', index=False)

    # ---------------- (g) machine audience
    if os.path.exists(LLM):
        recs = [json.loads(l) for l in open(LLM, encoding='utf8') if l.strip()]
        lj = pd.DataFrame([r for r in recs if r.get('verdict') in ('A', 'B')])
        gpos = {gid: k for k, gid in enumerate(S.games)}
        lj = lj[lj.game_id.isin(gpos)].drop_duplicates('game_id')
        kk = np.array([gpos[x] for x in lj.game_id])
        yl = (lj.verdict.values == 'A').astype(float)
        yh = S.y[kk]
        hl = S.cv.label.values[S.hum[kk]]
        llm_correct = lj.verdict.values == hl
        hum_correct = S.humwin[kk]
        agree = float(np.mean(yl == yh)); kap = kappa(yl, yh)
        bsa, bsk, bsr = [], [], []
        Xk = S.X[kk]
        bl = logit_fit(Xk, yl, ridge=1e-3); bh = logit_fit(Xk, yh, ridge=1e-3)
        Vl = sandwich(Xk, yl, bl, np.ones(len(yl)), np.arange(len(yl))); sel_ = np.sqrt(np.diag(Vl))
        Vh = sandwich(Xk, yh, bh, np.ones(len(yh)), np.arange(len(yh))); seh_ = np.sqrt(np.diag(Vh))
        for _ in range(B):
            ii = rng.integers(0, len(yl), len(yl))
            bsa.append(np.mean(yl[ii] == yh[ii])); bsk.append(kappa(yl[ii], yh[ii]))
            b1_ = logit_fit(Xk[ii], yl[ii], ridge=1e-3); b2_ = logit_fit(Xk[ii], yh[ii], ridge=1e-3)
            bsr.append(np.corrcoef(b1_[1:], b2_[1:])[0, 1])
        bys = {}
        sysk = S.sys[kk]
        for s in SYS_MAIN:
            m_ = sysk == s
            kl_ = int((~llm_correct[m_]).sum()); kh_ = int((~hum_correct[m_]).sum()); n_ = int(m_.sum())
            bys[s] = dict(n=n_, llm_ai_win_rate=kl_ / n_, llm_ci=wilson(kl_, n_), human_ai_win_rate=kh_ / n_,
                          human_ci=wilson(kh_, n_), agreement=float(np.mean(yl[m_] == yh[m_])))
            T('g_llm_by_system', s, 'AI_win_rate_LLM_judge', kl_ / n_, *wilson(kl_, n_), n=n_)
            T('g_llm_by_system', s, 'AI_win_rate_human_interrogators_same_games', kh_ / n_, *wilson(kh_, n_), n=n_)
        conf_l = lj.confidence.astype(float).values
        mc = stats.binomtest(int(np.sum(llm_correct & ~hum_correct)), int(np.sum(llm_correct != hum_correct)), 0.5).pvalue \
            if np.sum(llm_correct != hum_correct) > 0 else None
        s_llm = S.Z @ bl[1:]
        R['g_llm_judge'] = dict(
            n_calls_parsed=int(len(lj)), n_records=len(recs), model=str(lj.get('model', pd.Series(['?'])).iloc[0]),
            agreement=agree, agreement_ci=ci(bsa), cohen_kappa=kap, kappa_ci=ci(bsk),
            llm_accuracy=float(llm_correct.mean()), llm_accuracy_ci=wilson(int(llm_correct.sum()), len(yl)),
            human_accuracy_same_games=float(hum_correct.mean()), human_accuracy_ci=wilson(int(hum_correct.sum()), len(yl)),
            mcnemar_exact_p=mc, llm_share_A=float(yl.mean()), llm_mean_confidence=float(np.mean(conf_l)),
            llm_conf_correct=float(np.mean(conf_l[llm_correct])) if llm_correct.any() else None,
            llm_conf_wrong=float(np.mean(conf_l[~llm_correct])) if (~llm_correct).any() else None,
            by_system=bys,
            coef_llm={nm: dict(beta=bl[j], lo=bl[j] - 1.96 * sel_[j], hi=bl[j] + 1.96 * sel_[j]) for j, nm in enumerate(names)},
            coef_human_same_games={nm: dict(beta=bh[j], lo=bh[j] - 1.96 * seh_[j], hi=bh[j] + 1.96 * seh_[j]) for j, nm in enumerate(names)},
            corr_beta_llm_vs_human_same_games=float(np.corrcoef(bl[1:], bh[1:])[0, 1]), corr_ci=ci(bsr),
            corr_beta_llm_vs_human_full=float(np.corrcoef(bl[1:], beta)[0, 1]),
            corr_s_llm_vs_s_human_witnesses=float(np.corrcoef(s_llm, S.cv.s_full.values)[0, 1]))
        for j, nm in enumerate(names):
            T('g_llm_coef', nm, 'beta_LLM_judge', bl[j], bl[j] - 1.96 * sel_[j], bl[j] + 1.96 * sel_[j], n=len(yl))
            T('g_llm_coef', nm, 'beta_human_same_games', bh[j], bh[j] - 1.96 * seh_[j], bh[j] + 1.96 * seh_[j], n=len(yl))
        T('g_llm', 'LLM vs human verdicts', 'agreement', agree, *ci(bsa), n=len(yl))
        T('g_llm', 'LLM vs human verdicts', 'cohen_kappa', kap, *ci(bsk), n=len(yl))
        T('g_llm', 'LLM judge', 'accuracy', float(llm_correct.mean()), *wilson(int(llm_correct.sum()), len(yl)), p=mc, n=len(yl))
        T('g_llm', 'Human interrogators (same games)', 'accuracy', float(hum_correct.mean()), *wilson(int(hum_correct.sum()), len(yl)), n=len(yl))
        T('g_llm', 'beta LLM vs beta human (same games)', 'pearson_r', R['g_llm_judge']['corr_beta_llm_vs_human_same_games'], *ci(bsr), n=p)
        log('llm judge done')
    else:
        R['g_llm_judge'] = None
        log('no LLM jsonl; skipping (g)')

    # ---------------- write
    fcols = ['study', 'game_id', 'conversation_id', 'label', 'interrogator', 'source', 'type', 'is_human', 'judged_human',
             'verdict', 'confidence', 'n_msgs_total'] + FEATS + ['mean_latency_s', 'n_tokens', 'n_contr']
    allc = []
    for St in (S, S15):
        c_ = St.cv[fcols].copy()
        for j, f in enumerate(feats):
            c_['z_' + f] = St.Z[:, j]
        c_['s_full'] = St.cv.s_full.values; c_['s_crossfit'] = St.cv.s_cf.values
        allc.append(c_)
    pd.concat(allc).to_csv(f'{OUT}/tt_features.csv', index=False)
    pd.DataFrame(TABLE).to_csv(f'{OUT}/tt_tables.csv', index=False)
    R['runtime_s'] = time.time() - T0
    json.dump(jsonable(R), open(f'{OUT}/tt_results.json', 'w'), indent=1)
    log('wrote outputs')
    figures(R, S, S15, feats, beta)
    log('figures done')


# ---------------------------------------------------------------- figures
OKABE = {'Human': '#000000', 'GPT-4.5-PERSONA': '#D55E00', 'LLAMA-PERSONA': '#E69F00', 'GPT-4.5-NO-PERSONA': '#0072B2',
         'LLAMA-NO-PERSONA': '#56B4E9', 'GPT-4o-NO-PERSONA': '#009E73', 'ELIZA': '#999999', 'GPT-5-PERSONA': '#CC79A7'}


LABOFF = {('win_rate', 'Human'): (5, 3), ('win_rate', 'Human (15 min)'): (5, -8),
          ('win_rate', 'LLAMA-PERSONA'): (-5, 3), ('win_rate', 'GPT-5-PERSONA (15 min)'): (5, 4),
          ('win_rate', 'LLAMA-PERSONA (15 min)'): (5, -6), ('win_rate', 'ELIZA'): (-5, 2),
          ('win_rate', 'GPT-4o-NO-PERSONA'): (5, -5), ('win_rate', 'LLAMA-NO-PERSONA'): (-5, 3),
          ('win_rate', 'GPT-4.5-NO-PERSONA'): (5, 2), ('win_rate', 'ELIZA (15 min)'): (5, -4),
          ('mean_s', 'Human'): (5, 3), ('mean_s', 'Human (15 min)'): (5, 2),
          ('mean_s', 'GPT-5-PERSONA (15 min)'): (-5, 5), ('mean_s', 'LLAMA-PERSONA (15 min)'): (-5, -8),
          ('mean_s', 'LLAMA-PERSONA'): (-5, -2), ('mean_s', 'GPT-4.5-PERSONA'): (-5, 4),
          ('mean_s', 'ELIZA (15 min)'): (5, 2), ('mean_s', 'LLAMA-NO-PERSONA'): (-5, 3),
          ('mean_s', 'GPT-4.5-NO-PERSONA'): (-5, 2), ('mean_s', 'ELIZA'): (-5, -7),
          ('mean_s', 'GPT-4o-NO-PERSONA'): (5, -5)}


def figures(R, S, S15, feats, beta):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans', 'Arial'], 'font.size': 7,
                         'axes.titlesize': 7.5, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
                         'legend.fontsize': 6, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                         'pdf.fonttype': 42, 'savefig.dpi': 300})
    C = R['c_believability_fidelity']; F = R['f_replication']['types']

    def save(fig, name):
        fig.savefig(f'{OUT}/{name}.png', dpi=300, bbox_inches='tight')
        fig.savefig(f'{OUT}/{name}.pdf', bbox_inches='tight')
        plt.close(fig)

    def err(v, ci_):
        return [[v - ci_[0]], [ci_[1] - v]]

    # Fig 1 believability vs fidelity
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1))
    for ax, ykey, ylab in [(axs[0], 'win_rate', 'Believability: judged-human rate'),
                           (axs[1], 'mean_s', 'Believability: mean revealed score $s$')]:
        for tbl, mk, fill in [(C, 'o', True), (F, 's', False)]:
            for t, rr in tbl.items():
                x = 0.5 if t == 'Human' else rr['c2st_auc_LR']
                xe = None if t == 'Human' else err(x, rr['c2st_auc_LR_ci'])
                y = rr[ykey]; yci = rr['win_ci_boot'] if ykey == 'win_rate' else rr['mean_s_ci']
                col = OKABE.get(t, '#333333')
                ax.errorbar(x, y, xerr=xe, yerr=err(y, yci), fmt=mk, ms=4.5, color=col, mfc=col if fill else 'white',
                            mew=0.9, elinewidth=0.7, capsize=1.5, zorder=3)
                lab_ = t if fill else t + ' (15 min)'
                off = LABOFF.get((ykey, lab_), (4, 3))
                ax.annotate(lab_, (x, y), xytext=off, textcoords='offset points', fontsize=5.5, color=col,
                            ha='right' if off[0] < 0 else 'left')
        ax.axvline(0.5, color='0.6', lw=0.5, ls=':')
        if ykey == 'win_rate':
            ax.axhline(0.5, color='0.6', lw=0.5, ls=':')
        else:
            ax.axhline(C['Human']['mean_s'], color='0.6', lw=0.5, ls=':')
        ax.set_xlabel('Infidelity: classifier two-sample AUC vs human witnesses')
        ax.set_ylabel(ylab)
    axs[0].set_title('a', loc='left', fontweight='bold'); axs[1].set_title('b', loc='left', fontweight='bold')
    fig.tight_layout()
    save(fig, 'fig_believability_fidelity')

    # Fig 2 overshoot decomposition
    fig = plt.figure(figsize=(7.2, 4.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], width_ratios=[1, 1.1])
    ax = fig.add_subplot(gs[0, 0])
    sysl = SYS_MAIN
    xx = np.arange(len(sysl))
    for off, key, lab, hatch in [(-0.18, 'par', 'Along $\\nabla s$ (parallel)', None), (0.18, 'orth', 'Orthogonal remainder', '///')]:
        v = [C[s][key] for s in sysl]; lo = [C[s][key] - C[s][key + '_ci'][0] for s in sysl]; hi = [C[s][key + '_ci'][1] - C[s][key] for s in sysl]
        ax.bar(xx + off, v, 0.34, yerr=[lo, hi], color=[OKABE[s] for s in sysl], edgecolor='k', lw=0.4, hatch=hatch,
               error_kw=dict(lw=0.6, capsize=1.5), label=lab, alpha=0.9 if hatch is None else 0.45)
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xticks(xx); ax.set_xticklabels([s.replace('-NO-PERSONA', '\nNO-PERSONA').replace('-PERSONA', '\nPERSONA') for s in sysl], fontsize=5.5)
    ax.set_ylabel('Mean feature deviation from humans\n(human SD units)')
    ax.legend(frameon=False, loc='lower left', bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=5.5)
    ax.set_title('a', loc='left', fontweight='bold', pad=14)
    # KL vs frontier
    ax = fig.add_subplot(gs[0, 1])
    for i, s in enumerate(sysl):
        rr = C[s]
        ax.errorbar(i - 0.15, rr['kl'], yerr=err(rr['kl'], rr['kl_ci']), fmt='o', color=OKABE[s], ms=4, capsize=1.5, elinewidth=0.7)
        ax.plot(i + 0.1, rr['frontier'], marker='_', ms=9, mew=1.4, color='k')
        ax.plot(i + 0.1, rr['bound'], marker='_', ms=9, mew=1.0, color='0.55')
    ax.plot([], [], 'o', color='0.3', ms=4, label='Estimated KL on $s$ (system $\\|$ humans)')
    ax.plot([], [], marker='_', ls='', ms=9, mew=1.4, color='k', label='Tilt frontier (minimum KL for its $b$)')
    ax.plot([], [], marker='_', ls='', ms=9, mew=1.0, color='0.55', label='Bound $2b^2/R^2$')
    ax.set_yscale('symlog', linthresh=0.01)
    ax.set_xticks(xx); ax.set_xticklabels([s.replace('-NO-PERSONA', '\nNO-PERSONA').replace('-PERSONA', '\nPERSONA') for s in sysl], fontsize=5.5)
    ax.set_ylabel('KL divergence on $s$ (nats)')
    ax.legend(frameon=False, loc='lower left', bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=5.2)
    ax.set_title('b', loc='left', fontweight='bold', pad=14)
    # heatmap SMD
    ax = fig.add_subplot(gs[1, :])
    M = np.array([[C[s]['smd'][f]['est'] for f in feats] for s in sysl])
    bn = beta / np.max(np.abs(beta))
    M2 = np.vstack([bn * 3, M])
    im = ax.imshow(M2, cmap='RdBu_r', vmin=-3, vmax=3, aspect='auto')
    for i in range(M2.shape[0]):
        for j in range(M2.shape[1]):
            val = beta[j] if i == 0 else M2[i, j]
            ax.text(j, i, f'{val:.2f}', ha='center', va='center', fontsize=5, color='k' if abs(M2[i, j]) < 2 else 'w')
    ax.set_yticks(range(len(sysl) + 1)); ax.set_yticklabels(['Audience weight $\\beta$'] + sysl, fontsize=6)
    ax.set_xticks(range(len(feats))); ax.set_xticklabels([FEAT_LABEL[f] for f in feats], rotation=35, ha='right', fontsize=6)
    ax.axhline(0.5, color='k', lw=0.8)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01); cb.set_label('Standardised mean difference\n(row 1: scaled $\\beta$)', fontsize=6)
    ax.set_title('c', loc='left', fontweight='bold')
    fig.tight_layout()
    save(fig, 'fig_overshoot')

    # Fig 3 human-witness penalty
    D = R['d_human_penalty']
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1, 1.15]))
    ax = axs[0]
    cu = D['curve']
    g_ = np.array(cu['grid'])
    ax.fill_between(g_, cu['lo'], cu['hi'], color='0.85', lw=0)
    ax.plot(g_, cu['fit'], color='k', lw=1)
    for b_ in D['deciles']:
        ax.errorbar(b_['s_mean'], b_['win_rate'], yerr=[[b_['win_rate'] - b_['ci'][0]], [b_['ci'][1] - b_['win_rate']]],
                    fmt='o', color='k', mfc='white', ms=3.5, capsize=1.5, elinewidth=0.6)
    ax.axhline(0.5, color='0.6', lw=0.5, ls=':')
    yl = ax.get_ylim()
    for s in SYS_MAIN:
        ax.axvline(C[s]['mean_s_crossfit'], color=OKABE[s], lw=0.8, ls='--', ymax=0.12, label=f'{s} mean $s$')
    ax.legend(frameon=False, fontsize=5, loc='upper left', handlelength=1.2)
    ax.set_xlabel('Human witness revealed score $s$ (cross-fitted)')
    ax.set_ylabel('P(human witness judged human)')
    ax.set_title('a', loc='left', fontweight='bold')
    ax = axs[1]
    L = D['losers_vs_winners']
    order = np.argsort([L[f]['z_diff_losers_minus_winners'] for f in feats])
    for i, j in enumerate(order):
        f = feats[j]; v = L[f]['z_diff_losers_minus_winners']; c_ = L[f]['ci']
        ax.errorbar(v, i, xerr=[[v - c_[0]], [c_[1] - v]], fmt='o', color='#0072B2' if v < 0 else '#D55E00', ms=3.5, capsize=1.5, elinewidth=0.7)
    ax.axvline(0, color='k', lw=0.5)
    ax.set_yticks(range(len(feats))); ax.set_yticklabels([FEAT_LABEL[feats[j]] for j in order], fontsize=6)
    ax.set_xlabel('Human witnesses judged AI minus judged human\n(standardised mean difference)')
    ax.set_title('b', loc='left', fontweight='bold')
    fig.tight_layout()
    save(fig, 'fig_human_penalty')

    # Fig 4 LLM judge vs human audience weights
    G = R.get('g_llm_judge')
    if G:
        fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1.2, 1]))
        ax = axs[0]
        yy = np.arange(len(feats))
        for off, key, col, lab in [(-0.18, 'coef_human_same_games', '#000000', 'Human interrogators'),
                                   (0.18, 'coef_llm', '#CC79A7', 'LLM judge')]:
            v = [G[key][f]['beta'] for f in feats]
            lo = [G[key][f]['beta'] - G[key][f]['lo'] for f in feats]; hi = [G[key][f]['hi'] - G[key][f]['beta'] for f in feats]
            ax.errorbar(v, yy + off, xerr=[lo, hi], fmt='o', color=col, ms=3, capsize=1.2, elinewidth=0.6, label=lab)
        ax.axvline(0, color='k', lw=0.5)
        ax.set_yticks(yy); ax.set_yticklabels([FEAT_LABEL[f] for f in feats], fontsize=6)
        ax.set_xlabel('Weight on feature difference (log-odds per SD)')
        ax.legend(frameon=False, fontsize=6)
        ax.set_title('a', loc='left', fontweight='bold')
        ax = axs[1]
        xx = np.arange(len(SYS_MAIN))
        for off, key, kci, col, lab in [(-0.18, 'human_ai_win_rate', 'human_ci', '#000000', 'Human interrogators'),
                                        (0.18, 'llm_ai_win_rate', 'llm_ci', '#CC79A7', 'LLM judge')]:
            v = [G['by_system'][s][key] for s in SYS_MAIN]
            lo = [G['by_system'][s][key] - G['by_system'][s][kci][0] for s in SYS_MAIN]
            hi = [G['by_system'][s][kci][1] - G['by_system'][s][key] for s in SYS_MAIN]
            ax.errorbar(xx + off, v, yerr=[lo, hi], fmt='o', color=col, ms=3.5, capsize=1.5, elinewidth=0.7, label=lab)
        ax.axhline(0.5, color='0.6', lw=0.5, ls=':')
        ax.set_xticks(xx); ax.set_xticklabels([s.replace('-NO-PERSONA', '\nNO-PERSONA').replace('-PERSONA', '\nPERSONA') for s in SYS_MAIN], fontsize=5.5)
        ax.set_ylabel('AI judged-human rate (same 300 games)')
        ax.set_title('b', loc='left', fontweight='bold')
        fig.tight_layout()
        save(fig, 'fig_llm_judge')

    # Fig 5 reasons
    E = R['e_reasons']['categories']
    cats = [c for c in sorted(E, key=lambda c: -E[c]['share_all'])]
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    yy = np.arange(len(cats))
    for off, key, kci, col, lab in [(-0.18, 'share_when_chose_human', 'ci_chose_human', '#009E73', 'Verdict chose the human'),
                                    (0.18, 'share_when_chose_ai', 'ci_chose_ai', '#D55E00', 'Verdict chose the AI')]:
        v = [E[c][key] for c in cats]
        ax.barh(yy + off, v, 0.34, xerr=[[E[c][key] - E[c][kci][0] for c in cats], [E[c][kci][1] - E[c][key] for c in cats]],
                color=col, error_kw=dict(lw=0.6, capsize=1.2), label=lab)
    ax.set_yticks(yy); ax.set_yticklabels(cats, fontsize=6); ax.invert_yaxis()
    ax.set_xlabel('Share of verdicts citing category')
    ax.legend(frameon=False, fontsize=5.5, loc='lower right')
    fig.tight_layout()
    save(fig, 'fig_reasons')


if __name__ == '__main__':
    main()
