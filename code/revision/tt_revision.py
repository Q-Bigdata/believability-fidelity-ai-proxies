#!/usr/bin/env python3
"""Study 1 revision analyses (reviewer requests). Imports the original pipeline (tt_analysis.py) unchanged for
data loading, features and the conditional logit, then adds:
  R1  paired judged-human rates against the 0.5 forced-choice benchmark, with interrogator-cluster bootstrap
  R2  exclusion of games with an empty witness conversation (sensitivity)
  R3  style-only audience score (no message count, no latency): decomposition, persona overshoot, human penalty
  R4  stabilised audience score (ridge) and refusal-feature exclusion: parallel projections
  R5  refitted 15-minute audience model with cross-validated AUC and projections on its own gradient
  R6  classifier two-sample AUCs without the platform-influenced features (latency, message count)
  R7  machine judge: accuracy of a latency-only rule on the same 300 games; text-feature-only refit of the judge
  R8  score-divergence check: one-sided frontier only for b > 0, exact-shift rate labelled for b < 0,
      10 vs 20 bins, interrogator-cluster bootstrap of KL minus frontier with the score refitted and rebinned
  R9  interrogator reasons: Holm and Bonferroni adjustment over the classes tested
 R10  reconciliation of the 15-minute game count with the original report
Usage: TTDIR=<folder with data/ and 15_mins/> LLMJSONL=<tt_llmjudge_raw.jsonl> python3 tt_revision.py <tt_analysis.py dir> <outdir>
"""
import os, sys, json, math
import numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1])
OUTDIR = sys.argv[2]; os.makedirs(OUTDIR, exist_ok=True)
import tt_analysis as T
from scipy import stats
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

NB = int(os.environ.get('NBOOT', 1000)); SEED = 20261214
rng = np.random.default_rng(SEED)
R = {}

g, cv, ex = T.load_main(); g15, cv15, ex15 = T.load_15()
H = cv[cv.is_human]; mu = H[T.FEATS].mean().values; sd = H[T.FEATS].std(ddof=1).values
feats = list(T.FEATS)
S = T.make_study(g, cv, mu, sd, feats); S15 = T.make_study(g15, cv15, mu, sd, feats)
b_full = T.logit_fit(S.X, S.y); beta = b_full[1:]
R['exclusions'] = {'main': ex, '15min': ex15}
R['n_games'] = {'main': int(len(S.y)), '15min': int(len(S15.y))}
SYS = T.SYS_MAIN


def cluster_boot_idx(St, rng_):
    """resample interrogators with all their games"""
    ints = np.unique(St.inter); pick = rng_.choice(ints, len(ints), replace=True)
    pos = pd.Series(np.arange(len(St.inter))).groupby(St.inter).apply(list).to_dict()
    return np.concatenate([pos[i] for i in pick])


# ---------------- R1 paired rates vs 0.5
def paired_rates(St, systems):
    out = {}
    boots = {s: [] for s in systems}; hb = []
    for _ in range(NB):
        ix = cluster_boot_idx(St, rng)
        for s in systems:
            sel = ix[St.sys[ix] == s]
            if len(sel): boots[s].append(1 - St.humwin[sel].mean())
        hb.append(St.humwin[ix].mean())
    for s in systems:
        m = St.sys == s; k = int((~St.humwin[m]).sum()); n = int(m.sum())
        out[s] = dict(n_games=n, ai_judged_human=k / n, paired_human_judged_human=1 - k / n,
                      ci_cluster=T.ci(boots[s]), binom_p_vs_half=float(stats.binomtest(k, n, 0.5).pvalue),
                      cluster_boot_p_le_half=float(np.mean(np.array(boots[s]) <= 0.5)),
                      n_interrogators=int(len(np.unique(St.inter[m]))))
    out['Human (pooled over opponents)'] = dict(rate=float(St.humwin.mean()), ci_cluster=T.ci(hb))
    return out


R['R1_paired_main'] = paired_rates(S, SYS)
R['R1_paired_15'] = paired_rates(S15, T.SYS_15)

# ---------------- R2 empty-conversation exclusion
msg = T.rd(T.TT + '/data/tt_message_anonymized.csv'); conv = T.rd(T.TT + '/data/tt_conversation.csv')
cnt = msg.groupby('conversation_id').size()
cvid = conv[conv.game_id.isin(S.games)].copy(); cvid['n_all'] = cvid.id.map(cnt)
empty_games = set(cvid[cvid.n_all.isna()].game_id)
keep = ~np.isin(S.games, list(empty_games))
R['R2_empty'] = dict(n_games_with_empty_conversation=int(len(empty_games)), n_games_kept=int(keep.sum()))
gk = g[g.id.isin(S.games[keep])]; cvk = cv[cv.game_id.isin(S.games[keep])]
Hk = cvk[cvk.is_human]; muk = Hk[feats].mean().values; sdk = Hk[feats].std(ddof=1).values
Sk = T.make_study(gk, cvk, muk, sdk, feats); bk = T.logit_fit(Sk.X, Sk.y)
pr2 = {}
for s in SYS:
    m = Sk.sys == s; pr2[s] = float(1 - Sk.humwin[m].mean())
pr2['Human'] = float(Sk.humwin.mean())
R['R2_empty']['rates'] = pr2
R['R2_empty']['beta_corr_with_main'] = float(np.corrcoef(bk[1:], beta)[0, 1])


def c2st_auc(St, s, cols, model='LR', seed=0):
    hs = St.hum; as_ = St.ai[St.sys == s]
    X = np.vstack([St.Z[hs][:, cols], St.Z[as_][:, cols]]); lab = np.r_[np.zeros(len(hs)), np.ones(len(as_))]
    grp = np.r_[St.inter, St.inter[St.sys == s]]; oof = np.zeros(len(lab))
    for tr, te in GroupKFold(5).split(X, lab, grp):
        clf = LogisticRegression(C=1.0, max_iter=5000) if model == 'LR' else HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_depth=3, min_samples_leaf=20, early_stopping=False, random_state=0)
        clf.fit(X[tr], lab[tr]); oof[te] = clf.predict_proba(X[te])[:, 1]
    return float(roc_auc_score(lab, oof))


allc = list(range(len(feats)))
R['R2_empty']['c2st_LR'] = {s: c2st_auc(Sk, s, allc) for s in ['GPT-4.5-PERSONA', 'LLAMA-PERSONA']}

# ---------------- decomposition helper
def decomp(St, bvec, cols, systems):
    u = bvec / np.linalg.norm(bvec); Zc = St.Z[:, cols]; sc = Zc @ bvec; out = {}
    for s in systems:
        sel = St.sys == s
        d = Zc[St.ai[sel]].mean(0) - Zc[St.hum].mean(0); par = float(d @ u); nrm = float(np.linalg.norm(d))
        out[s] = dict(ds=float(sc[St.ai[sel]].mean() - sc[St.hum].mean()), par=par, orth=float(np.sqrt(max(nrm ** 2 - par ** 2, 0))),
                      share_sq_par=par ** 2 / nrm ** 2)
    return out


def boot_decomp(St, cols, systems, refit=True, ridge=1e-8):
    pts = []; Xc = np.column_stack([St.X[:, 0], St.X[:, 1:][:, cols]])
    for _ in range(NB):
        ix = cluster_boot_idx(St, rng)
        bb = T.logit_fit(Xc[ix], St.y[ix], ridge=ridge)[1:] if refit else None
        # recompute on resampled games
        sub = type('S', (), {})(); sub.Z = St.Z; sub.sys = St.sys[ix]; sub.ai = St.ai[ix]; sub.hum = St.hum[ix]
        pts.append(decomp(sub, bb, cols, systems))
    return {s: {k: T.ci([p[s][k] for p in pts]) for k in ['ds', 'par', 'orth', 'share_sq_par']} for s in systems}


# ---------------- R3 style-only score
cols_style = [j for j, f in enumerate(feats) if f not in ('n_msgs', 'log_latency')]
Xs = np.column_stack([S.X[:, 0], S.X[:, 1:][:, cols_style]]); bst = T.logit_fit(Xs, S.y)
R['R3_style_only'] = dict(features=[feats[j] for j in cols_style], beta={feats[j]: float(bst[1 + i]) for i, j in enumerate(cols_style)},
                          point=decomp(S, bst[1:], cols_style, SYS), ci_cluster=boot_decomp(S, cols_style, ['GPT-4.5-PERSONA', 'LLAMA-PERSONA']))
# human penalty under style-only score (cross-fitted)
sc_cf = np.zeros(len(S.cv)); gkf = GroupKFold(10)
for tr, te in gkf.split(Xs, S.y, S.inter):
    bb = T.logit_fit(Xs[tr], S.y[tr])[1:]
    for gi in te:
        for r_ in (S.A[gi], S.B[gi]): sc_cf[r_] = S.Z[r_][cols_style] @ bb
hs = sc_cf[S.hum]; win = S.humwin.astype(float); xh = (hs - hs.mean()) / hs.std()
X1 = np.column_stack([np.ones(len(win)), xh]); b1 = T.logit_fit(X1, win)
se1 = np.sqrt(np.diag(T.sandwich(X1, win, b1, np.ones(len(win)), S.inter)))
R['R3_style_only']['human_penalty_OR_per_sd'] = dict(OR=math.exp(b1[1]), lo=math.exp(b1[1] - 1.96 * se1[1]), hi=math.exp(b1[1] + 1.96 * se1[1]))

# ---------------- R4 ridge-stabilised score and refusal exclusion
cols_norefusal = [j for j, f in enumerate(feats) if f != 'refusal_rate']
Xr = np.column_stack([S.X[:, 0], S.X[:, 1:][:, cols_norefusal]]); bnr = T.logit_fit(Xr, S.y)
R['R4_no_refusal'] = dict(point=decomp(S, bnr[1:], cols_norefusal, ['GPT-4.5-PERSONA', 'LLAMA-PERSONA']),
                          ci_cluster=boot_decomp(S, cols_norefusal, ['GPT-4.5-PERSONA', 'LLAMA-PERSONA']))
bridge = T.logit_fit(S.X, S.y, ridge=5.0)
R['R4_ridge5'] = dict(point=decomp(S, bridge[1:], allc, ['GPT-4.5-PERSONA', 'LLAMA-PERSONA']),
                      ci_cluster=boot_decomp(S, allc, ['GPT-4.5-PERSONA', 'LLAMA-PERSONA'], ridge=5.0),
                      beta_corr_with_main=float(np.corrcoef(bridge[1:], beta)[0, 1]))
R['main_point_cluster'] = dict(point=decomp(S, beta, allc, ['GPT-4.5-PERSONA', 'LLAMA-PERSONA']),
                               ci_cluster=boot_decomp(S, allc, ['GPT-4.5-PERSONA', 'LLAMA-PERSONA']))
R['refusal_prevalence'] = {t: float((S.cv[S.cv.type == t].refusal_rate > 0).mean()) for t in ['Human'] + SYS}

# ---------------- R5 refitted 15-minute model
b15 = T.logit_fit(S15.X, S15.y); oof15 = np.zeros(len(S15.y))
for tr, te in GroupKFold(10).split(S15.X, S15.y, S15.inter):
    oof15[te] = T.sig(S15.X[te] @ T.logit_fit(S15.X[tr], S15.y[tr], ridge=1e-3))
R['R5_15min_refit'] = dict(cv_auc=float(roc_auc_score(S15.y, oof15)), cv_acc=float(np.mean((oof15 > 0.5) == (S15.y == 1))),
                           beta={f: float(b15[1 + j]) for j, f in enumerate(feats)},
                           corr_with_5min=float(np.corrcoef(b15[1:], beta)[0, 1]),
                           decomposition_own_gradient=decomp(S15, b15[1:], allc, T.SYS_15),
                           transfer_auc_5min_model=float(roc_auc_score(S15.y, T.sig(S15.X @ b_full))))

# ---------------- R6 C2ST without latency and message count
R['R6_c2st'] = {}
for s in SYS:
    R['R6_c2st'][s] = dict(LR_all=c2st_auc(S, s, allc), LR_no_platform=c2st_auc(S, s, cols_style),
                           HGB_no_platform=c2st_auc(S, s, cols_style, 'HGB'))

# ---------------- R7 machine judge: latency-only rule and text-only refit
LLM = os.environ.get('LLMJSONL')
if LLM and os.path.exists(LLM):
    recs = [json.loads(l) for l in open(LLM, encoding='utf8') if l.strip()]
    lj = pd.DataFrame([r for r in recs if r.get('verdict') in ('A', 'B')])
    gpos = {gid: k for k, gid in enumerate(S.games)}
    lj = lj[lj.game_id.isin(gpos)].drop_duplicates('game_id'); kk = np.array([gpos[x] for x in lj.game_id])
    hl = S.cv.label.values[S.hum[kk]]; llm_correct = lj.verdict.values == hl
    lat = S.cv.log_latency.values
    la, lb = lat[S.A[kk]], lat[S.B[kk]]
    rule_pick_A = np.where(np.isnan(la) | np.isnan(lb), True, la >= lb)    # pick the slower witness as human
    rule_correct = np.where(rule_pick_A, 'A', 'B') == hl
    yl = (lj.verdict.values == 'A').astype(float)
    Xk = S.X[kk]; Xk_style = np.column_stack([Xk[:, 0], Xk[:, 1:][:, cols_style]])
    oofl = np.zeros(len(yl)); oofl_s = np.zeros(len(yl)); grp = S.inter[kk]
    for tr, te in GroupKFold(5).split(Xk, yl, grp):
        oofl[te] = T.sig(Xk[te] @ T.logit_fit(Xk[tr], yl[tr], ridge=1e-3))
        oofl_s[te] = T.sig(Xk_style[te] @ T.logit_fit(Xk_style[tr], yl[tr], ridge=1e-3))
    hum_correct = S.humwin[kk]
    R['R7_machine_judge'] = dict(n=int(len(kk)), judge_accuracy=float(llm_correct.mean()), human_accuracy=float(hum_correct.mean()),
                                 latency_rule_accuracy=float(rule_correct.mean()),
                                 latency_rule_agreement_with_judge=float(np.mean(np.where(rule_pick_A, 'A', 'B') == lj.verdict.values)),
                                 judge_verdict_cv_auc_all_features=float(roc_auc_score(yl, oofl)),
                                 judge_verdict_cv_auc_text_style_only=float(roc_auc_score(yl, oofl_s)),
                                 games_with_empty_conversation=int(np.isin(S.games[kk], list(empty_games)).sum()),
                                 judge_accuracy_excl_empty=float(llm_correct[~np.isin(S.games[kk], list(empty_games))].mean()),
                                 human_accuracy_excl_empty=float(hum_correct[~np.isin(S.games[kk], list(empty_games))].mean()))
    # interrogator-cluster bootstrap of the accuracy difference
    ints = np.unique(grp); pos = pd.Series(np.arange(len(grp))).groupby(grp).apply(list).to_dict(); db = []
    for _ in range(NB):
        ix = np.concatenate([pos[i] for i in rng.choice(ints, len(ints))]); db.append(llm_correct[ix].mean() - hum_correct[ix].mean())
    R['R7_machine_judge']['diff_ci_cluster'] = T.ci(db)
    # refusal-weight jump in the 300-game subset: leverage check
    R['R7_machine_judge']['games_with_any_refusal'] = int(np.sum((S.cv.refusal_rate.values[S.A[kk]] > 0) | (S.cv.refusal_rate.values[S.B[kk]] > 0)))

# ---------------- R8 score-divergence check with bins and clustering
def kl_sets(St, bvec, systems, K):
    sc = St.Z @ bvec; sh = sc[St.hum]; out = {}
    for s in systems:
        ss = sc[St.ai[St.sys == s]]; k = T.kl_on_s(sh, ss, K)
        out[s] = dict(kl=k['kl'], b=k['b_disc'], frontier_exact=k['frontier'], one_sided=(k['frontier'] if k['b_disc'] > 0 else 0.0),
                      bound=k['bound'], excess=k['kl'] - k['frontier'])
    return out
R['R8_divergence'] = {f'K{K}': kl_sets(S, beta, SYS, K) for K in (10, 20)}
exc = {s: [] for s in ['GPT-4.5-PERSONA', 'LLAMA-PERSONA']}
for _ in range(NB):
    ix = cluster_boot_idx(S, rng); bb = T.logit_fit(S.X[ix], S.y[ix])[1:]
    sub = type('S', (), {})(); sub.Z = S.Z; sub.sys = S.sys[ix]; sub.ai = S.ai[ix]; sub.hum = S.hum[ix]
    kk_ = kl_sets(sub, bb, list(exc), 10)
    for s in exc: exc[s].append(kk_[s]['excess'])
R['R8_divergence']['excess_ci_cluster_refit_rebin'] = {s: T.ci(v) for s, v in exc.items()}

# ---------------- R9 reasons with multiplicity adjustment
rc = T.rd(T.TT + '/data/reason_classifications_4o.csv'); scheme = T.rd(T.TT + '/data/3p_reason_scheme.csv')
scheme['class'] = scheme['class'].str.strip(); rc['class'] = rc['class'].astype(str).str.strip()
rc = rc[rc.game_id.isin(S.games)].merge(scheme[['class', 'category', 'short_name']], on='class', how='left')
outcome = pd.Series(S.humwin, index=S.games); gl = pd.DataFrame({'game_id': sorted(rc.game_id.unique())}); gl['ch'] = gl.game_id.map(outcome).astype(bool)
rows = []
for cat in rc.short_name.dropna().unique():
    ind = gl.game_id.isin(set(rc[rc.short_name == cat].game_id)).values; ch = gl.ch.values
    k1, n1 = int(ind[ch].sum()), int(ch.sum()); k0, n0 = int(ind[~ch].sum()), int((~ch).sum())
    tab = np.array([[k1, n1 - k1], [k0, n0 - k0]])
    pv = float(stats.fisher_exact(tab)[1]) if tab.min() < 5 else float(stats.chi2_contingency(tab)[1])
    rows.append(dict(cls=cat, share_chose_human=k1 / n1, share_chose_ai=k0 / n0, p=pv))
rr = pd.DataFrame(rows).sort_values('p').reset_index(drop=True); m_ = len(rr)
rr['p_bonf'] = np.minimum(rr.p * m_, 1); rr['p_holm'] = np.minimum(np.maximum.accumulate(rr.p * (m_ - np.arange(m_))), 1)
R['R9_reasons'] = dict(n_classes=m_, table=rr.to_dict('records'))

# ---------------- R10 15-minute count
R['R10_15min'] = dict(ex15)


def js(o):
    if isinstance(o, dict): return {str(k): js(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [js(v) for v in o]
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating, float)): o = float(o); return o if math.isfinite(o) else None
    if isinstance(o, np.ndarray): return js(o.tolist())
    if isinstance(o, np.bool_): return bool(o)
    return o
json.dump(js(R), open(os.path.join(OUTDIR, 'tt_revision.json'), 'w'), indent=1)
print(json.dumps(js(R), indent=1)[:20000])
