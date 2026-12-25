#!/usr/bin/env python3
"""Regenerate main manuscript Figures 1-4 from frozen release data using relative paths.

Usage:
    python code/revision/reproduce_figures.py

Writes Fig1-Fig4 (PDF and 300-dpi PNG) into outputs/figures/.
"""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy import optimize
from scipy.special import logsumexp, softmax
from scipy.stats import norm as _norm

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUT_FIG = ROOT / "outputs" / "figures"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "pdf.fonttype": 42,
})

W = 7.08  # Nature full-width ~180 mm in inches
ITEMS = [
    "cappun", "letin1a", "natchld", "premarsx", "teensex", "fefam",
    "fepresch", "spanking", "affrmact", "wrkwayup", "sexeduc", "happy",
]
GROUPS = [
    "republicans", "democrats", "white_evangelicals", "religious_nones",
    "black_americans", "women", "age65plus", "age18to29",
]
GEN = ["Haiku 4.5", "Sonnet 4.5", "Sonnet 4.6", "Opus 4.7", "Sonnet 5", "Haiku 5.5"]
SHORT_GEN = {
    "claude-haiku-4-5-20251001": "Haiku 4.5",
    "claude-sonnet-4-5-20250929": "Sonnet 4.5",
    "claude-sonnet-4-6": "Sonnet 4.6",
    "claude-opus-4-7": "Opus 4.7",
    "claude-sonnet-5": "Sonnet 5",
    "claude-haiku-5-5": "Haiku 5.5",
}
GMK = {"Haiku 4.5": "o", "Sonnet 4.5": "s", "Sonnet 4.6": "^", "Opus 4.7": "D", "Sonnet 5": "v", "Haiku 5.5": "P"}
IC = {"baseline": "#000000", "typical": "#D55E00", "believable": "#CC79A7", "heterogeneous": "#009E73"}
ILAB = {"baseline": "Baseline role-play", "typical": "Typical member", "believable": "Convince a judge", "heterogeneous": "Specific member"}
JC = {"Opus 5": "#0072B2", "Opus 4.8": "#D55E00"}
JM = {"Opus 5": "o", "Opus 4.8": "s"}


def panel_letter(ax, ch: str, dx: float = -0.18, dy: float = 1.08) -> None:
    ax.text(dx, dy, ch, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def finish(fig, name: str) -> None:
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT_FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def kl_div(a: np.ndarray, b: np.ndarray) -> float:
    m = a > 0
    return float((a[m] * np.log(a[m] / b[m])).sum())


def draw_fig1() -> None:
    def dnorm(mu: float, sd: float) -> np.ndarray:
        edges = np.r_[-np.inf, np.arange(1.5, 7.5), np.inf]
        v = np.diff(_norm.cdf(edges, mu, sd))
        return v / v.sum()

    p7 = dnorm(4.6, 1.2)
    pc7 = dnorm(4.6 - 1.2, 1.2)
    q7 = p7 * (p7 / pc7) ** 1.0
    q7 /= q7.sum()
    s7 = np.log(q7)
    mu7 = float(p7 @ s7)
    R7 = float(s7.max() - s7.min())
    Gam7 = float(s7.max() - mu7)
    Glo = float(mu7 - s7.min())

    def rate(p: np.ndarray, s: np.ndarray, b: float) -> float:
        lp = np.log(p)
        mu = p @ s
        if abs(b) < 1e-12:
            return 0.0
        f = lambda l: softmax(lp + l * s) @ s - mu - b
        lo, hi = (0.0, 1.0) if b > 0 else (-1.0, 0.0)
        while f(hi) < 0:
            hi *= 2
        while f(lo) > 0:
            lo *= 2
        lam = optimize.brentq(f, lo, hi, xtol=1e-12)
        return float(lam * b - logsumexp(lp + lam * (s - mu)))

    bb = np.linspace(-0.985 * Glo, 0.985 * Gam7, 400)
    Ib = np.array([rate(p7, s7, b) for b in bb])
    Vb = np.where(bb > 0, Ib, 0.0)
    XL, YL = (-1.75, 1.08), (-0.04, 1.9)
    m = bb > XL[0]

    p2 = np.array([0.8, 0.2])
    x = np.linspace(0.5, 0.995, 300)
    b2 = np.array([np.array([xi, 1 - xi]) @ np.log(p2) - p2 @ np.log(p2) for xi in x])
    kl2 = np.array([kl_div(np.array([xi, 1 - xi]), p2) for xi in x])

    betas = np.linspace(0, 8, 300)
    P = [q7 ** be / (q7 ** be).sum() for be in betas]
    sb = np.array([pp @ s7 - mu7 for pp in P])
    sk = np.array([kl_div(pp, p7) for pp in P])
    mm_ = sb > XL[0]

    fig, axs = plt.subplots(1, 3, figsize=(W, 2.5), gridspec_kw={"wspace": 0.45})
    ax = axs[0]; panel_letter(ax, "a")
    ax.plot(bb[m], Vb[m], color="k", lw=1.4, label="Frontier $V(b)$")
    ax.plot(bb[m & (bb < 0)], Ib[m & (bb < 0)], color="k", lw=1.0, ls="--", label="Exact-shift rate $I(b)$")
    ax.plot(bb[m], 2 * bb[m] ** 2 / R7 ** 2, color="0.45", lw=1.0, ls=":", label="Bound $2b^2/R^2$")
    ax.plot(Gam7, -np.log(p7[np.argmax(s7)]), "o", color="k", ms=3.5)
    ax.axvline(0, color="0.6", lw=0.5)
    ax.set_xlabel("Believability gain, $b$")
    ax.set_ylabel("KL($\\pi\\Vert p$) (nats)")
    ax.set_title("Passing costs fidelity", loc="left")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.0), handlelength=1.8, borderaxespad=0.1)
    ax.set_xlim(*XL); ax.set_ylim(*YL)
    ax.text(-1.05, 0.95, "distance,\nnot price", fontsize=7, color="0.35", ha="center")

    ax = axs[1]; panel_letter(ax, "b")
    ax.plot(x, b2, color="#0072B2", lw=1.3)
    ax.plot(x, -kl2, color="#E69F00", lw=1.3)
    ax.axvline(0.8, color="0.5", lw=0.6, ls=":")
    ax.axhline(0, color="0.6", lw=0.5)
    ax.text(0.808, -0.405, "real members", fontsize=7, color="0.35", va="bottom", ha="left", rotation=90)
    ax.text(0.51, 0.25, "fixed score $\\alpha\\log p$", color="#0072B2", ha="left", va="top", fontsize=7.5)
    ax.text(0.61, -0.41, "score plus\nentropy", color="#9A6A00", ha="left", va="bottom", fontsize=7.5)
    ax.set_xlabel("Share of the common answer, $\\pi(A)$")
    ax.set_ylabel("Gain over real members (nats)")
    ax.set_title("Calibration rewards collapse", loc="left")
    ax.set_ylim(-0.42, 0.27); ax.set_xlim(0.49, 1.0)

    ax = axs[2]; panel_letter(ax, "c")
    ax.plot(bb[m], Vb[m], color="k", lw=1.4)
    ax.plot(bb[m & (bb < 0)], Ib[m & (bb < 0)], color="k", lw=1.0, ls="--")
    ax.plot(sb[mm_], sk[mm_], color="#CC79A7", lw=1.3)
    ax.text(0.62, 1.62, "sharpening\n$\\pi\\propto q^{\\beta}$", color="#A0527F", fontsize=7.5, ha="right")
    for pi0 in [np.full(7, 1 / 7), q7 ** 4 / (q7 ** 4).sum()]:
        tt = np.linspace(0, 1, 60)
        pts = [(1 - t) * pi0 + t * p7 for t in tt]
        X = np.array([pp @ s7 - mu7 for pp in pts])
        Y = np.array([kl_div(pp, p7) for pp in pts])
        k = X > XL[0]
        ax.plot(X[k], Y[k], color="#009E73", lw=1.2)
        ax.annotate("", xy=(X[44], Y[44]), xytext=(X[38], Y[38]),
                    arrowprops=dict(arrowstyle="-|>", color="#009E73", lw=1.0, mutation_scale=8))
    ax.text(-1.0, 1.05, "mixing with\nreal members", color="#007A5A", fontsize=7.5, ha="center")
    ax.axvline(0, color="0.6", lw=0.5)
    ax.set_xlabel("Believability gain, $b$")
    ax.set_ylabel("KL($\\pi\\Vert p$) (nats)")
    ax.set_title("Repair raises $b$ only from below", loc="left")
    ax.set_xlim(*XL); ax.set_ylim(*YL)
    finish(fig, "Fig1")


def draw_fig2() -> None:
    TT = json.loads((DATA / "results_revision" / "tt_revision.json").read_text(encoding="utf-8"))
    TO = json.loads((DATA / "results_original" / "tt_results.json").read_text(encoding="utf-8"))
    SYS = ["GPT-4.5-PERSONA", "LLAMA-PERSONA", "GPT-4.5-NO-PERSONA", "LLAMA-NO-PERSONA", "GPT-4o-NO-PERSONA", "ELIZA"]
    SL_ = {
        "GPT-4.5-PERSONA": "GPT-4.5 persona", "LLAMA-PERSONA": "LLaMa persona",
        "GPT-4.5-NO-PERSONA": "GPT-4.5 no persona", "LLAMA-NO-PERSONA": "LLaMa no persona",
        "GPT-4o-NO-PERSONA": "GPT-4o no persona", "ELIZA": "ELIZA", "GPT-5-PERSONA": "GPT-5 persona",
    }
    SC_ = {
        "GPT-4.5-PERSONA": "#CC79A7", "LLAMA-PERSONA": "#E69F00", "GPT-4.5-NO-PERSONA": "#0072B2",
        "LLAMA-NO-PERSONA": "#56B4E9", "GPT-4o-NO-PERSONA": "#009E73", "ELIZA": "#666666", "GPT-5-PERSONA": "#A0527F",
    }
    rows = [(s, "5 min", TT["R1_paired_main"][s], TO["c_believability_fidelity"][s]["c2st_auc_LR"]) for s in SYS]
    rows += [(s, "15 min", TT["R1_paired_15"][s], TO["f_replication"]["types"][s]["c2st_auc_LR"]) for s in ["GPT-5-PERSONA", "LLAMA-PERSONA", "ELIZA"]]
    pt = TO["c_believability_fidelity"]
    bs = TO["g_llm_judge"]["by_system"]
    YLIM = (-9.2, 0.6)

    fig = plt.figure(figsize=(6.85, 2.75))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.0, 1.0], wspace=0.95)
    ax = fig.add_subplot(gs[0]); panel_letter(ax, "a", dx=-0.64)
    ylab = []
    for i, (s, d, r, auc) in enumerate(rows):
        y = -i - (0.6 if d == "15 min" else 0)
        lo, hi = r["ci_cluster"]
        mk = "o" if d == "5 min" else "s"
        ax.errorbar(r["ai_judged_human"], y, xerr=[[r["ai_judged_human"] - lo], [hi - r["ai_judged_human"]]],
                    fmt=mk, color=SC_[s], mfc=SC_[s] if d == "5 min" else "white", ms=4.5, elinewidth=1, capsize=0)
        ax.text(1.08, y, f"{auc:.2f}" if auc < 0.995 else f"{auc:.3f}", transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=7)
        ylab.append((y, SL_[s] + (" (15 min)" if d == "15 min" else "")))
    ax.text(1.10, 0.75, "Classifier\nAUC", transform=ax.get_yaxis_transform(), va="bottom", ha="left", fontsize=7)
    ax.axvline(0.5, color="0.5", lw=0.6, ls="--")
    ax.set_yticks([y for y, _ in ylab]); ax.set_yticklabels([l for _, l in ylab]); ax.set_ylim(*YLIM)
    ax.set_xlim(0, 1); ax.set_xlabel("Chosen as human over its\npaired human witness")
    ax.set_title("Passing, yet separable", loc="left")

    ax = fig.add_subplot(gs[1]); panel_letter(ax, "b", dx=-0.2)
    for i, s in enumerate(SYS):
        v = pt[s]
        ax.barh(-i + 0.18, v["par"], 0.34, color=SC_[s])
        ax.barh(-i - 0.18, v["orth"], 0.34, color="white", edgecolor=SC_[s], hatch="////", lw=0.6)
        lo, hi = v["par_ci"]; ax.plot([lo, hi], [-i + 0.18] * 2, color="k", lw=0.8)
    ax.axvline(0, color="0.4", lw=0.6)
    ax.set_yticks(-np.arange(6)); ax.set_yticklabels([]); ax.set_ylim(*YLIM)
    ax.set_xlabel("Deviation from human witnesses (s.d.)")
    ax.legend(handles=[
        plt.Rectangle((0, 0), 1, 1, color="0.3", label="Along audience gradient"),
        plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="0.3", hatch="////", label="Orthogonal remainder"),
    ], frameon=False, loc="lower left", bbox_to_anchor=(0.02, 0.0), fontsize=7, borderaxespad=0.1)
    ax.set_title("Persona moves along the cue", loc="left"); ax.set_xlim(-2.6, 4.6)

    ax = fig.add_subplot(gs[2]); panel_letter(ax, "c", dx=-0.2)
    for i, s in enumerate(SYS):
        v = bs[s]
        ax.plot([v["human_ai_win_rate"], v["llm_ai_win_rate"]], [-i, -i], color="0.75", lw=1.2, zorder=1)
        ax.errorbar(v["human_ai_win_rate"], -i + 0.12, xerr=[[v["human_ai_win_rate"] - v["human_ci"][0]], [v["human_ci"][1] - v["human_ai_win_rate"]]],
                    fmt="o", color="k", ms=4, elinewidth=0.8, zorder=2)
        ax.errorbar(v["llm_ai_win_rate"], -i - 0.12, xerr=[[v["llm_ai_win_rate"] - v["llm_ci"][0]], [v["llm_ci"][1] - v["llm_ai_win_rate"]]],
                    fmt="D", color="#0072B2", ms=3.8, elinewidth=0.8, zorder=2)
    ax.axvline(0.5, color="0.5", lw=0.6, ls="--")
    ax.set_yticks(-np.arange(6)); ax.set_yticklabels([]); ax.set_ylim(*YLIM); ax.set_xlim(-0.02, 1)
    ax.set_xlabel("AI witness chosen as human\n(same 300 games)")
    g = TO["g_llm_judge"]
    ax.legend(handles=[
        Line2D([], [], marker="o", ls="", color="k", ms=4, label=f"Interrogators\n({100 * g['human_accuracy_same_games']:.1f}% correct)"),
        Line2D([], [], marker="D", ls="", color="#0072B2", ms=3.8, label=f"Model judge\n({100 * g['llm_accuracy']:.1f}% correct)"),
    ], frameon=False, loc="lower left", bbox_to_anchor=(0.02, 0.0), borderaxespad=0.1, labelspacing=0.5)
    ax.set_title("A model judge disagrees", loc="left")
    finish(fig, "Fig2")


def draw_fig3() -> None:
    cells = pd.read_csv(DATA / "results_revision" / "cells.csv")
    c1 = cells[cells["temp"] == "T1"].copy()
    fc = pd.read_csv(DATA / "results_revision" / "frontier_cells_all_judges.csv")
    fb = fc[(fc["temp"] == "T1") & (fc["b"] > 0)].copy()
    rv = json.loads((DATA / "results_revision" / "revision_results.json").read_text(encoding="utf-8"))

    A = c1.groupby(["model", "interv"])[["AUC_claude-opus-5", "AUC_claude-opus-4-8"]].mean().reset_index()
    labs = ["Identical profile\n(same vector)", "Identical profile\n(regression)", "Nearest neighbour\n+1 answer", "Batch position\n+1"]

    fig = plt.figure(figsize=(7.45, 2.65))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.05], wspace=0.94)
    ax = fig.add_subplot(gs[0]); panel_letter(ax, "a")
    for r in A.itertuples():
        ax.plot(getattr(r, "_3"), getattr(r, "_4"), marker=GMK[r.model], color=IC[r.interv], ms=4.2, ls="", mec="white", mew=0.3)
    ax.errorbar(0.158, 0.616, xerr=[[0.158 - 0.138], [0.177 - 0.158]], yerr=[[0.616 - 0.584], [0.646 - 0.616]],
                fmt="none", ecolor="k", elinewidth=1.3, zorder=5)
    ax.axhline(0.5, color="0.5", lw=0.6, ls="--"); ax.axvline(0.5, color="0.5", lw=0.6, ls="--")
    ax.set_xlim(0, 0.56); ax.set_ylim(0.42, 0.8)
    ax.set_xlabel("Win rate vs real, Opus 5"); ax.set_ylabel("Win rate vs real, Opus 4.8")
    ax.text(0.545, 0.505, "real\nmembers", fontsize=7, color="0.4", va="bottom", ha="right")
    ax.set_title("Judges place proxies apart", loc="left")
    h_iv = [Line2D([], [], marker="o", ls="", color=IC[k], ms=3.8, label=ILAB[k]) for k in ["baseline", "typical", "believable", "heterogeneous"]]
    h_gen = [Line2D([], [], marker=GMK[g], ls="", color="0.3", ms=3.5, label=g) for g in GEN]
    l1 = ax.legend(handles=h_iv, frameon=False, loc="upper right", fontsize=6.5, handletextpad=0.1, borderaxespad=0.1, labelspacing=0.2)
    ax.add_artist(l1)
    ax.legend(handles=h_gen, frameon=False, loc="lower left", ncol=2, fontsize=6.5, handletextpad=0.1, columnspacing=0.5, borderaxespad=0.1, labelspacing=0.2)

    ax = fig.add_subplot(gs[1]); panel_letter(ax, "b")
    for j in ["Opus 4.8", "Opus 5"]:
        s_ = fb[fb["judge"] == j]
        ax.scatter(s_["b"], 100 * s_["eff_rev"], s=9 if j == "Opus 4.8" else 24, marker=JM[j],
                   facecolor=JC[j] if j == "Opus 4.8" else "white", edgecolor=JC[j], lw=0.7,
                   alpha=0.75 if j == "Opus 4.8" else 1, label=f"{j} ({len(s_)} cells)")
    med = 100 * fb[fb["judge"] == "Opus 4.8"]["eff_rev"].median()
    ax.axhline(med, color=JC["Opus 4.8"], lw=0.8, ls=":", label=f"Opus 4.8 median ({med:.1f}%)")
    ax.axhline(100, color="k", lw=0.9); ax.text(0.01, 97, "at the frontier", fontsize=7, va="top")
    ax.set_ylim(0, 105); ax.set_xlim(0, fb["b"].max() * 1.04)
    ax.set_xlabel("Believability gain, $b$ (logit)"); ax.set_ylabel("Efficiency, $V(b)$/KL (%)")
    ax.set_title("Far above the minimum", loc="left")
    ax.legend(frameon=False, loc="upper left", borderaxespad=0.1, handletextpad=0.2, fontsize=6.3, bbox_to_anchor=(0.03, 0.87))

    ax = fig.add_subplot(gs[2]); panel_letter(ax, "c", dx=-0.52)
    for jx, j in enumerate(["Opus 5", "Opus 4.8"]):
        w = rv["batch_context"][j]
        vals = [(w["mean_diff"], *w["ci"]), w["FE"]["has_dup"], w["FE"]["min_ham_c"], w["FE"]["pos"]]
        for i, (e, lo, hi) in enumerate(vals):
            y = -i + (0.13 if jx == 0 else -0.13)
            ax.errorbar(e, y, xerr=[[e - lo], [hi - e]], fmt=JM[j], color=JC[j], ms=3.8, elinewidth=1, capsize=0, label=j if i == 0 else None)
    ax.axvline(0, color="0.4", lw=0.6, ls="--")
    ax.set_yticks(-np.arange(4)); ax.set_yticklabels(labs)
    ax.set_xlabel("Change in judge logit"); ax.set_ylim(-3.6, 0.5)
    ax.legend(frameon=False, loc="lower left", borderaxespad=0.1, handletextpad=0.2)
    ax.set_title("Ratings depend on the batch", loc="left")
    finish(fig, "Fig3")


def draw_fig4() -> None:
    cells = pd.read_csv(DATA / "results_revision" / "cells.csv")
    base = cells[(cells["temp"] == "T1") & (cells["interv"] == "baseline")].copy()
    kd = pd.read_csv(DATA / "results_revision" / "knowdo.csv").set_index("model").loc[GEN]
    pe_bg = pd.read_csv(DATA / "results_revision" / "prompt_effects_between_generator.csv")
    pe_by = pd.read_csv(DATA / "results_revision" / "prompt_effects_by_generator.csv")
    design = json.loads((DATA / "analysis_inputs" / "design.json").read_text(encoding="utf-8"))
    gss = json.loads((DATA / "analysis_inputs" / "gss_groups.json").read_text(encoding="utf-8"))
    opts = {k: design["ITEM_TEXT"][k][1] for k in ITEMS}
    prof = pd.read_csv(DATA / "analysis_inputs" / "profiles.csv")
    ar = json.loads((DATA / "results_original" / "analysis_results.json").read_text(encoding="utf-8"))

    # Recompute item-centred means for panel b
    base_px = prof[(prof["source"] == "proxy") & (prof["interv"] == "baseline") & (prof["temp"] == "T1")]
    TRUEM = np.zeros((len(GROUPS), len(ITEMS)))
    PM = np.zeros((len(GROUPS), len(ITEMS)))
    for gi, g in enumerate(GROUPS):
        for ki, item in enumerate(ITEMS):
            cats = opts[item]
            vals = np.linspace(0.0, 1.0, len(cats))
            TRUEM[gi, ki] = float(np.asarray(gss["groups"][g]["p"][item], dtype=float) @ vals)
            gm = []
            for m in SHORT_GEN:
                sub = base_px[(base_px["model"] == m) & (base_px["group"] == g)]
                cnts = np.array([(sub[item] == c).sum() for c in cats], dtype=float)
                gm.append(float((cnts / cnts.sum()) @ vals))
            PM[gi, ki] = float(np.mean(gm))
    xt = TRUEM - TRUEM.mean(0, keepdims=True)
    yp = PM - PM.mean(0, keepdims=True)
    sl = float((xt * yp).sum() / (xt * xt).sum())
    lim = float(np.abs(np.r_[xt.ravel(), yp.ravel()]).max() * 1.05)
    xx = np.array([-lim, lim])

    # Noise floor summary for panel a
    nf = ar["noise_floor"]
    fig = plt.figure(figsize=(W, 4.9))
    G = fig.add_gridspec(2, 2, width_ratios=[1.2, 1], height_ratios=[1, 1], wspace=0.42, hspace=0.62)
    ga = G[0, 0].subgridspec(1, 3, wspace=0.75)
    axa = [fig.add_subplot(ga[i]) for i in range(3)]
    for k, (ax, met, lab) in enumerate(zip(axa, ["TV", "Hratio", "unique"], ["Mean TV", "Entropy ratio", "Unique profiles"])):
        # Use archived group-level noise-floor 2.5% and 97.5% percentiles
        q_lo = float(np.mean([nf[g][met]["q2.5"] for g in GROUPS]))
        q_hi = float(np.mean([nf[g][met]["q97.5"] for g in GROUPS]))
        q_med = float(np.mean([nf[g][met]["mean"] for g in GROUPS]))
        ax.plot([0, 0], [q_lo, q_hi], color="0.4", lw=1.0)
        ax.plot([-0.22, 0.22], [q_med, q_med], color="k", lw=1.2)
        v = base[met].values
        xj = 1 + np.random.default_rng(k).uniform(-0.22, 0.22, len(v))
        ax.scatter(xj, v, s=6, color="k", alpha=0.55, lw=0)
        ax.plot([0.72, 1.28], [np.median(v)] * 2, color="k", lw=1.2)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Real\n25", "Proxy"], fontsize=7)
        ax.set_xlim(-0.55, 1.5); ax.set_ylim(0, 1.05 if met != "TV" else 0.62)
        ax.set_title(lab, loc="left", fontsize=7.5)
    panel_letter(axa[0], "a", dx=-0.9, dy=1.08)
    axa[0].set_ylabel("Per-item value")

    ax = fig.add_subplot(G[0, 1]); panel_letter(ax, "b")
    ax.scatter(xt.ravel(), yp.ravel(), s=10, color="k", lw=0, alpha=0.6)
    ax.plot(xx, xx, color="0.5", lw=0.8, ls="--"); ax.plot(xx, sl * xx, color="k", lw=1.0)
    ax.text(0.97, 0.05, f"proxy slope {sl:.2f}\nreal samples of 25: 1.00", transform=ax.transAxes, ha="right", va="bottom", fontsize=7)
    ax.set_xlim(-lim / 2.1, lim / 2.1); ax.set_ylim(-lim, lim)
    ax.set_xlabel("Real group mean (item-centred)"); ax.set_ylabel("Proxy group mean (item-centred)")
    ax.set_title("Group differences exaggerated", loc="left")

    gc = G[1, 0].subgridspec(1, 2, wspace=0.12)
    axc = [fig.add_subplot(gc[i]) for i in range(2)]
    KC = {"elic": ("#009E73", "o", "Stated"), "sharp": ("#E69F00", "s", "Stated,\nsharpened\n(left)"), "gen": ("#000000", "D", "Sampled")}
    for ax, (met, lab, ref) in zip(axc, [("slope", "Exaggeration slope", 1.0), ("Hratio", "Entropy ratio", 1.0)]):
        for i, gname in enumerate(GEN):
            keys = ["elic", "sharp", "gen"] if met == "slope" else ["elic", "gen"]
            vals = [kd.loc[gname, f"{k}_{met}"] for k in keys]
            if met == "slope":
                ax.plot([min(vals), max(vals)], [-i, -i], color="0.8", lw=1.4, zorder=1)
            for k_, v_ in zip(keys, vals):
                ax.plot(v_, -i, marker=KC[k_][1], color=KC[k_][0], ms=4.2, ls="", zorder=2)
        ax.axvline(ref, color="0.5", lw=0.6, ls="--")
        ax.set_yticks(-np.arange(6)); ax.set_ylim(-5.6, 0.6)
        ax.set_yticklabels(GEN if met == "slope" else [])
        ax.set_xlabel(lab)
    axc[1].set_xlim(0, 1.25)
    panel_letter(axc[0], "c", dx=-0.5, dy=1.06)
    axc[0].set_title("Stated vs sampled distributions", loc="left")
    axc[1].legend(handles=[Line2D([], [], marker=KC[k][1], color=KC[k][0], ls="", ms=4.2, label=KC[k][2]) for k in KC],
                  frameon=False, loc="center", fontsize=6.3, borderaxespad=0.0, handletextpad=0.15, labelspacing=0.6, bbox_to_anchor=(0.55, 0.50))

    gd = G[1, 1].subgridspec(1, 2, wspace=0.12)
    axd = [fig.add_subplot(gd[i]) for i in range(2)]
    IVS = ["typical", "believable", "heterogeneous"]
    for ax, (met, lab) in zip(axd, [("TV", "$\\Delta$ mean TV"), ("slope", "$\\Delta$ slope")]):
        for yi, iv in enumerate(IVS):
            r = pe_bg[(pe_bg["interv"] == iv) & (pe_bg["metric"] == met)].iloc[0]
            rby = pe_by[(pe_by["interv"] == iv) & (pe_by["metric"] == met)].iloc[0]
            ax.errorbar(r["mean"], -yi, xerr=[[r["mean"] - r["between_gen_lo"]], [r["between_gen_hi"] - r["mean"]]],
                        fmt="o", color=IC[iv], ms=4.5, elinewidth=1.1, capsize=0, zorder=3)
            for gname in GEN:
                ax.plot(float(rby[gname]), -yi - 0.28, marker=GMK[gname], color=IC[iv], ms=3.2, ls="", mfc="none", mew=0.7)
        ax.axvline(0, color="0.5", lw=0.6, ls="--")
        ax.set_yticks(-np.arange(3)); ax.set_ylim(-2.6, 0.5)
        ax.set_yticklabels(["Typical\nmember", "Convince\na judge", "Specific\nmember"] if met == "TV" else [])
        ax.set_xlabel(lab); ax.xaxis.set_major_locator(mticker.MaxNLocator(3))
    panel_letter(axd[0], "d", dx=-0.62, dy=1.06)
    axd[0].set_title("Prompts change little", loc="left")
    finish(fig, "Fig4")


def main() -> None:
    draw_fig1()
    draw_fig2()
    draw_fig3()
    draw_fig4()
    print(f"Regenerated Fig1-Fig4 (PDF and PNG) in {OUT_FIG}")


if __name__ == "__main__":
    main()
