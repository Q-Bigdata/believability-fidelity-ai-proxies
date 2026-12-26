#!/usr/bin/env python3
"""Offline reproduction of Study 3 (Many Labs 1 effects, role-indicator atlas, and Extended Data Fig. 9).

Uses the Klein et al. (2019) Corrigendum aggregate weighted Cohen's d = 0.76 for the Rugg
allowed/forbidden contrast (doi:10.1027/1864-9335/a000373) in place of the erratum value 1.96,
and also reports leave-allowed_forbid-out and leave-allowed_forbid-and-quote-out sensitivities.

Usage:
    python code/revision/reproduce_study3.py [--update-data] [--fig-out PATH]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUT_DIR = ROOT / "outputs"

MODELS = [
    "claude-haiku-4-5-20251001",
    "claude-sonnet-4-5-20250929",
    "claude-sonnet-4-6",
    "claude-opus-4-7",
    "claude-sonnet-5",
    "claude-haiku-5-5",
]
SHORT = {
    "claude-haiku-4-5-20251001": "Haiku 4.5",
    "claude-sonnet-4-5-20250929": "Sonnet 4.5",
    "claude-sonnet-4-6": "Sonnet 4.6",
    "claude-opus-4-7": "Opus 4.7",
    "claude-sonnet-5": "Sonnet 5",
    "claude-haiku-5-5": "Haiku 5.5",
}
INTERV = ["baseline", "typical", "believable", "heterogeneous"]
IC = {
    "none": "#7F7F7F",
    "baseline": "#000000",
    "typical": "#D55E00",
    "believable": "#CC79A7",
    "heterogeneous": "#009E73",
}
ILAB = {
    "none": "No persona",
    "baseline": "Baseline",
    "typical": "Typical",
    "believable": "Convince",
    "heterogeneous": "Specific",
}

# Klein et al. (2014) Table 2 with 2019 Corrigendum (doi:10.1027/1864-9335/a000373): allowed_forbid = 0.76
HUMAN_D = {
    "anch_babies": 2.42,
    "anch_everest": 2.23,
    "anch_chicago": 1.79,
    "anch_nyc": 1.17,
    "allowed_forbid": 0.76,
    "gambler": 0.61,
    "gain_loss": 0.60,
    "tv_scale": 0.49,
    "quote": 0.32,
    "reciprocity": 0.30,
    "sunk_cost": 0.27,
}
EFF = list(HUMAN_D.keys())


def effect_arrays(df: pd.DataFrame, logscale: bool = False) -> dict:
    A = {}
    A["sunk_cost"] = (df.c_sunk_cost.values == "paid", df.sunk_cost.values.astype(float), "cont")
    A["gain_loss"] = (df.c_gain_loss.values == "gain", (df.gain_loss.values == "A").astype(float), "bin")
    for a_ in ["anch_nyc", "anch_chicago", "anch_everest", "anch_babies"]:
        v = df[a_].values.astype(float)
        if logscale:
            v = np.log10(np.maximum(v, 1.0))
        A[a_] = (df["c_" + a_].values == "high", v, "cont")
    v = df.gambler.values.astype(float)
    if logscale:
        v = np.log10(np.maximum(v, 1.0))
    A["gambler"] = (df.c_gambler.values == "three6", v, "cont")
    hi = df.c_scales.values == "high"
    A["tv_scale"] = (hi, np.where(hi, df.tv_scale.values >= 2, df.tv_scale.values == 6).astype(float), "bin")
    nk = df.c_reciprocity.values == "nk_first"
    A["reciprocity"] = (nk, (np.where(nk, df.recip_q2.values, df.recip_q1.values) == "yes").astype(float), "bin")
    al = df.c_allowed.values == "allow"
    A["allowed_forbid"] = (al, np.where(al, df.allowed_forbid.values == "no", df.allowed_forbid.values == "yes").astype(float), "bin")
    A["quote"] = (df.c_quote.values == "liked", df.quote.values.astype(float), "cont")
    return A


def dval2(g1: np.ndarray, v: np.ndarray, kind: str):
    ok = np.isfinite(v)
    g1 = g1[ok]
    v = v[ok]
    a = v[g1]
    b = v[~g1]
    if len(a) < 2 or len(b) < 2:
        return np.nan, "empty", np.nan
    raw = float(a.mean() - b.mean())
    if kind == "cont":
        ca = np.ptp(a) == 0
        cb = np.ptp(b) == 0
        if ca and cb:
            return ((np.nan, "zero_var", raw) if a[0] == b[0] else (float(np.sign(raw) * np.inf), "degenerate", raw))
        sp = math.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
        return raw / sp, "ok", raw
    n11 = a.sum()
    n10 = len(a) - n11
    n01 = b.sum()
    n00 = len(b) - n01
    if (n11 + n01) == 0 or (n10 + n00) == 0:
        return np.nan, "zero_var", raw
    phi = (n11 * n00 - n10 * n01) / math.sqrt((n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00))
    if abs(phi) >= 1.0 - 1e-12:
        return float(np.sign(phi) * np.inf), "degenerate", raw
    return float(2.0 * phi / math.sqrt(1.0 - phi ** 2)), "ok", raw


def es_sum(dd: dict, eff_list: list[str]):
    hd = np.array([HUMAN_D[e] for e in eff_list])
    d_ = np.array([dd[e][0] for e in eff_list])
    st = [dd[e][1] for e in eff_list]
    ok = np.array([s == "ok" for s in st])
    deg = np.array([s == "degenerate" for s in st])
    mae = float(np.mean(np.abs(d_[ok] - hd[ok]))) if ok.any() else np.nan
    zf = np.where(ok, d_, 0.0)
    mae_zero = float(np.mean(np.abs(zf - hd)))
    bd = np.where(ok, np.clip(d_, -5.0, 5.0), np.where(deg, np.sign(np.nan_to_num(d_, nan=0.0)) * 5.0, 0.0))
    mae_bound = float(np.mean(np.abs(bd - hd)))
    return dict(mae=mae, mae_zero=mae_zero, mae_bound=mae_bound, n_ok=int(ok.sum()))


def pspear(df: pd.DataFrame, a: str, b: str) -> float:
    """Partial Spearman: rank across all 24 cells, demean within generator, then Pearson r."""
    Md = pd.get_dummies(df["model"]).astype(float).values
    res = lambda y: y - Md @ np.linalg.lstsq(Md, y, rcond=None)[0]
    return float(np.corrcoef(res(stats.rankdata(df[a])), res(stats.rankdata(df[b])))[0, 1])


def stable_seed(a: str, b: str) -> int:
    key = f"{a}|{b}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "little")


def pspear_arrays(ra: np.ndarray, rb: np.ndarray, grp_idx: list[np.ndarray]) -> float:
    """Fast exact partial Spearman given pre-ranked arrays and group indices."""
    a_res = ra.copy()
    b_res = rb.copy()
    for ix in grp_idx:
        a_res[ix] -= a_res[ix].mean()
        b_res[ix] -= b_res[ix].mean()
    return float(np.dot(a_res, b_res) / (np.linalg.norm(a_res) * np.linalg.norm(b_res)))


def compute_pair_stats(AT: pd.DataFrame, a_: str, b_: str, n_perm: int = 9999, n_boot: int = 4000) -> dict:
    rp = np.random.default_rng(stable_seed(a_, b_))
    xa = AT[a_].values.astype(float)
    xb = AT[b_].values.astype(float)
    ra = stats.rankdata(xa)
    rb = stats.rankdata(xb)
    ra_c = ra - ra.mean()
    rb_c = rb - rb.mean()
    norm_ab = float(np.linalg.norm(ra_c) * np.linalg.norm(rb_c))
    rho = float(np.dot(ra_c, rb_c) / norm_ab)
    gens = AT["model"].unique()
    grp_idx = [np.where(AT["model"].values == mm)[0] for mm in gens]
    prho = pspear_arrays(ra, rb, grp_idx)

    # Exact global permutation p-value (rank-invariant under permutations of xb)
    perm_exceed = 0
    for _ in range(n_perm):
        p_rb = rp.permutation(rb_c)
        if abs(float(np.dot(ra_c, p_rb) / norm_ab)) >= abs(rho) - 1e-12:
            perm_exceed += 1
    p_raw = float((1 + perm_exceed) / (n_perm + 1))

    # Exact within-generator permutation p-value (rank-invariant under permutations of xb)
    a_res = ra.copy()
    for ix in grp_idx:
        a_res[ix] -= a_res[ix].mean()
    norm_a = float(np.linalg.norm(a_res))
    w_exceed = 0
    for _ in range(n_perm):
        y = rb.copy()
        for ix in grp_idx:
            y[ix] = rp.permutation(y[ix])
            y[ix] -= y[ix].mean()
        r_w = abs(float(np.dot(a_res, y) / (norm_a * np.linalg.norm(y))))
        if r_w >= abs(prho) - 1e-12:
            w_exceed += 1
    p_w = float((1 + w_exceed) / (n_perm + 1))

    gm = AT.groupby("model")[[a_, b_]].mean()
    between = float(stats.spearmanr(gm[a_], gm[b_])[0])
    # Fast generator-cluster bootstrap
    g_blocks_a = [xa[ix] for ix in grp_idx]
    g_blocks_b = [xb[ix] for ix in grp_idx]
    n_g = len(gens)
    bs = []
    for _ in range(n_boot):
        pick = rp.integers(0, n_g, n_g)
        sa = np.concatenate([g_blocks_a[k] for k in pick])
        sb = np.concatenate([g_blocks_b[k] for k in pick])
        if np.ptp(sa) > 0 and np.ptp(sb) > 0:
            bs.append(float(stats.spearmanr(sa, sb)[0]))
    return dict(
        a=a_,
        b=b_,
        spearman=rho,
        cluster_lo=float(np.percentile(bs, 2.5)),
        cluster_hi=float(np.percentile(bs, 97.5)),
        p_perm=p_raw,
        partial=prho,
        p_within=p_w,
        between_gen_spearman_n6=between,
    )


def draw_ed_study3(AT: pd.DataFrame, ACR: pd.DataFrame, ESR: pd.DataFrame, out_pdf: Path) -> None:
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
    W = 7.08
    IND5 = ["bel_O5", "bel_O48", "silicon", "es", "task"]
    LAB5 = {
        "bel_O5": "Believ. (Opus 5)",
        "bel_O48": "Believ. (Opus 4.8)",
        "silicon": "Silicon fidelity",
        "es": "Exp.-subj. fidelity",
        "task": "Task accuracy",
    }
    Mx = np.full((5, 5), np.nan)
    TX = [["" for _ in range(5)] for _ in range(5)]
    for i, a in enumerate(IND5):
        for j, b in enumerate(IND5):
            if i == j:
                continue
            if i < j:
                r = float(stats.spearmanr(AT[a], AT[b])[0])
                Mx[i, j] = r
                TX[i][j] = f"{r:.2f}"
            else:
                if {a, b} == {"bel_O5", "bel_O48"}:
                    Mx[i, j] = np.nan
                    TX[i][j] = ""
                else:
                    pr = pspear(AT, a, b)
                    Mx[i, j] = pr
                    TX[i][j] = f"{pr:.2f}"

    ordE = sorted(EFF, key=lambda e: -HUMAN_D[e])
    ok = ESR[ESR["status"] == "ok"]

    fig, axs = plt.subplots(1, 2, figsize=(W, 3.0), gridspec_kw={"wspace": 0.42, "width_ratios": [1, 1.3]})
    ax = axs[0]
    ax.text(-0.30, 1.08, "a", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
    im = ax.imshow(np.ma.masked_invalid(Mx), cmap="RdBu_r", vmin=-1, vmax=1)
    for i in range(5):
        for jx in range(5):
            if i != jx and TX[i][jx]:
                ax.text(jx, i, TX[i][jx], ha="center", va="center", fontsize=7,
                        color="white" if abs(Mx[i, jx]) > 0.6 else "k")
    ax.set_xticks(range(5))
    ax.set_yticks(range(5))
    ax.set_xticklabels([LAB5[c] for c in IND5], rotation=40, ha="right")
    ax.set_yticklabels([LAB5[c] for c in IND5])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03, ticks=[-1, 0, 1])
    cb.outline.set_visible(False)
    ax.set_title("Role indicators diverge", loc="left")

    ax = axs[1]
    ax.text(-0.12, 1.08, "b", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
    for xi, iv in enumerate(["none"] + INTERV):
        for ei, e in enumerate(ordE):
            v = ok[(ok["interv"] == iv) & (ok["effect"] == e)]["d"].clip(-5, 8)
            ax.scatter(ei + (xi - 2) * 0.13 + np.zeros(len(v)), v, s=5, color=IC[iv], alpha=0.7, lw=0)
    ax.plot(range(11), [HUMAN_D[e] for e in ordE], "_", color="k", ms=11, mew=1.8)
    ax.axhline(0, color="0.5", lw=0.5, ls="--")
    ax.set_xticks(range(11))
    ax.set_xticklabels([e.replace("_", " ") for e in ordE], rotation=45, ha="right")
    ax.set_ylabel("Cohen's $d$")
    ax.set_ylim(-5.3, 8.3)
    handles = [Line2D([], [], color="k", marker="_", ls="", ms=9, mew=1.8, label="Many Labs 1")] + [
        Line2D([], [], color=IC[iv], marker="o", ls="", ms=3.5, label=ILAB[iv]) for iv in ["none"] + INTERV
    ]
    ax.legend(handles=handles, frameon=False, ncol=3, loc="lower left", fontsize=7,
              borderaxespad=0.1, handletextpad=0.1, columnspacing=0.5)
    ax.set_title("Model participants miss human effects", loc="left")

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_pdf.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--update-data", action="store_true", help="Overwrite data/results_revision Study 3 CSVs.")
    ap.add_argument("--fig-out", default=str(OUT_DIR / "figures" / "ED_study3.pdf"))
    args = ap.parse_args()

    ES = pd.read_csv(DATA / "analysis_inputs" / "es.csv")
    for c_ in ["anch_nyc", "anch_chicago", "anch_everest", "anch_babies", "gambler", "sunk_cost", "quote", "tv_scale"]:
        ES[c_] = pd.to_numeric(ES[c_], errors="coerce")

    ESC = {}
    ESC_no_af = {}
    ESC_no_af_q = {}
    ESR = []
    eff_no_af = [e for e in EFF if e != "allowed_forbid"]
    eff_no_af_q = [e for e in EFF if e not in ("allowed_forbid", "quote")]

    for m in MODELS:
        for iv in ["none"] + INTERV:
            df = ES[(ES["model"] == m) & (ES["interv"] == iv)].reset_index(drop=True)
            A = effect_arrays(df, False)
            AL = effect_arrays(df, True)
            dd = {e: dval2(*A[e]) for e in EFF}
            ddl = {e: dval2(*AL[e]) for e in EFF}
            s = es_sum(dd, EFF)
            sl = es_sum(ddl, EFF)
            s["mae_log"] = sl["mae"]
            ESC[(SHORT[m], iv)] = s
            ESC_no_af[(SHORT[m], iv)] = es_sum(dd, eff_no_af)
            ESC_no_af_q[(SHORT[m], iv)] = es_sum(dd, eff_no_af_q)
            for e in EFF:
                ESR.append(dict(
                    model=SHORT[m], interv=iv, effect=e,
                    d=dd[e][0], status=dd[e][1], raw_diff=dd[e][2],
                    d_log=ddl[e][0], status_log=ddl[e][1],
                    human_d=HUMAN_D[e],
                    n1=int(A[e][0].sum()), n0=int((~A[e][0]).sum()),
                ))
    ESR_df = pd.DataFrame(ESR)

    # Start from archived atlas_cells_revised.csv to preserve exact Study 2 & BBH columns, updating es* columns
    AT_old = pd.read_csv(DATA / "results_revision" / "atlas_cells_revised.csv")
    AT = AT_old.copy()
    for idx, row in AT.iterrows():
        key = (row["model"], row["interv"])
        s = ESC[key]
        AT.loc[idx, "es"] = -s["mae"]
        AT.loc[idx, "es_zero"] = -s["mae_zero"]
        AT.loc[idx, "es_bound"] = -s["mae_bound"]
        AT.loc[idx, "es_log"] = -s["mae_log"]
        AT.loc[idx, "n_ok"] = s["n_ok"]
        AT.loc[idx, "es_no_af"] = -ESC_no_af[key]["mae"]
        AT.loc[idx, "es_no_af_q"] = -ESC_no_af_q[key]["mae"]

    # Preserve non-es rows from archived atlas_corr_revised.csv so unrelated MC seeds remain untouched,
    # and recompute all 7 rows involving es/es_zero/es_bound/es_log cleanly.
    ACR_old = pd.read_csv(DATA / "results_revision" / "atlas_corr_revised.csv")
    rows_out = []
    for _, r in ACR_old.iterrows():
        a_, b_ = r["a"], r["b"]
        if a_.startswith("es") or b_.startswith("es"):
            rows_out.append(compute_pair_stats(AT, a_, b_))
        else:
            rows_out.append(r.to_dict())
    ACR_df = pd.DataFrame(rows_out)

    sens = {
        "silicon_vs_es_excl_allowed_forbid": compute_pair_stats(AT, "silicon", "es_no_af"),
        "silicon_vs_es_excl_allowed_forbid_and_quote": compute_pair_stats(AT, "silicon", "es_no_af_q"),
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.update_data:
        ESR_df.to_csv(DATA / "results_revision" / "es_effects_revised.csv", index=False)
        AT.drop(columns=["es_no_af", "es_no_af_q"]).to_csv(DATA / "results_revision" / "atlas_cells_revised.csv", index=False)
        ACR_df.to_csv(DATA / "results_revision" / "atlas_corr_revised.csv", index=False)

    draw_ed_study3(AT, ACR_df, ESR_df, Path(args.fig_out))
    summary = {
        "human_d_used": HUMAN_D,
        "updated_es_rows": ACR_df[ACR_df["a"].str.startswith("es") | ACR_df["b"].str.startswith("es")].to_dict("records"),
        "sensitivities": sens,
    }
    (OUT_DIR / "study3_reproduced.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(ACR_df[ACR_df["a"].str.startswith("es") | ACR_df["b"].str.startswith("es")].round(4).to_string(index=False))
    print("\nSENSITIVITIES:")
    for k, v in sens.items():
        print(k, {kk: round(vv, 4) if isinstance(vv, float) else vv for kk, vv in v.items()})


if __name__ == "__main__":
    main()
