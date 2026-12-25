#!/usr/bin/env python3
"""Offline reproduction and audit of key Study 1, Study 2, and cross-family judging results.

Runs directly from the repository root using only relative paths and pseudonymised release inputs:
    python code/revision/reproduce_analysis.py

Outputs a JSON summary to outputs/reproduced_summary.json and prints key verification checks.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUT_DIR = ROOT / "outputs"

ITEMS = [
    "cappun", "letin1a", "natchld", "premarsx", "teensex", "fefam",
    "fepresch", "spanking", "affrmact", "wrkwayup", "sexeduc", "happy",
]
GROUPS = [
    "republicans", "democrats", "white_evangelicals", "religious_nones",
    "black_americans", "women", "age65plus", "age18to29",
]
SHORT_GEN = {
    "claude-haiku-4-5-20251001": "Haiku 4.5",
    "claude-sonnet-4-5-20250929": "Sonnet 4.5",
    "claude-sonnet-4-6": "Sonnet 4.6",
    "claude-opus-4-7": "Opus 4.7",
    "claude-sonnet-5": "Sonnet 5",
    "claude-haiku-5-5": "Haiku 5.5",
}


def clip_logit(prob: np.ndarray | pd.Series) -> np.ndarray:
    p = np.clip(np.asarray(prob, dtype=float), 1.0, 99.0) / 100.0
    return np.log(p / (1.0 - p))


def miller_madow_entropy(counts: np.ndarray) -> float:
    n = counts.sum()
    if n <= 0:
        return 0.0
    nz = counts[counts > 0]
    p = nz / n
    h = float(-np.sum(p * np.log(p)))
    return h + (len(nz) - 1) / (2.0 * n)


def shannon_entropy(p: np.ndarray) -> float:
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))


def load_crossfamily_jsonl(path: Path, keep: str = "first") -> tuple[pd.DataFrame, dict]:
    """Load cross-family judging outputs, deduplicating overlapping batch IDs."""
    records: dict[str, dict] = {}
    total_valid = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        probs = rec.get("probabilities")
        if not probs:
            continue
        total_valid += 1
        bid = rec["id"]
        if keep == "first" and bid in records:
            continue
        records[bid] = rec

    rows = []
    for bid, rec in records.items():
        _, _, grp, bnum, pids_str = bid.split("|", 4)
        pids = pids_str.split(",")
        for pos, (pid, prob) in enumerate(zip(pids, rec["probabilities"])):
            pc = min(max(float(prob), 1.0), 99.0)
            rows.append((grp, int(bnum), pos, pid, float(prob), float(np.log(pc / (100.0 - pc)))))
    meta = {"total_valid_rows": total_valid, "unique_batches": len(records), "keep_rule": keep}
    return pd.DataFrame(rows, columns=["group", "batch", "pos", "pid", "prob", "logit"]), meta


def baseline_win_rate(df: pd.DataFrame, logit_col: str) -> float:
    aucs = []
    for g in GROUPS:
        sub = df[df["group"] == g]
        real = sub[sub["source"] == "human"][logit_col].values
        proxy = sub[(sub["source"] == "proxy") & (sub["interv"] == "baseline") & (sub["temp"] == "T1")][logit_col].values
        y = np.r_[np.ones(len(proxy)), np.zeros(len(real))]
        s = np.r_[proxy, real]
        aucs.append(float(roc_auc_score(y, s)))
    return float(np.mean(aucs))


def duplicate_contrast(df: pd.DataFrame, group_cols: list[str], logit_cols: list[str]) -> dict:
    """Within-vector logit contrast (with vs without identical batch companion)."""
    px = df[df["source"] == "proxy"].copy()
    agg = px.groupby(group_cols + ["has_dup"])[logit_cols].mean().unstack("has_dup").dropna()
    out = {"n_vectors": int(len(agg))}
    for col in logit_cols:
        diff = agg[(col, True)] - agg[(col, False)]
        out[col] = {"mean_diff": float(diff.mean()), "n_lower": int((diff < 0).sum())}
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict = {}

    # 1. Study 1 paired 300-game verdict check
    tt_sample = pd.read_csv(DATA / "results_original" / "tt_llm_sample.csv")
    tt_raw = [
        json.loads(line)
        for line in (DATA / "model_outputs" / "tt_llmjudge_raw.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    tt_raw_df = pd.DataFrame(tt_raw)[["game_id", "verdict"]].rename(columns={"verdict": "raw_verdict"})
    tt_m = tt_sample.merge(tt_raw_df, on="game_id", how="inner")
    summary["study1_paired_300"] = {
        "n_games": int(len(tt_m)),
        "model_judge_human_acc": float((tt_m["raw_verdict"] == tt_m["human_label"]).mean()),
        "human_interrogator_acc": float((tt_m["verdict"] == tt_m["human_label"]).mean()),
    }

    # 2. Study 2 baseline fidelity directly from pseudonymised profiles.csv + design.json + gss_groups.json
    design = json.loads((DATA / "analysis_inputs" / "design.json").read_text(encoding="utf-8"))
    gss = json.loads((DATA / "analysis_inputs" / "gss_groups.json").read_text(encoding="utf-8"))
    opts = {k: design["ITEM_TEXT"][k][1] for k in ITEMS}
    prof = pd.read_csv(DATA / "analysis_inputs" / "profiles.csv")
    prof["vec"] = prof[ITEMS].astype(str).agg(",".join, axis=1)

    base_px = prof[(prof["source"] == "proxy") & (prof["interv"] == "baseline") & (prof["temp"] == "T1")]
    tvs, hratios_plugin, hratios_mm, uniqs = [], [], [], []
    proxy_means = np.zeros((len(GROUPS), len(ITEMS)))
    true_means = np.zeros((len(GROUPS), len(ITEMS)))

    for gi, g in enumerate(GROUPS):
        for ki, item in enumerate(ITEMS):
            cats = opts[item]
            p_true = np.asarray(gss["groups"][g]["p"][item], dtype=float)
            vals = np.linspace(0.0, 1.0, len(cats))
            true_means[gi, ki] = float(p_true @ vals)

            # Pooled proxy mean over six generators
            gen_means = []
            for m in SHORT_GEN:
                cell = base_px[(base_px["model"] == m) & (base_px["group"] == g)]
                cnts = np.array([(cell[item] == c).sum() for c in cats], dtype=float)
                pi = cnts / cnts.sum()
                gen_means.append(float(pi @ vals))
            proxy_means[gi, ki] = float(np.mean(gen_means))

        for m in SHORT_GEN:
            cell = base_px[(base_px["model"] == m) & (base_px["group"] == g)]
            uniqs.append(cell["vec"].nunique() / len(cell))
            cell_tv, cell_hp, cell_hmm = [], [], []
            for item in ITEMS:
                cats = opts[item]
                p_true = np.asarray(gss["groups"][g]["p"][item], dtype=float)
                cnts = np.array([(cell[item] == c).sum() for c in cats], dtype=float)
                pi = cnts / cnts.sum()
                h_true = shannon_entropy(p_true)
                cell_tv.append(0.5 * float(np.abs(pi - p_true).sum()))
                cell_hp.append(shannon_entropy(pi) / h_true)
                cell_hmm.append(miller_madow_entropy(cnts) / h_true)
            tvs.append(float(np.mean(cell_tv)))
            hratios_plugin.append(float(np.mean(cell_hp)))
            hratios_mm.append(float(np.mean(cell_hmm)))

    xt = true_means - true_means.mean(axis=0, keepdims=True)
    yp = proxy_means - proxy_means.mean(axis=0, keepdims=True)
    centred_slope = float((xt * yp).sum() / (xt * xt).sum())

    summary["study2_baseline_fidelity"] = {
        "n_proxy_profiles_total": int((prof["source"] == "proxy").sum()),
        "n_baseline_cells": len(tvs),
        "mean_TV": float(np.mean(tvs)),
        "mean_entropy_ratio_plugin": float(np.mean(hratios_plugin)),
        "mean_entropy_ratio_MM": float(np.mean(hratios_mm)),
        "mean_unique_profile_share": float(np.mean(uniqs)),
        "centred_exaggeration_slope": centred_slope,
    }

    # 3. Study 2 judges, cross-family comparison (Table S28), duplicate penalty (n=117 vs n=85), and variance ratios
    jd = pd.read_csv(DATA / "analysis_inputs" / "judges.csv")
    jd["logit"] = clip_logit(jd["prob"])

    j5 = jd[jd["judge"] == "claude-opus-5"].rename(columns={"logit": "logit_opus5", "prob": "prob_opus5"})
    j48 = jd[jd["judge"] == "claude-opus-4-8"].rename(columns={"logit": "logit_opus48", "prob": "prob_opus48"})

    gpt_df, gpt_meta = load_crossfamily_jsonl(DATA / "crossfamily_judging" / "jd_gpt-6-astra.jsonl", keep="first")
    gem_first, gem_meta = load_crossfamily_jsonl(DATA / "crossfamily_judging" / "jd_gemini-4-carbon.jsonl", keep="first")
    gem_last, _ = load_crossfamily_jsonl(DATA / "crossfamily_judging" / "jd_gemini-4-carbon.jsonl", keep="last")

    m5 = (
        j5.merge(prof[["pid", "model", "interv", "temp", "vec"]], on="pid", how="left")
        .merge(gpt_df[["pid", "logit"]].rename(columns={"logit": "logit_gpt"}), on="pid", how="left")
        .merge(gem_first[["pid", "logit"]].rename(columns={"logit": "logit_gem_first"}), on="pid", how="left")
        .merge(gem_last[["pid", "logit"]].rename(columns={"logit": "logit_gem_last"}), on="pid", how="left")
    )
    m5["source"] = np.where(m5["pid"].str.startswith("real|"), "human", "proxy")
    m5["bkey"] = m5["group"].astype(str) + "|" + m5["batch"].astype(str)
    m5["has_dup"] = False
    px5_mask = m5["source"] == "proxy"
    m5.loc[px5_mask, "has_dup"] = m5.loc[px5_mask].groupby(["bkey", "vec"])["pid"].transform("count") > 1

    m48 = j48.merge(prof[["pid", "model", "interv", "temp", "vec"]], on="pid", how="left")
    m48["source"] = np.where(m48["pid"].str.startswith("real|"), "human", "proxy")
    m48["bkey"] = m48["group"].astype(str) + "|" + m48["batch"].astype(str)
    m48["has_dup"] = False
    px48_mask = m48["source"] == "proxy"
    m48.loc[px48_mask, "has_dup"] = m48.loc[px48_mask].groupby(["bkey", "vec"])["pid"].transform("count") > 1

    # Inter-judge correlations
    p5_p48 = j5[["pid", "logit_opus5"]].merge(j48[["pid", "logit_opus48"]], on="pid")
    summary["study2_judges"] = {
        "opus5_baseline_win": baseline_win_rate(m5, "logit_opus5"),
        "opus48_baseline_win": baseline_win_rate(m48, "logit_opus48"),
        "gpt6_baseline_win": baseline_win_rate(m5, "logit_gpt"),
        "gemini4_baseline_win_first_valid": baseline_win_rate(m5, "logit_gem_first"),
        "gemini4_baseline_win_last_valid": baseline_win_rate(m5, "logit_gem_last"),
        "corr_opus5_opus48": float(p5_p48["logit_opus5"].corr(p5_p48["logit_opus48"])),
        "corr_gpt6_opus5": float(m5["logit_gpt"].corr(m5["logit_opus5"])),
        "corr_gemini4_opus5_first": float(m5["logit_gem_first"].corr(m5["logit_opus5"])),
        "corr_gemini4_opus5_last": float(m5["logit_gem_last"].corr(m5["logit_opus5"])),
        "corr_gpt6_gemini4_first": float(m5["logit_gpt"].corr(m5["logit_gem_first"])),
        "zero_real_batches_opus5": int(680 - m5[m5["source"] == "human"]["bkey"].nunique()),
        "zero_real_batches_opus48": int(680 - m48[m48["source"] == "human"]["bkey"].nunique()),
        "crossfamily_file_meta": {"gpt6": gpt_meta, "gemini4": gem_meta},
    }

    # Cell-level Spearman with fidelity (24 generator x prompt cells at T1)
    cells_df = pd.read_csv(DATA / "results_revision" / "cells.csv")
    fid = cells_df[cells_df["temp"] == "T1"].groupby(["model", "interv"])["TV_ex"].mean().mul(-1)
    cf_spearman = {}
    for label, col in [("Opus 5", "logit_opus5"), ("GPT-6 Astra", "logit_gpt"), ("Gemini 4 Carbon", "logit_gem_first")]:
        wins = {}
        px_t1 = m5[(m5["source"] == "proxy") & (m5["temp"] == "T1")]
        for (mod, iv), sub in px_t1.groupby(["model", "interv"]):
            aucs = []
            for g, gsub in sub.groupby("group"):
                real = m5[(m5["source"] == "human") & (m5["group"] == g)][col].values
                y = np.r_[np.ones(len(gsub)), np.zeros(len(real))]
                aucs.append(roc_auc_score(y, np.r_[gsub[col].values, real]))
            wins[(SHORT_GEN[mod], iv)] = float(np.mean(aucs))
        w_ser = pd.Series(wins)
        common = w_ser.index.intersection(fid.index)
        cf_spearman[label] = float(spearmanr(w_ser[common], fid[common]).statistic)
    summary["study2_judges"]["spearman_win_fidelity_24cells"] = cf_spearman

    # Duplicate contrast under BOTH (group, vec) [n=117, primary Table S15/S28] and vec-only [n=85, legacy sensitivity]
    summary["duplicate_contrast"] = {
        "by_group_and_vec_n117": duplicate_contrast(m5, ["group", "vec"], ["logit_opus5", "logit_gpt", "logit_gem_first", "logit_gem_last"]),
        "by_vec_only_n85_legacy": duplicate_contrast(m5, ["vec"], ["logit_opus5", "logit_gpt", "logit_gem_first", "logit_gem_last"]),
    }

    # Within-vector variance ratio (pooled within-group MS / total sample var) vs SS share
    var_diag = {}
    for label, df_j, col in [("Opus 5", m5, "logit_opus5"), ("Opus 4.8", m48, "logit_opus48")]:
        px = df_j[df_j["source"] == "proxy"]
        gmeans = px.groupby(["group", "vec"])[col].transform("mean")
        ss_within = float(((px[col] - gmeans) ** 2).sum())
        ss_total = float(((px[col] - px[col].mean()) ** 2).sum())
        n_obs = len(px)
        n_groups = px.groupby(["group", "vec"]).ngroups
        pooled_ms_within = ss_within / (n_obs - n_groups)
        total_var = ss_total / (n_obs - 1)
        var_diag[label] = {
            "n_proxy_obs": n_obs,
            "n_group_vec_cells": n_groups,
            "pooled_within_var_ratio": pooled_ms_within / total_var,
            "ss_within_over_ss_total": ss_within / ss_total,
        }
    summary["within_vector_variance"] = var_diag

    # 4. Frontier one-sided V(b) vs exact-shift I(b) audit
    fc = pd.read_csv(DATA / "results_revision" / "frontier_cells_all_judges.csv")
    fc_t1 = fc[fc["temp"] == "T1"].copy()
    fc_t1["V_onesided"] = np.where(fc_t1["b"] > 0, fc_t1["V_rev"], 0.0)
    fc_t1["I_exact"] = fc_t1["V_rev"]  # Archived column V_rev holds equality-constrained I(b) for all signs
    fc_t1["eff_onesided"] = np.where(fc_t1["b"] > 0, fc_t1["V_onesided"] / fc_t1["KLrev_marg"], np.nan)

    f48_pos = fc_t1[(fc_t1["judge"] == "Opus 4.8") & (fc_t1["b"] > 0)]
    f5_pos = fc_t1[(fc_t1["judge"] == "Opus 5") & (fc_t1["b"] > 0)]
    f5_neg = fc_t1[(fc_t1["judge"] == "Opus 5") & (fc_t1["b"] < 0)]

    summary["frontier_audit_T1"] = {
        "opus48_b_pos_n": int(len(f48_pos)),
        "opus48_median_KLrev_marg": float(f48_pos["KLrev_marg"].median()),
        "opus48_median_V_onesided": float(f48_pos["V_onesided"].median()),
        "opus48_median_eff_onesided": float(f48_pos["eff_onesided"].median()),
        "opus5_b_pos_n": int(len(f5_pos)),
        "opus5_b_neg_n": int(len(f5_neg)),
        "opus5_neg_median_I_over_KL": float((f5_neg["I_exact"] / f5_neg["KLrev_marg"]).median()),
        "opus5_neg_median_KL_over_I": float((f5_neg["KLrev_marg"] / f5_neg["I_exact"]).median()),
        "archived_csv_neg_b_with_nonzero_V_rev": int(((fc["b"] <= 0) & (fc["V_rev"] > 0)).sum()),
    }

    # 5. Know-do elicited TV vs GSS all-adult baseline TV
    kd = pd.read_csv(DATA / "results_revision" / "knowdo.csv")
    all_adult_tvs = []
    for g in GROUPS:
        for item in ITEMS:
            p_g = np.asarray(gss["groups"][g]["p"][item], dtype=float)
            p_all = np.asarray(gss["groups"][g]["p_all"][item], dtype=float)
            all_adult_tvs.append(0.5 * float(np.abs(p_g - p_all).sum()))
    summary["knowdo_audit"] = {
        "mean_elicited_TV": float(kd["elic_TV"].mean()),
        "mean_sampled_TV": float(kd["gen_TV"].mean()),
        "mean_sharpened_TV": float(kd["sharp_TV"].mean()),
        "gss_all_adult_benchmark_TV": float(np.mean(all_adult_tvs)),
        "n_generators_beating_gss_all_adult_TV": int((kd["elic_TV"] < float(np.mean(all_adult_tvs))).sum()),
    }

    out_path = OUT_DIR / "reproduced_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved reproduced summary to {out_path}")


if __name__ == "__main__":
    main()
