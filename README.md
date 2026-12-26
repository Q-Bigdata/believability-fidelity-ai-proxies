# Believability–Fidelity Trade-off in AI Human Proxies

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25622835.svg)](https://doi.org/10.5281/zenodo.25622835)

Code and frozen outputs accompanying *"Being judged human does not make AI proxies representative of people"*. Permanently archived on Zenodo (Concept DOI resolving to the latest release): <https://doi.org/10.5281/zenodo.25622835> (initial `v1.0.0` snapshot: <https://doi.org/10.5281/zenodo.25622836>).

## Environment

Tested with Python 3.11–3.13. Install dependencies:

```bash
pip install -r requirements.txt
```

## Quick Reproduction (Offline)

All commands below run from the repository root without external API calls:

1. **Reproduce core numerical tables and cross-family judging checks** (writes `outputs/reproduced_summary.json`):

```bash
python code/revision/reproduce_analysis.py
```

2. **Regenerate main Figures 1–4** (writes PDF and 300-dpi PNG to `outputs/figures/`):

```bash
python code/revision/reproduce_figures.py
```

3. **Reproduce Study 3 (Many Labs 1 effects with 2019 corrigendum $d=0.76$, role-indicator atlas, sensitivities, and Extended Data Fig. 9)**:

```bash
python code/revision/reproduce_study3.py
```

4. **Run numerical verification of theoretical results** (seed `20261214`; use `15` for a quick smoke test or `300` to match the archived `data/results_revision/theory_verification_rev.json`):

```bash
python code/revision/theory_verify_rev.py 15 outputs/theory_verification_rev_smoke.json
```

Full original verification suite (`seed=20261018`):

```bash
python code/original/theory_verify.py
```

## Repository Structure

- `code/revision/reproduce_analysis.py` — Offline reproduction of Study 1 (paired 300-game check), Study 2 baseline fidelity, per-judge and cross-family win rates (including first-valid deduplication for overlapping Gemini 4 Carbon batches), within-vector duplicate contrasts under both `(group, vector)` (`n = 117`, primary in manuscript and Supplementary Table S28; note that the archived `data/results_revision/crossfamily_results.json` retains the legacy `n = 85` vector-only sensitivity while `reproduce_analysis.py` outputs both) and vector-only (`n = 85`, legacy sensitivity) groupings, within-vector variance diagnostics (pooled within-vector MS / total variance and SS share), one-sided frontier $V(b)$ vs exact-shift rate $I(b)$ audit (in `data/results_revision/frontier_cells_all_judges.csv`, column `V_rev` stores $I(b)$, which equals $V(b)$ when $b > 0$ and indexes distance rather than a price of approval when $b \le 0$), and know–do comparisons.
- `code/revision/reproduce_figures.py` — Offline regeneration of main Figures 1–4 from `data/`.
- `code/revision/theory_verify_rev.py` & `code/original/theory_verify.py` — Numerical checks of variational bounds, exact-shift rates, and worked examples.
- `code/revision/tt_revision.py` & `code/original/tt_analysis.py` — Study 1 Turing-test scripts (require the external OSF dataset `https://osf.io/jk7bw`; set `TTDIR`).
- `code/original/analysis.py` & `code/original/data_prep/gss_prep.py` — Original Study 2/3 pipeline and GSS Release 3a preparation script (require NORC file `gss7224_r3a.dta`; set `GSS_DIR` / `GSS_CC`).
- `code/original/sampler.py`, `code/revision/run_job.py`, `code/revision/build_tt_notimestamp.py` — API sampling and re-judging scripts (require provider API keys in environment variables).
- `data/` — Author-generated analysis inputs (`analysis_inputs/`: synthetic proxy profiles `profiles.csv`, judge probability ratings `judges.csv`, aggregated GSS group marginals `gss_groups.json`, Study 3 inputs), frozen proxy-generation request payloads (`frozen_requests/gen_*.jsonl`), model and cross-family judging outputs (`model_outputs/`, `crossfamily_judging/`), and archived result tables (`results_revision/`, `results_original/`). No third-party respondent-level GSS microdata rows or Turing-test transcripts are redistributed.

## Data Sources and Access Conditions

- **General Social Survey (GSS) 1972–2024, Release 3a**: Freely obtainable from NORC at the University of Chicago (<https://gss.norc.org>) under NORC terms of use (`gss7224_r3a.dta`). In accordance with third-party microdata stewardship, **no respondent-level GSS microdata rows are redistributed in this repository** (`human_profiles.csv`, human rows of `profiles.csv`, and judging prompt payloads containing verbatim GSS respondent rows are omitted). Aggregated group marginals (`data/analysis_inputs/gss_groups.json`) and judge probability scores keyed only by synthetic IDs (`real|<group>|rNNNN`) are included so all offline reproduction scripts above run directly; to regenerate the exact 1,600 group-level respondent slots (1,424 distinct GSS respondents; 200 per group drawn without replacement, split 100 judged / 100 holdout, mutually exclusive within each group) from NORC's public file, download `gss7224_r3a.dta` from NORC, extract the twelve analysis items and group variables (`gss_sub.pkl`), and run `code/original/data_prep/gss_prep.py` (fixed seed `20261018`).
- **Three-party Turing test**: Public release of Jones & Bergen (<https://osf.io/jk7bw>). No verbatim transcripts are redistributed here; `data/model_outputs/tt_llmjudge_prompt.md` uses a synthetic example.
- **Many Labs 1**: Public release on OSF (<https://doi.org/10.17605/OSF.IO/WX7CK>).
- **Big-Bench Hard**: Original benchmark release (Suzgun et al., 2023).

## License

Code is released under the MIT License (`LICENSE`). Third-party datasets remain subject to their original licenses and terms of use.
