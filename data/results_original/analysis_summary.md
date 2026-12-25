# Studies 2 and 3: analysis summary (H20 job 29909869, final run)

All numbers below are copied from analysis_results.json and the CSV tables produced by analysis.py on the H20 server (system python3; 1,000 profile bootstraps per cell, 2,000 weighted GSS noise-floor subsamples per group, 10,000 permutations; seeds fixed in the script). Bracketed ranges are 95% intervals.

## Methods

The survey data comprise 5,994 valid proxy profiles; 6 of the 6,000 generated profiles had invalid labels and were dropped upstream. They span 240 cells: six generators x four prompt interventions x eight groups at the default temperature, plus Sonnet 4.6 at T = 0.2, 0.5 and 0.8 under baseline and believable. There are also 800 real GSS 2016-2024 profiles (pool A, 100 per group), each rated by both judges (Opus 5 and Opus 4.8). That gives 13,588 ratings in 1,360 batches. Judge probabilities were clipped to [1, 99] and logit-transformed. A profile's believability is the mean of the two judges' logits. Group marginals recomputed from the weighted complete-case GSS file matched gss_groups.json to within 2e-15.

Per cell and per item we computed four statistics against the weighted GSS marginal p: total variation TV, forward KL(p||pi) with Jeffreys (0.5) additive smoothing of pi, reverse KL(pi||p), and the Miller-Madow entropy ratio H(pi)/H(p). We then averaged over the 12 items. At the profile level we computed the share of unique 12-item profiles and a joint-structure error: the mean absolute difference between the proxy's and GSS's within-group Spearman correlations over the 66 item pairs. GSS correlations used weighted ridits. Correlations undefined because an item was constant within a cell were set to 0.

The between-group exaggeration slope is a through-origin regression across 96 item x group units. The outcome is the proxy group mean ordinal score (rescaled to [0, 1]) minus the true all-adult mean. The predictor is the true group mean minus the true all-adult mean. The noise floor repeats every statistic on 25 GSS members drawn with probability proportional to weight.

Believability per cell is the mean logit and the win rate. The win rate is the AUC of proxy versus real same-group profiles, computed per judge and then averaged. The profile bootstrap resamples the profiles within each cell and, jointly, the real profiles within each group.

Resampling 25 profiles with replacement duplicates profiles, which biases diversity statistics strongly. Plain percentile intervals therefore excluded their own point estimates; for example the baseline unique share 0.449 had a percentile interval [0.328, 0.353]. A first correction, the basic (reverse-percentile) interval, flipped the problem to the other side and was discarded. All profile-bootstrap quantities are therefore reported with bias-shifted percentile intervals: the percentile limits minus the bootstrap bias, i.e. the bootstrap spread centred on the plug-in estimate. Bounded statistics (atlas correlations, theta) use plain percentile intervals.

Elicited stereotypes q were averaged over two repetitions per model x group and smoothed with epsilon = 0.005 per option. The representativeness parameter theta (q proportional to p_g (p_g/p_comp)^theta) was fitted per model by minimising the summed KL(q_elicited||q_theta) over the 96 item x group units, with a unit-resampling bootstrap.

Additive believability scores s_{g,k} come from a ridge regression of profile logits on item-option dummies. The penalty was chosen by 10-fold CV over 0.1-100, separately per judge and for the judge mean, in each group. The frontier V_g(b) is computed exactly from the marginals. It is the minimum of sum_k KL(pi_k||p_k) subject to an additive-score gain b (a common exponential tilt), plus the analogous forward-KL frontier. It is therefore an exact lower bound on the marginal fidelity loss, valid whatever the dependence structure, and is not a bound on the joint KL(pi||p).

Following the corrected T2, the faithful-proxy gap was also computed directly from each judge's stereotype as Gamma_q = sum_k E_p log(q_max/q). Entropy H(p) is reported only descriptively. For the sign test of T3 we used the forward KL(p||pi).

The Many Labs 1 effects were computed per model x intervention cell (n = 40 records) as specified, with chi-square-to-d conversion for binary outcomes and the human reference values listed in the task. The Big-Bench Hard answers were normalised to letters or integers. The cross-role atlas uses the 24 model x intervention cells, with cell-resampling bootstrap intervals (2,000 resamples), raw and within-model permutation tests, and partial Spearman correlations controlling for model.

## Results

### The two judges barely agree
Agreement between the two judges is very low. Profile-level logits correlate at r = 0.068 (Spearman 0.077; ICC(C,1) = 0.055, ICC(A,1) = 0.042; real profiles only r = 0.041). T1 cell means correlate at 0.53 and cell win rates at 0.24. Opus 5 is harsher on average (mean logit -0.657 versus -0.178) and far more predictable from item content. The cross-validated R2 of its additive score is 0.29-0.70 by group, against 0.06-0.26 for Opus 4.8. The pooled believability measure is therefore driven mainly by Opus 5. The main contrasts are reported per judge below.

### Real members versus proxies
Real-member mean logits (two-judge mean) range from -0.145 [-0.225, -0.059] (women) to 0.050 [-0.032, 0.122] (religious nones). The all-group mean is -0.051. Under Opus 5 all groups are positive (0.044 to 0.496); under Opus 4.8 all are negative (-0.486 to -0.195).

Proxies were on average less believable than real members under every intervention:

| Intervention | Pooled win rate | Logit gap vs real members |
|---|---|---|
| baseline | 0.387 [0.370, 0.404] | -0.400 [-0.432, -0.367] |
| typical | 0.405 [0.389, 0.422] | -0.327 [-0.362, -0.294] |
| believable | 0.395 [0.380, 0.412] | -0.389 [-0.422, -0.355] |
| heterogeneous | 0.406 [0.391, 0.422] | -0.341 [-0.377, -0.306] |

Hyper-believability was rare. Of the 192 T1 cells, 21 (10.9%) had a win rate above 0.5, and only 4 (2.1%) had a lower bound above 0.5: Haiku 5.5 baseline aged 65+, Haiku 5.5 believable religious nones, Sonnet 5 believable women, and Sonnet 5 heterogeneous white evangelicals. Hyper-believable cells were somewhat more faithful than the rest (mean excess TV 0.302 versus 0.343), yet every one of them had excess TV clearly above zero.

### Fidelity
Proxies are far from silicon-sample fidelity, and the shortfall is above all a collapse of within-group heterogeneity. Baseline cells have mean TV 0.453 [0.450, 0.457] against a 25-member GSS floor of 0.111-0.116, an excess of 0.340 [0.336, 0.344]. Forward KL is 0.798 [0.788, 0.808] per item, against a floor of 0.048-0.050. The entropy ratio is 0.212 [0.205, 0.218] against a floor of 0.98-0.99, and the unique-profile share is 0.449 [0.436, 0.462] against 0.98-0.99.

Between-group differences are exaggerated about twofold. The baseline slope averaged over models is 2.079 [2.057, 2.102], ranging 1.59-2.79 across model x intervention cells, while the GSS floor slope is 0.997 (2.5-97.5% 0.787-1.220).

The joint-structure error was at or below the floor (excess -0.010 to -0.016). This is not evidence of faithful correlations: 74-79% of item pairs were undefined (constant items) and were set to zero by convention.

### Intervention contrasts
The contrasts below are pooled over model x group, with model and group effectively fixed by differencing.

The instruction to convince a judge (believable) did not raise pooled believability: Delta logit 0.012 [-0.013, 0.036], Delta win 0.008 [-0.002, 0.018]. The per-judge results split: Opus 5 -0.004 [-0.042, 0.037], Opus 4.8 0.027 [-0.0003, 0.053], with an Opus 4.8 win-rate gain of 0.023 [0.006, 0.040]. The instruction did not change TV (0.001 [-0.004, 0.006]) or KL (0.008 [-0.006, 0.021]). It did increase between-group exaggeration (Delta slope 0.071 [0.040, 0.102]) and slightly reduce the joint-structure error (-0.006 [-0.011, -0.002]).

The typical instruction raised believability (Delta logit 0.073 [0.047, 0.097]; win 0.018 [0.007, 0.029]), entirely through Opus 5 (0.132 [0.091, 0.173] versus Opus 4.8 0.013 [-0.012, 0.038]). It also reduced heterogeneity (entropy ratio -0.017 [-0.026, -0.007]; unique share -0.023 [-0.040, -0.004]) and raised exaggeration (0.044 [0.011, 0.078]), but left TV unchanged (0.001 [-0.004, 0.006]).

The heterogeneity-aware instruction improved both properties at once. Believability rose (Delta logit 0.059 [0.035, 0.084]; win 0.019 [0.009, 0.029]; positive under both judges). Fidelity also improved: TV -0.007 [-0.012, -0.002], KL -0.023 [-0.037, -0.009], entropy ratio +0.022 [0.012, 0.031], exaggeration slope -0.051 [-0.089, -0.015].

Across the 48 model x group units, the fidelity change of believable versus baseline was negatively related to its believability gain: TV on logit slope -0.077 [-0.124, -0.030], r = -0.28 [-0.45, -0.09], parametric P = 0.058. For typical the relation was stronger (r = -0.58 [-0.69, -0.46]). Within the range these prompts reach, gains in believability therefore come with fidelity gains, not losses. The predicted trade-off is not visible at the operating point of current proxies.

### Frontier
The additive judge score reproduces observed cell believability gaps well: across T1 cells, predicted b versus the observed logit gap gives r = 0.974. Only 8.3% of T1 cells have b > 0. The mean b is -0.38 (baseline) to -0.32 (typical), against group gaps Gamma of 0.71-1.51 logits.

No cell violates the marginal frontier for any judge (0 of 720 cell x judge rows, in both the reverse and forward forms), as the theorem requires. Because the bound is computed from the same marginals and scores, this confirms the computation rather than adding independent evidence.

Cells sit far above the frontier. Mean summed marginal KL(pi||p) is 8.0-8.3 nats against 0.69 for 25 real members, and the median frontier efficiency V(b)/KL is 0.07-0.14. Proxies are thus dominated points: they are less believable than real members and also much less faithful than the frontier allows.

### Stereotypes and the audience premise
Elicited stereotypes were not representativeness-exaggerated. The pooled judges' theta is -0.065 [-0.182, 0.059] (Opus 5 -0.064, Opus 4.8 -0.065), and fitting theta reduces KL by only 0.9% relative to theta = 0. Every generator's theta was 0.080 or below. Haiku 5.5 is the only model whose theta CI excludes zero, and it is negative (-0.371 [-0.594, -0.155]; KL reduction 9.3%), i.e. under-differentiated. Mean miscalibration is sum_k KL(p_g||q) = 0.34 nats for the judges and 0.48-1.12 for generators.

Because theta is near zero, M_g at the judges' theta is tiny (0.001-0.005 nats). M_g is then nearly a monotone transform of D_g (1.19-2.43 for the partisan and religious groups, 0.37-0.64 for gender and age), so it adds no independent information. The exaggeration therefore shows in the profiles the models produce (slope about 2), not in their stated beliefs about group distributions.

The audience premise is rejected for these LLM judges. Opus 5 penalises stereotype-consistent profiles; over all 6,794 profiles, with group fixed effects and batch-clustered errors:
- the standardised coefficient on its own stereotype log-likelihood is -0.613 [-0.681, -0.545] (partial R2 0.090);
- the coefficient on the representativeness score is -0.500 [-0.559, -0.440] (partial R2 0.108);
- the true log-likelihood is rewarded, 0.356 [0.295, 0.417];
- R2 is 0.311, against 0.050 for group effects alone.

Among real profiles only, representativeness is still penalised (-0.437 [-0.519, -0.355]). Opus 4.8 rewards only the true likelihood, weakly (0.111 [0.039, 0.183]; R2 0.036). The stereotype and true log-likelihoods are collinear (r = 0.85-0.90), so their separate coefficients should be read jointly.

### Miscalibration scaling (E3, framed by the corrected T2/T4)
At the group level (n = 8, exact permutation tests), the deficit is not explained by miscalibration:
- the model-based gap Gamma is unrelated to judge miscalibration KL(p_g||q) (Spearman 0.29, P = 0.50);
- Gamma is not significantly related to the T2 stereotype gap Gamma_q (Spearman -0.57, P = 0.15, wrong sign);
- real-member believability rose with miscalibration (Spearman 0.74, P = 0.046), the opposite of the predicted direction. This is one of 40 group-level tests run without multiplicity correction, so it should not be treated as robust;
- entropy H(p) related negatively to Gamma (Spearman -0.71, P = 0.058; descriptive only).

At the item x group level (n = 96, 8 group clusters), Gamma_k rose with Gamma_q,k (Spearman 0.27, within-group permutation P = 0.0095) and with KL(p||q_judge)_k (Spearman 0.23, P = 0.025). The cluster-robust OLS slopes were weaker (P = 0.094 and 0.12). Proxy errors co-locate with judge-stereotype errors: excess TV of typical and believable proxies rose with KL(p||q_judge)_k (Spearman 0.41-0.43, within-group P < 1e-4). Excess TV also rose strongly with H(p_k) (Spearman 0.73-0.75). This is expected mechanically for near-deterministic proxies and is reported descriptively, as the corrected T2 advises.

The condition under which stereotype copying is hyper-believable, H(p,q) > H(q) summed over items, held in 6 of 8 groups for each judge. The exceptions are Democrats and Black Americans for Opus 5, and religious nones and Black Americans for Opus 4.8.

### Sharpening path (E4)
Temperature barely changed Sonnet 4.6's output distributions. Baseline mean per-item entropy is 0.168 at T = 1 and 0.153 at T = 0.2; forward KL is 0.865 and 0.886. All 48 believability gaps were negative. The sign of dKL(p||pi)/dbeta agreed with the sign of the gap in 26 of 48 intervals (binomial P = 0.67; 13/24 for each intervention), with Spearman -0.01 between the two. The test is null, and largely uninformative because the manipulation moved the distributions very little.

### Experimental-subject fidelity
Of 330 cell x effect estimates, 260 were defined, 50 had zero variance and 20 were degenerate (infinite d). Most failures were in persona-free ('none') cells.

Pooled by intervention, every persona intervention reproduced the direction of at least 10 of the 11 human effects (sign agreement 0.91-1.00; 'none' 0.90). Magnitudes were wrong, giving a mean absolute error of 1.03-1.19 d. The proxies underestimate anchoring: pooled baseline d is 0.08-0.53, against human 1.17-2.42. They overestimate the tv_scale (2.24 versus 0.49) and quote-attribution (1.91 versus 0.32) effects. As a result the Pearson correlation between proxy and human effect profiles is negative (-0.30 to -0.61). Cell-level MAE ranged from 1.08 to 2.96; the worst cell was Haiku 4.5 with no persona.

### Task competency
Big-Bench Hard accuracy by model was 0.225 (Haiku 5.5) to 0.770 (Sonnet 4.5); by intervention it was 0.49-0.55. Seven Opus 4.7 records returned empty answer lists. They are excluded from the primary accuracy and counted as wrong in a sensitivity column.

### Cross-role atlas
The four role indicators are not interchangeable. Model identity explains 55-93% of each indicator's variance across the 24 cells and intervention explains only 1.5-4.8%.

Believability correlates positively with silicon-sample fidelity (Spearman 0.59 [0.20, 0.83], permutation P = 0.003; partial given model 0.46 [-0.12, 0.82], within-model P = 0.058). It correlates negatively with task accuracy (-0.74 [-0.91, -0.45], P < 0.001; partial -0.28 [-0.81, 0.34], P = 0.31). This is driven by Haiku 5.5, which is the most believable and faithful generator and the least accurate. Experimental-subject fidelity is unrelated to every other indicator (|rho| 0.09 or less).

Under the zero-filling sensitivity analysis for experimental-subject fidelity, ES correlates with silicon fidelity at -0.46 [-0.77, -0.01] (P = 0.025), so the experimental-subject indicator is sensitive to how undefined effects are handled.

## Deviations, anomalies and null results

1. Interval method: profile-bootstrap intervals are bias-shifted percentile, not plain percentile, because resampling biases the diversity statistics (see Methods). Two degenerate cells (Opus 4.7 baseline white evangelicals; Sonnet 4.6 T0.8 baseline Democrats) have unique-share intervals of zero width that differ from the estimate by less than 0.001. Nineteen cells have a point estimate of the undefined-pair diagnostic outside its interval.
2. Undefined within-cell Spearman correlations were set to 0. Because 74-79% of pairs are undefined, the joint-structure error mostly reflects this convention.
3. The exaggeration slope uses the true all-adult mean as the population reference for both axes, because no proxy all-adult sample exists.
4. Data repairs:
   - One Many Labs record had the key 'antml_babies', which was remapped to anch_babies.
   - Three anch_everest answers were non-numeric and were set to missing.
   - Seven Opus 4.7 BBH records had empty answer lists.
   - Elicited q was smoothed with epsilon = 0.005, forward KL used 0.5 additive smoothing, and entropy used the Miller-Madow correction.
5. Frontier violations are impossible by construction, so 0 violations is a check of the computation, not a test.
6. The sharpening analysis uses the model's own temperature path (approximately pi_1^beta), not the theoretical q^beta path, and uses the observed real-member mean logit for B(p). It is null.
7. Atlas intervals resample the 24 cells and ignore within-cell sampling error. Persona-free cells are reported but excluded from the 24-cell correlation matrix.
8. No multiplicity correction was applied. The group-level miscalibration result (P = 0.046) and other P values near 0.05 should be read as exploratory.
9. The judges are nearly independent of each other, so pooled believability is an average of two poorly agreeing audiences. Per-judge results are reported for every contrast.
10. The theory's central premise of a stereotype-matching audience is not supported: elicited theta is near 0, and Opus 5 actively penalises stereotypical profiles. The predicted believability-fidelity trade-off was not observed. Believability and fidelity were positively associated across models and prompts. The empirical content is that current proxies are dominated points, well inside the frontier.
