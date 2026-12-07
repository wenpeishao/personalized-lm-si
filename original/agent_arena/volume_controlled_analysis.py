"""
Volume-Controlled Linguistic Analysis for Arena Data
=====================================================
The structural deep dive killed most arena findings with a volume confound.
This script properly volume-controls ALL linguistic features against si_mean.

Key questions:
1. Which linguistic features survive volume control?
2. Are rate-based features truly volume-independent?
3. How much variance does volume-independent style explain?
4. What drives the sentence length correlation -- words or sentences?
"""

import pandas as pd
import numpy as np
from scipy import stats
from functools import partial
import warnings
warnings.filterwarnings('ignore')


# ============================================================
# 1. Load and merge
# ============================================================

ling = pd.read_csv("<ROOT>/screen_data/agent/agent_arena/linguistic_features.csv")
arena = pd.read_csv("<ROOT>/screen_data/agent/agent_arena/arena_analysis_expanded.csv")

# Merge on pid
df = ling.merge(arena[['pid', 'si_mean']], on='pid', how='inner')
print(f"Merged dataset: {len(df)} participants")
print(f"si_mean range: {df['si_mean'].min():.3f} - {df['si_mean'].max():.3f}")
print(f"words_per_turn range: {df['words_per_turn'].min():.1f} - {df['words_per_turn'].max():.1f}")

# Define linguistic features (exclude pid, clusters, words_per_turn itself)
VOLUME_VAR = 'words_per_turn'
OUTCOME = 'si_mean'

ling_features = [c for c in ling.columns
                 if c not in ['pid', 'cluster_k2', 'cluster_k3', 'cluster_k4', VOLUME_VAR]]

print(f"\nLinguistic features to test: {len(ling_features)}")
for f in ling_features:
    print(f"  {f}")


# ============================================================
# Helper: partial correlation
# ============================================================

def partial_corr(x, y, covar, data):
    """Partial correlation between x and y controlling for covar."""
    d = data[[x, y, covar]].dropna()
    if len(d) < 10:
        return np.nan, np.nan

    # Regress x on covar
    slope_x, intercept_x, _, _, _ = stats.linregress(d[covar], d[x])
    resid_x = d[x] - (slope_x * d[covar] + intercept_x)

    # Regress y on covar
    slope_y, intercept_y, _, _, _ = stats.linregress(d[covar], d[y])
    resid_y = d[y] - (slope_y * d[covar] + intercept_y)

    r, p = stats.pearsonr(resid_x, resid_y)
    return r, p


# ============================================================
# 2. Raw r vs Partial r for every feature
# ============================================================

print("\n" + "="*80)
print("SECTION 2: Raw vs Volume-Controlled Correlations")
print("="*80)

results = []
for feat in ling_features:
    d = df[[feat, OUTCOME, VOLUME_VAR]].dropna()
    n = len(d)

    # Raw correlation
    raw_r, raw_p = stats.pearsonr(d[feat], d[OUTCOME])

    # Partial correlation controlling for words_per_turn
    part_r, part_p = partial_corr(feat, OUTCOME, VOLUME_VAR, d)

    # Also check feature's correlation with volume
    vol_r, vol_p = stats.pearsonr(d[feat], d[VOLUME_VAR])

    # Percentage change
    if abs(raw_r) > 0.001:
        pct_change = ((part_r - raw_r) / abs(raw_r)) * 100
    else:
        pct_change = 0

    results.append({
        'feature': feat,
        'n': n,
        'raw_r': raw_r,
        'raw_p': raw_p,
        'partial_r': part_r,
        'partial_p': part_p,
        'r_with_volume': vol_r,
        'vol_p': vol_p,
        'pct_change': pct_change,
        'survives_005': part_p < 0.05,
        'survives_010': part_p < 0.10,
    })

results_df = pd.DataFrame(results).sort_values('raw_p')

print(f"\n{'Feature':<25} {'Raw r':>8} {'Raw p':>8} {'Part r':>8} {'Part p':>8} {'r w/vol':>8} {'%Change':>8} {'Surv?':>6}")
print("-" * 95)
for _, row in results_df.iterrows():
    surv = "[OK]" if row['survives_005'] else ("[ ~ ]" if row['survives_010'] else "[FAIL]")
    print(f"{row['feature']:<25} {row['raw_r']:>8.3f} {row['raw_p']:>8.4f} {row['partial_r']:>8.3f} {row['partial_p']:>8.4f} {row['r_with_volume']:>8.3f} {row['pct_change']:>7.1f}% {surv:>6}")

survivors = results_df[results_df['survives_005']]
marginal = results_df[(results_df['partial_p'] >= 0.05) & (results_df['partial_p'] < 0.10)]
killed = results_df[results_df['partial_p'] >= 0.10]

print(f"\nSurvivors (p<0.05): {len(survivors)}")
for _, row in survivors.iterrows():
    print(f"  {row['feature']}: raw r={row['raw_r']:.3f} -> partial r={row['partial_r']:.3f}")

print(f"\nMarginal (0.05<=p<0.10): {len(marginal)}")
for _, row in marginal.iterrows():
    print(f"  {row['feature']}: raw r={row['raw_r']:.3f} -> partial r={row['partial_r']:.3f}")

print(f"\nKilled by volume control: {len(killed)}")
for _, row in killed.iterrows():
    print(f"  {row['feature']}: raw r={row['raw_r']:.3f} -> partial r={row['partial_r']:.3f}")


# ============================================================
# 3. Rate-based features: are they truly volume-independent?
# ============================================================

print("\n" + "="*80)
print("SECTION 3: Rate-Based Features -- Volume Independence Test")
print("="*80)

rate_features = [f for f in ling_features if '_rate' in f]
print(f"\nRate-based features: {len(rate_features)}")

print(f"\n{'Feature':<25} {'r w/ volume':>12} {'p':>8} {'Volume-indep?':>15}")
print("-" * 65)
for feat in rate_features:
    d = df[[feat, VOLUME_VAR]].dropna()
    r, p = stats.pearsonr(d[feat], d[VOLUME_VAR])
    indep = "[OK]" if p > 0.05 else f"[FAIL] r={r:.3f}"
    print(f"{feat:<25} {r:>12.3f} {p:>8.4f} {indep:>15}")

# For rate features that correlate with volume, the rate normalization is incomplete
print("\n[ANALYSIS] Rate features that correlate with volume despite per-word normalization")
print("indicate that verbose users have systematically different word choice patterns.")
print("This is NOT a volume artifact -- it's a real stylistic difference.")


# ============================================================
# 4. Residualized prediction
# ============================================================

print("\n" + "="*80)
print("SECTION 4: Residualized Prediction Model")
print("="*80)

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

# Residualize each feature on words_per_turn
resid_df = df[['pid', OUTCOME, VOLUME_VAR]].copy()

for feat in ling_features:
    d = df[[feat, VOLUME_VAR]].dropna()
    slope, intercept, _, _, _ = stats.linregress(df[VOLUME_VAR], df[feat])
    resid_df[f'{feat}_resid'] = df[feat] - (slope * df[VOLUME_VAR] + intercept)

# Correlate residuals with si_mean
print("\nResidual correlations with si_mean:")
print(f"{'Feature':<25} {'Resid r':>8} {'p':>8}")
print("-" * 45)

resid_corrs = []
for feat in ling_features:
    rcol = f'{feat}_resid'
    d = resid_df[[rcol, OUTCOME]].dropna()
    r, p = stats.pearsonr(d[rcol], d[OUTCOME])
    resid_corrs.append((feat, r, p))

resid_corrs.sort(key=lambda x: x[2])
for feat, r, p in resid_corrs:
    sig = "*" if p < 0.05 else ""
    print(f"{feat:<25} {r:>8.3f} {p:>8.4f} {sig}")

# Multivariate model: si_mean ~ all residualized features
print("\n--- Multivariate Model: si_mean ~ residualized linguistic features ---")

resid_cols = [f'{feat}_resid' for feat in ling_features]
model_df = resid_df[resid_cols + [OUTCOME]].dropna()

X = model_df[resid_cols].values
y = model_df[OUTCOME].values

# Standardize
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

reg = LinearRegression()
reg.fit(X_scaled, y)
y_pred = reg.predict(X_scaled)
ss_res = np.sum((y - y_pred)**2)
ss_tot = np.sum((y - np.mean(y))**2)
r2 = 1 - ss_res / ss_tot

# Adjusted R-squared
n_obs = len(y)
n_pred = X_scaled.shape[1]
r2_adj = 1 - (1 - r2) * (n_obs - 1) / (n_obs - n_pred - 1)

print(f"N = {n_obs}")
print(f"Predictors = {n_pred} residualized features")
print(f"R-squared = {r2:.4f}")
print(f"Adjusted R-squared = {r2_adj:.4f}")
print(f"Variance explained by volume-independent style = {r2:.1%}")

# Feature importances (standardized coefficients)
print(f"\nTop features by |standardized coefficient|:")
coef_df = pd.DataFrame({
    'feature': ling_features,
    'coef': reg.coef_
}).assign(abs_coef=lambda x: np.abs(x['coef']))
coef_df = coef_df.sort_values('abs_coef', ascending=False)
for _, row in coef_df.head(10).iterrows():
    print(f"  {row['feature']:<25} beta = {row['coef']:>7.4f}")

# Compare with raw model (no volume control)
X_raw = df[ling_features].values
y_raw = df[OUTCOME].values
mask = ~np.any(np.isnan(X_raw), axis=1) & ~np.isnan(y_raw)
X_raw = X_raw[mask]
y_raw = y_raw[mask]

scaler_raw = StandardScaler()
X_raw_scaled = scaler_raw.fit_transform(X_raw)
reg_raw = LinearRegression()
reg_raw.fit(X_raw_scaled, y_raw)
y_pred_raw = reg_raw.predict(X_raw_scaled)
ss_res_raw = np.sum((y_raw - y_pred_raw)**2)
ss_tot_raw = np.sum((y_raw - np.mean(y_raw))**2)
r2_raw = 1 - ss_res_raw / ss_tot_raw
r2_adj_raw = 1 - (1 - r2_raw) * (len(y_raw) - 1) / (len(y_raw) - X_raw_scaled.shape[1] - 1)

print(f"\n--- Comparison ---")
print(f"Raw model R2 (includes volume):       {r2_raw:.4f} (adj: {r2_adj_raw:.4f})")
print(f"Residualized model R2 (volume-free):   {r2:.4f} (adj: {r2_adj:.4f})")
print(f"Variance attributable to volume:        {r2_raw - r2:.4f} ({(r2_raw - r2)/r2_raw:.1%} of total)")

# Also: words_per_turn alone
d_vol = df[[VOLUME_VAR, OUTCOME]].dropna()
r_vol, p_vol = stats.pearsonr(d_vol[VOLUME_VAR], d_vol[OUTCOME])
print(f"\nwords_per_turn alone: r={r_vol:.3f}, p={p_vol:.4f}, R2={r_vol**2:.4f}")


# ============================================================
# 5. Cognitive complexity composite, volume-controlled
# ============================================================

print("\n" + "="*80)
print("SECTION 5: Cognitive Complexity Composite -- Volume Control")
print("="*80)

# Composite = tentative + certainty + causal + insight rates
cog_features = ['tentative_rate', 'certainty_rate', 'causal_rate', 'insight_rate']
missing = [f for f in cog_features if f not in df.columns]
if missing:
    print(f"[WARNING] Missing features: {missing}")
else:
    df['cognitive_complexity'] = df[cog_features].sum(axis=1)

    d = df[[OUTCOME, 'cognitive_complexity', VOLUME_VAR]].dropna()

    # Raw
    raw_r, raw_p = stats.pearsonr(d['cognitive_complexity'], d[OUTCOME])
    print(f"Raw:     r = {raw_r:.3f}, p = {raw_p:.4f}")

    # Partial
    part_r, part_p = partial_corr('cognitive_complexity', OUTCOME, VOLUME_VAR, d)
    print(f"Partial: r = {part_r:.3f}, p = {part_p:.4f}")

    # Volume correlation
    vol_r, vol_p = stats.pearsonr(d['cognitive_complexity'], d[VOLUME_VAR])
    print(f"Composite correlation with volume: r = {vol_r:.3f}, p = {vol_p:.4f}")

    if part_p < 0.05:
        print("[OK] Cognitive complexity composite SURVIVES volume control")
    else:
        print("[FAIL] Cognitive complexity composite KILLED by volume control")

    # Individual components
    print("\nIndividual components:")
    for feat in cog_features:
        d2 = df[[feat, OUTCOME, VOLUME_VAR]].dropna()
        rr, rp = stats.pearsonr(d2[feat], d2[OUTCOME])
        pr, pp = partial_corr(feat, OUTCOME, VOLUME_VAR, d2)
        status = "[OK]" if pp < 0.05 else "[FAIL]"
        print(f"  {feat:<20} raw r={rr:.3f} (p={rp:.4f})  partial r={pr:.3f} (p={pp:.4f}) {status}")


# ============================================================
# 6. Sentence length decomposition
# ============================================================

print("\n" + "="*80)
print("SECTION 6: Sentence Length Decomposition")
print("="*80)

# avg_sentence_len = words_per_turn / sentences_per_turn (approximately)
# But we may not have sentences_per_turn directly.
# We can compute: sentences_per_turn = words_per_turn / avg_sentence_len

if 'avg_sentence_len' in df.columns:
    df['sentences_per_turn'] = df['words_per_turn'] / df['avg_sentence_len']

    d = df[[OUTCOME, 'avg_sentence_len', VOLUME_VAR, 'sentences_per_turn']].dropna()

    # Raw correlations
    r_sl, p_sl = stats.pearsonr(d['avg_sentence_len'], d[OUTCOME])
    r_wpt, p_wpt = stats.pearsonr(d[VOLUME_VAR], d[OUTCOME])
    r_spt, p_spt = stats.pearsonr(d['sentences_per_turn'], d[OUTCOME])

    print(f"avg_sentence_len ~ si_mean:   r = {r_sl:.3f}, p = {p_sl:.4f}")
    print(f"words_per_turn ~ si_mean:     r = {r_wpt:.3f}, p = {p_wpt:.4f}")
    print(f"sentences_per_turn ~ si_mean: r = {r_spt:.3f}, p = {p_spt:.4f}")

    # Partial: sentence_length | total_words
    pr_sl, pp_sl = partial_corr('avg_sentence_len', OUTCOME, VOLUME_VAR, d)
    print(f"\nPartial correlation: avg_sentence_len ~ si_mean | words_per_turn")
    print(f"  r = {pr_sl:.3f}, p = {pp_sl:.4f}")

    if pp_sl < 0.05:
        print("  [OK] Sentence length effect is NOT just total words")
    else:
        print("  [FAIL] Sentence length effect is driven by total word count")

    # Partial: words_per_turn | avg_sentence_len
    pr_wpt, pp_wpt = partial_corr(VOLUME_VAR, OUTCOME, 'avg_sentence_len', d)
    print(f"\nPartial correlation: words_per_turn ~ si_mean | avg_sentence_len")
    print(f"  r = {pr_wpt:.3f}, p = {pp_wpt:.4f}")

    if pp_wpt < 0.05:
        print("  [OK] Word count effect persists beyond sentence length")
    else:
        print("  [FAIL] Word count effect explained by sentence length")

    # Partial: sentence_length | sentences_per_turn
    pr_sl2, pp_sl2 = partial_corr('avg_sentence_len', OUTCOME, 'sentences_per_turn', d)
    print(f"\nPartial correlation: avg_sentence_len ~ si_mean | sentences_per_turn")
    print(f"  r = {pr_sl2:.3f}, p = {pp_sl2:.4f}")

    # Inter-correlations
    r_sl_wpt, _ = stats.pearsonr(d['avg_sentence_len'], d[VOLUME_VAR])
    r_sl_spt, _ = stats.pearsonr(d['avg_sentence_len'], d['sentences_per_turn'])
    r_wpt_spt, _ = stats.pearsonr(d[VOLUME_VAR], d['sentences_per_turn'])

    print(f"\nInter-correlations:")
    print(f"  avg_sentence_len ~ words_per_turn:     r = {r_sl_wpt:.3f}")
    print(f"  avg_sentence_len ~ sentences_per_turn:  r = {r_sl_spt:.3f}")
    print(f"  words_per_turn ~ sentences_per_turn:    r = {r_wpt_spt:.3f}")
else:
    print("[WARNING] avg_sentence_len not found in data")


# ============================================================
# 7. Clean summary table
# ============================================================

print("\n" + "="*80)
print("SECTION 7: Summary Table -- What Survives Volume Control")
print("="*80)

summary = results_df[['feature', 'n', 'raw_r', 'raw_p', 'partial_r', 'partial_p',
                       'r_with_volume', 'pct_change']].copy()
summary['raw_sig'] = summary['raw_p'].apply(lambda p: '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else '')))
summary['partial_sig'] = summary['partial_p'].apply(lambda p: '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else ('~' if p < 0.10 else ''))))
summary['verdict'] = summary.apply(
    lambda row: 'SURVIVES' if row['partial_p'] < 0.05
    else ('MARGINAL' if row['partial_p'] < 0.10 else 'KILLED'), axis=1)

print(summary.to_string(index=False))


# ============================================================
# Save markdown report
# ============================================================

report_path = "<ROOT>/screen_data/agent/agent_arena/arena_volume_controlled_linguistics.md"

with open(report_path, 'w') as f:
    f.write("# Arena Linguistic Features: Volume-Controlled Analysis\n\n")
    f.write("**Date**: 2026-03-26\n")
    f.write("**Dataset**: Arena agent conversations (linguistic_features.csv + arena_analysis_expanded.csv)\n")
    f.write(f"**N**: {len(df)} participants\n")
    f.write("**Key question**: Which linguistic correlates of SI survive after controlling for conversational volume (words_per_turn)?\n\n")

    f.write("## Background\n\n")
    f.write("The structural deep dive showed that most arena findings had a volume confound -- participants who talk more ")
    f.write("in the arena tend to have higher SI. Raw linguistic correlations (e.g., sentence length r=0.573, insight r=-0.486) ")
    f.write("were never volume-controlled. This analysis does it properly.\n\n")

    f.write("## Method\n\n")
    f.write("For each linguistic feature:\n")
    f.write("1. Raw Pearson correlation with si_mean\n")
    f.write("2. Partial correlation with si_mean controlling for words_per_turn\n")
    f.write("3. Residualized features (regressed on words_per_turn) correlated with si_mean\n")
    f.write("4. Multivariate model using residualized features\n\n")

    # Summary table
    f.write("## Results: What Survives Volume Control\n\n")
    f.write("| Feature | Raw r | Raw p | Partial r | Partial p | r w/ Volume | Verdict |\n")
    f.write("|---------|-------|-------|-----------|-----------|-------------|----------|\n")
    for _, row in summary.iterrows():
        f.write(f"| {row['feature']} | {row['raw_r']:.3f}{row['raw_sig']} | {row['raw_p']:.4f} | "
                f"{row['partial_r']:.3f}{row['partial_sig']} | {row['partial_p']:.4f} | "
                f"{row['r_with_volume']:.3f} | {row['verdict']} |\n")

    f.write(f"\n**Survived (p<0.05)**: {len(survivors)} features\n")
    for _, row in survivors.iterrows():
        f.write(f"- {row['feature']}: raw r={row['raw_r']:.3f} -> partial r={row['partial_r']:.3f}\n")

    f.write(f"\n**Marginal (0.05<=p<0.10)**: {len(marginal)} features\n")
    for _, row in marginal.iterrows():
        f.write(f"- {row['feature']}: raw r={row['raw_r']:.3f} -> partial r={row['partial_r']:.3f}\n")

    f.write(f"\n**Killed by volume**: {len(killed)} features\n")
    for _, row in killed.iterrows():
        f.write(f"- {row['feature']}: raw r={row['raw_r']:.3f} -> partial r={row['partial_r']:.3f}\n")

    # Rate features
    f.write("\n## Rate-Based Features: Volume Independence\n\n")
    f.write("Rate features (per-word) are theoretically volume-independent. ")
    f.write("If they still correlate with words_per_turn, it means verbose users have ")
    f.write("systematically different word choice -- a real stylistic signal, not an artifact.\n\n")
    f.write("| Feature | r with volume | p | Volume-independent? |\n")
    f.write("|---------|--------------|---|--------------------|\n")
    for feat in rate_features:
        d = df[[feat, VOLUME_VAR]].dropna()
        r, p = stats.pearsonr(d[feat], d[VOLUME_VAR])
        indep = "Yes" if p > 0.05 else f"No (r={r:.3f})"
        f.write(f"| {feat} | {r:.3f} | {p:.4f} | {indep} |\n")

    # Residualized model
    f.write("\n## Multivariate Residualized Model\n\n")
    f.write(f"- **Raw model** (all features including volume): R2 = {r2_raw:.4f}, adj R2 = {r2_adj_raw:.4f}\n")
    f.write(f"- **Residualized model** (volume regressed out): R2 = {r2:.4f}, adj R2 = {r2_adj:.4f}\n")
    f.write(f"- **Volume alone**: r = {r_vol:.3f}, R2 = {r_vol**2:.4f}\n")
    f.write(f"- **Variance attributable to volume**: {r2_raw - r2:.4f} ({(r2_raw - r2)/r2_raw:.1%} of total model)\n\n")

    f.write("Top residualized predictors (standardized betas):\n\n")
    f.write("| Feature | Beta |\n")
    f.write("|---------|------|\n")
    for _, row in coef_df.head(10).iterrows():
        f.write(f"| {row['feature']} | {row['coef']:.4f} |\n")

    # Cognitive complexity
    f.write("\n## Cognitive Complexity Composite\n\n")
    f.write("Composite = tentative_rate + certainty_rate + causal_rate + insight_rate\n\n")
    if 'cognitive_complexity' in df.columns:
        f.write(f"- **Raw**: r = {raw_r:.3f}, p = {raw_p:.4f}\n")
        f.write(f"- **Partial (controlling volume)**: r = {part_r:.3f}, p = {part_p:.4f}\n")
        f.write(f"- **Composite-volume correlation**: r = {vol_r:.3f}\n")
        if part_p < 0.05:
            f.write("- **Verdict**: [OK] SURVIVES volume control\n")
        else:
            f.write("- **Verdict**: [FAIL] KILLED by volume control\n")

    # Sentence length decomposition
    f.write("\n## Sentence Length Decomposition\n\n")
    f.write("sentence_length = words_per_turn / sentences_per_turn\n\n")
    if 'sentences_per_turn' in df.columns:
        f.write(f"- avg_sentence_len ~ si_mean: r = {r_sl:.3f} (p = {p_sl:.4f})\n")
        f.write(f"- words_per_turn ~ si_mean: r = {r_wpt:.3f} (p = {p_wpt:.4f})\n")
        f.write(f"- sentences_per_turn ~ si_mean: r = {r_spt:.3f} (p = {p_spt:.4f})\n\n")
        f.write(f"Partial: avg_sentence_len ~ si_mean | words_per_turn: r = {pr_sl:.3f} (p = {pp_sl:.4f})\n")
        f.write(f"Partial: words_per_turn ~ si_mean | avg_sentence_len: r = {pr_wpt:.3f} (p = {pp_wpt:.4f})\n\n")
        if pp_sl < 0.05:
            f.write("**Sentence length has unique predictive value beyond total word count.**\n")
        else:
            f.write("**Sentence length effect is driven primarily by total word count.**\n")
        if pp_wpt < 0.05:
            f.write("**Word count also has unique predictive value beyond sentence length.**\n")
        else:
            f.write("**Word count effect is fully captured by sentence length.**\n")

    f.write("\n## Interpretation\n\n")
    f.write("*To be filled after reviewing results above.*\n")

print(f"\n[OK] Report saved to: {report_path}")
print(f"[OK] Script saved to: <ROOT>/screen_data/agent/agent_arena/volume_controlled_analysis.py")
