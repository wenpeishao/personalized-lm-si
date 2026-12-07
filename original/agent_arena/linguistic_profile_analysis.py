"""
Comprehensive Linguistic Profile Analysis of Arena Conversations
Extracts per-person linguistic features from all conversation turns,
correlates with EMA outcomes, and performs clustering.
"""

import json
import re
import numpy as np
import pandas as pd
from collections import Counter, defaultdict
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from scipy.cluster.hierarchy import linkage, fcluster
from statsmodels.stats.multitest import multipletests
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 1. LOAD DATA
# ============================================================
print("[INFO] Loading data...")
with open("<ROOT>/screen_data/agent/agent_arena/results/arena_results.json") as f:
    arena = json.load(f)

ema = pd.read_csv("<ROOT>/screen_data/agent/agent_arena/arena_analysis_expanded.csv")

conversations = arena["conversations"]
print(f"  Conversations: {len(conversations)}")
print(f"  EMA participants: {len(ema)}")

# ============================================================
# 2. EXTRACT ALL TURNS PER PERSON
# ============================================================
print("[INFO] Extracting per-person text...")
person_texts = defaultdict(list)  # pid -> list of text strings (one per turn)

for conv in conversations:
    for turn in conv["conversation"]:
        pid = turn["speaker"]
        text = turn["text"]
        if text and isinstance(text, str):
            person_texts[pid].append(text)

pids = sorted(person_texts.keys())
print(f"  Unique speakers: {len(pids)}")
for pid in pids[:3]:
    print(f"    {pid}: {len(person_texts[pid])} turns")

# Also extract turns with position info for temporal analysis
person_turns_with_pos = defaultdict(list)  # pid -> list of (turn_position, text)
for conv in conversations:
    turns = conv["conversation"]
    for i, turn in enumerate(turns):
        pid = turn["speaker"]
        text = turn["text"]
        if text and isinstance(text, str):
            # turn position within conversation (0-indexed)
            person_turns_with_pos[pid].append((i, text, len(turns)))

# ============================================================
# 3. DEFINE LINGUISTIC FEATURE EXTRACTORS
# ============================================================

def tokenize(text):
    """Simple whitespace + punctuation tokenizer, lowercase."""
    return re.findall(r"[a-z']+", text.lower())

def count_pattern(tokens, word_set):
    """Count how many tokens are in the word set."""
    return sum(1 for t in tokens if t in word_set)

# --- Word lists ---
FIRST_PERSON_SG = {"i", "me", "my", "mine", "myself"}
FIRST_PERSON_PL = {"we", "us", "our", "ours", "ourselves"}
SECOND_PERSON = {"you", "your", "yours", "yourself", "yourselves"}
THIRD_PERSON = {"he", "she", "they", "him", "her", "them", "his", "their",
                "theirs", "himself", "herself", "themselves", "hers"}

TENTATIVE = {"maybe", "perhaps", "might", "could", "possibly", "guess", "suppose",
             "probably", "likely", "seem", "seems", "appeared", "apparently"}
CERTAINTY = {"always", "never", "definitely", "absolutely", "certainly", "sure",
             "totally", "clearly", "obviously", "undoubtedly", "exactly", "completely"}
CAUSAL = {"because", "reason", "cause", "since", "therefore", "why", "so",
          "hence", "thus", "consequently", "result"}
INSIGHT = {"think", "know", "consider", "understand", "realize", "feel", "believe",
           "thought", "knew", "felt", "noticed", "recognized", "aware", "sense"}
NEGATION = {"not", "no", "never", "neither", "nobody", "nothing", "nowhere",
            "don't", "cant", "can't", "won't", "wont", "wouldn't", "shouldn't",
            "couldn't", "doesn't", "didn't", "isn't", "aren't", "wasn't", "weren't",
            "hasn't", "haven't", "hadn't"}

POSITIVE_EMOTION = {"happy", "love", "good", "great", "nice", "hope", "care",
                    "enjoy", "fun", "glad", "wonderful", "awesome", "amazing",
                    "beautiful", "excellent", "fantastic", "lovely", "pleased",
                    "grateful", "thankful", "blessed", "proud", "excited",
                    "cheerful", "joyful", "delighted", "comfortable", "peaceful"}
NEGATIVE_EMOTION = {"sad", "angry", "hate", "bad", "terrible", "awful", "hurt",
                    "pain", "scared", "worried", "afraid", "anxious", "depressed",
                    "lonely", "miserable", "frustrated", "disappointed", "upset",
                    "hopeless", "helpless", "worthless", "guilty", "ashamed",
                    "overwhelmed", "exhausted", "stressed", "suffering", "crying",
                    "cry", "cried", "tears"}
PROFANITY = {"fuck", "fucking", "fucked", "shit", "damn", "ass", "bitch",
             "hell", "crap", "bullshit", "goddamn", "wtf", "stfu", "lmao",
             "dammit", "piss", "bastard", "suck", "sucks", "sucked"}

HEDGE_PHRASES = ["kind of", "sort of", "i think", "i guess", "i mean",
                 "you know", "i feel like", "i don't know", "not sure",
                 "in a way", "a little", "a bit"]

def extract_features_from_texts(texts):
    """Extract all linguistic features from a list of text turns."""
    all_tokens = []
    all_texts_lower = []
    n_turns = len(texts)

    n_questions = 0
    n_exclamations = 0
    n_ellipsis = 0
    sentence_lengths = []
    turn_has_emotion = 0

    for text in texts:
        tokens = tokenize(text)
        all_tokens.extend(tokens)
        text_lower = text.lower()
        all_texts_lower.append(text_lower)

        # Questions, exclamations, ellipsis per turn
        n_questions += text.count("?")
        n_exclamations += text.count("!")
        n_ellipsis += text.count("...")

        # Sentence lengths
        sentences = re.split(r'[.!?]+', text)
        for s in sentences:
            words = tokenize(s)
            if len(words) > 0:
                sentence_lengths.append(len(words))

        # Emotion presence
        t = tokenize(text)
        has_pos = any(w in POSITIVE_EMOTION for w in t)
        has_neg = any(w in NEGATIVE_EMOTION for w in t)
        if has_pos or has_neg:
            turn_has_emotion += 1

    total_words = len(all_tokens)
    if total_words == 0:
        return None

    unique_words = len(set(all_tokens))
    total_chars = sum(len(t) for t in all_tokens)

    # Hedge phrase counting
    combined_text = " ".join(all_texts_lower)
    hedge_count = sum(combined_text.count(h) for h in HEDGE_PHRASES)

    features = {}

    # Pronoun rates
    features["1st_sg_rate"] = count_pattern(all_tokens, FIRST_PERSON_SG) / total_words
    features["1st_pl_rate"] = count_pattern(all_tokens, FIRST_PERSON_PL) / total_words
    features["2nd_rate"] = count_pattern(all_tokens, SECOND_PERSON) / total_words
    features["3rd_rate"] = count_pattern(all_tokens, THIRD_PERSON) / total_words

    # Cognitive complexity
    features["tentative_rate"] = count_pattern(all_tokens, TENTATIVE) / total_words
    features["certainty_rate"] = count_pattern(all_tokens, CERTAINTY) / total_words
    features["causal_rate"] = count_pattern(all_tokens, CAUSAL) / total_words
    features["insight_rate"] = count_pattern(all_tokens, INSIGHT) / total_words
    features["negation_rate"] = count_pattern(all_tokens, NEGATION) / total_words

    # Emotional language
    features["pos_emotion_rate"] = count_pattern(all_tokens, POSITIVE_EMOTION) / total_words
    features["neg_emotion_rate"] = count_pattern(all_tokens, NEGATIVE_EMOTION) / total_words
    features["profanity_rate"] = count_pattern(all_tokens, PROFANITY) / total_words
    features["emotion_turn_prop"] = turn_has_emotion / n_turns if n_turns > 0 else 0

    # Conversational style
    features["avg_sentence_len"] = np.mean(sentence_lengths) if sentence_lengths else 0
    features["type_token_ratio"] = unique_words / total_words
    features["question_rate"] = n_questions / n_turns if n_turns > 0 else 0
    features["exclamation_rate"] = n_exclamations / n_turns if n_turns > 0 else 0
    features["ellipsis_rate"] = n_ellipsis / n_turns if n_turns > 0 else 0
    features["avg_word_length"] = total_chars / total_words
    features["hedge_rate"] = hedge_count / total_words
    features["words_per_turn"] = total_words / n_turns if n_turns > 0 else 0

    return features

# ============================================================
# 4. EXTRACT FEATURES FOR ALL PERSONS
# ============================================================
print("[INFO] Extracting linguistic features for all persons...")
feature_rows = []

for pid in pids:
    texts = person_texts[pid]
    feats = extract_features_from_texts(texts)
    if feats is not None:
        feats["pid"] = pid
        feats["n_turns"] = len(texts)
        feature_rows.append(feats)

feat_df = pd.DataFrame(feature_rows)
print(f"  Feature matrix: {feat_df.shape}")

# ============================================================
# 5. TEMPORAL ANALYSIS (EARLY vs LATE TURNS)
# ============================================================
print("[INFO] Computing early vs late turn features...")

# For each person, split their turns into early (positions 0-4 in conv) and late (positions 15-19)
person_early = defaultdict(list)
person_late = defaultdict(list)

for conv in conversations:
    turns = conv["conversation"]
    n = len(turns)
    for i, turn in enumerate(turns):
        pid = turn["speaker"]
        text = turn["text"]
        if not text or not isinstance(text, str):
            continue
        # Use absolute position: first 5 turns = early, last 5 = late
        if i < 5:
            person_early[pid].append(text)
        if i >= max(n - 5, 5):  # last 5 turns
            person_late[pid].append(text)

temporal_rows = []
for pid in pids:
    early_texts = person_early.get(pid, [])
    late_texts = person_late.get(pid, [])
    if len(early_texts) < 10 or len(late_texts) < 10:
        continue

    early_feats = extract_features_from_texts(early_texts)
    late_feats = extract_features_from_texts(late_texts)

    if early_feats is None or late_feats is None:
        continue

    delta = {}
    delta["pid"] = pid
    for key in early_feats:
        delta[f"early_{key}"] = early_feats[key]
        delta[f"late_{key}"] = late_feats[key]
        delta[f"delta_{key}"] = late_feats[key] - early_feats[key]

    temporal_rows.append(delta)

temporal_df = pd.DataFrame(temporal_rows)
print(f"  Temporal feature matrix: {temporal_df.shape}")

# ============================================================
# 6. MERGE WITH EMA AND COMPUTE CORRELATIONS
# ============================================================
print("[INFO] Merging with EMA data and computing correlations...")

merged = feat_df.merge(ema, on="pid", how="inner")
print(f"  Merged: {merged.shape[0]} participants")

# Define EMA outcomes
ema_outcomes = ["si_mean", "si_max", "burden_mean", "belong_mean", "na_mean_sum",
                "pa_mean_sum", "passive_si_mean", "active_si_mean", "planning_mean",
                "desire_mean", "perceived_burden_mean", "thwarted_belong_mean",
                "pa_mean", "na_mean", "si_total_mean"]

# Filter to outcomes that exist
ema_outcomes = [o for o in ema_outcomes if o in merged.columns]

# Linguistic features
ling_features = [c for c in feat_df.columns if c not in ["pid", "n_turns"]]

# Full correlation matrix
print("[INFO] Computing correlation matrix...")
corr_results = []

for feat in ling_features:
    for outcome in ema_outcomes:
        x = merged[feat].values
        y = merged[outcome].values
        mask = ~(np.isnan(x) | np.isnan(y))
        if mask.sum() < 10:
            continue
        r, p = stats.pearsonr(x[mask], y[mask])
        rho, p_spearman = stats.spearmanr(x[mask], y[mask])
        corr_results.append({
            "feature": feat,
            "outcome": outcome,
            "pearson_r": r,
            "pearson_p": p,
            "spearman_rho": rho,
            "spearman_p": p_spearman,
            "n": mask.sum()
        })

corr_df = pd.DataFrame(corr_results)

# FDR correction
if len(corr_df) > 0:
    reject, pvals_fdr, _, _ = multipletests(corr_df["pearson_p"].values, method="fdr_bh")
    corr_df["pearson_p_fdr"] = pvals_fdr
    corr_df["sig_uncorrected"] = corr_df["pearson_p"] < 0.05
    corr_df["sig_fdr"] = pvals_fdr < 0.05

# ============================================================
# 7. TOP PREDICTORS OF si_mean
# ============================================================
print("\n" + "="*70)
print("TOP 10 LINGUISTIC PREDICTORS OF si_mean")
print("="*70)

si_corrs = corr_df[corr_df["outcome"] == "si_mean"].copy()
si_corrs["abs_r"] = si_corrs["pearson_r"].abs()
si_corrs = si_corrs.sort_values("abs_r", ascending=False)

top10 = si_corrs.head(10)
for _, row in top10.iterrows():
    sig = "[FDR]" if row["sig_fdr"] else ("[p<.05]" if row["sig_uncorrected"] else "[ns]")
    print(f"  {row['feature']:25s}  r={row['pearson_r']:+.3f}  p={row['pearson_p']:.4f}  {sig}")

# ============================================================
# 8. PRONOUN SHIFT ANALYSIS
# ============================================================
print("\n" + "="*70)
print("PRONOUN SHIFT ANALYSIS")
print("="*70)
print("Where does pronoun usage shift for high-SI agents?")

pronoun_feats = ["1st_sg_rate", "1st_pl_rate", "2nd_rate", "3rd_rate"]
for feat in pronoun_feats:
    r = si_corrs[si_corrs["feature"] == feat]["pearson_r"].values[0] if feat in si_corrs["feature"].values else np.nan
    p = si_corrs[si_corrs["feature"] == feat]["pearson_p"].values[0] if feat in si_corrs["feature"].values else np.nan
    print(f"  {feat:20s} x si_mean:  r={r:+.3f}  p={p:.4f}")

# Median split analysis
median_si = merged["si_mean"].median()
low_si = merged[merged["si_mean"] <= median_si]
high_si = merged[merged["si_mean"] > median_si]

print(f"\n  Median SI = {median_si:.2f}")
print(f"  Low SI group (n={len(low_si)}), High SI group (n={len(high_si)})")
print(f"\n  {'Feature':25s} {'Low SI mean':>12s} {'High SI mean':>12s} {'Diff':>10s}  {'t-stat':>8s} {'p':>8s}")
print(f"  {'-'*85}")

for feat in pronoun_feats:
    low_vals = low_si[feat].values
    high_vals = high_si[feat].values
    t_stat, p_val = stats.ttest_ind(low_vals, high_vals)
    print(f"  {feat:25s} {low_vals.mean():12.5f} {high_vals.mean():12.5f} {high_vals.mean()-low_vals.mean():+10.5f}  {t_stat:8.3f} {p_val:8.4f}")

# ============================================================
# 9. FULL CORRELATION HEATMAP DATA
# ============================================================
print("\n" + "="*70)
print("SIGNIFICANT CORRELATIONS (p < 0.05 uncorrected)")
print("="*70)

sig_corrs = corr_df[corr_df["sig_uncorrected"]].sort_values("pearson_r")
print(f"  Total significant: {len(sig_corrs)} / {len(corr_df)}")
print(f"  FDR-significant: {corr_df['sig_fdr'].sum()}")

print(f"\n  {'Feature':25s} {'Outcome':25s} {'r':>7s} {'p':>8s} {'FDR':>5s}")
print(f"  {'-'*75}")
for _, row in sig_corrs.iterrows():
    fdr = "*" if row["sig_fdr"] else ""
    print(f"  {row['feature']:25s} {row['outcome']:25s} {row['pearson_r']:+.3f} {row['pearson_p']:8.4f} {fdr:>5s}")

# ============================================================
# 10. TEMPORAL DELTA ANALYSIS
# ============================================================
print("\n" + "="*70)
print("TEMPORAL SHIFT ANALYSIS (Early vs Late turns)")
print("="*70)

temporal_merged = temporal_df.merge(ema[["pid", "si_mean"]], on="pid", how="inner")
delta_cols = [c for c in temporal_df.columns if c.startswith("delta_")]

print(f"\n  {'Delta Feature':30s} {'Mean delta':>12s} {'r with SI':>10s} {'p':>8s}")
print(f"  {'-'*65}")

temporal_corrs = []
for col in sorted(delta_cols):
    x = temporal_merged[col].values
    y = temporal_merged["si_mean"].values
    mask = ~(np.isnan(x) | np.isnan(y))
    if mask.sum() < 10:
        continue
    r, p = stats.pearsonr(x[mask], y[mask])
    mean_delta = np.nanmean(x)
    temporal_corrs.append({"feature": col, "mean_delta": mean_delta, "r": r, "p": p})
    sig = "*" if p < 0.05 else ""
    print(f"  {col:30s} {mean_delta:+12.5f} {r:+10.3f} {p:8.4f} {sig}")

temporal_corr_df = pd.DataFrame(temporal_corrs)

# Also show overall early vs late means
print(f"\n  OVERALL EARLY vs LATE MEANS (all participants):")
early_cols = [c for c in temporal_df.columns if c.startswith("early_") and not c.startswith("early_pid")]
for ec in sorted(early_cols):
    feat_name = ec.replace("early_", "")
    lc = f"late_{feat_name}"
    dc = f"delta_{feat_name}"
    if lc in temporal_df.columns:
        early_m = temporal_df[ec].mean()
        late_m = temporal_df[lc].mean()
        delta_m = temporal_df[dc].mean()
        t, p = stats.ttest_rel(temporal_df[ec].values, temporal_df[lc].values)
        sig = "*" if p < 0.05 else ""
        print(f"    {feat_name:25s}  early={early_m:.5f}  late={late_m:.5f}  delta={delta_m:+.5f}  t={t:.2f}  p={p:.4f} {sig}")

# ============================================================
# 11. CLUSTERING ANALYSIS
# ============================================================
print("\n" + "="*70)
print("LINGUISTIC FINGERPRINT CLUSTERING")
print("="*70)

# Standardize features
X = merged[ling_features].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Handle NaN
X_scaled = np.nan_to_num(X_scaled, nan=0.0)

cluster_results = {}
for k in [2, 3, 4]:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    merged[f"cluster_k{k}"] = labels

    print(f"\n  K={k} CLUSTERING:")
    for c in range(k):
        mask = labels == c
        n_c = mask.sum()
        si_vals = merged.loc[mask, "si_mean"]
        print(f"    Cluster {c}: n={n_c}, SI mean={si_vals.mean():.2f} (sd={si_vals.std():.2f}), SI range=[{si_vals.min():.2f}, {si_vals.max():.2f}]")

        # Top distinguishing features
        cluster_means = X_scaled[mask].mean(axis=0)
        overall_means = X_scaled.mean(axis=0)  # should be ~0 after scaling
        diffs = cluster_means - overall_means
        top_idx = np.argsort(np.abs(diffs))[::-1][:5]
        print(f"      Top features: ", end="")
        for idx in top_idx:
            direction = "HIGH" if diffs[idx] > 0 else "LOW"
            print(f"{ling_features[idx]}({direction},{diffs[idx]:+.2f}) ", end="")
        print()

    # ANOVA: do clusters differ on SI?
    groups = [merged.loc[labels == c, "si_mean"].dropna().values for c in range(k)]
    groups = [g for g in groups if len(g) > 1]
    if len(groups) >= 2:
        f_stat, p_val = stats.f_oneway(*groups)
        print(f"    ANOVA F={f_stat:.2f}, p={p_val:.4f}")

    cluster_results[k] = labels

# ============================================================
# 12. DETAILED K=3 CLUSTER PROFILES
# ============================================================
print("\n" + "="*70)
print("DETAILED K=3 CLUSTER PROFILES")
print("="*70)

k3_labels = cluster_results[3]
for c in range(3):
    mask = k3_labels == c
    print(f"\n  CLUSTER {c} (n={mask.sum()}):")
    for feat in ling_features:
        cluster_m = merged.loc[mask, feat].mean()
        overall_m = merged[feat].mean()
        overall_sd = merged[feat].std()
        z = (cluster_m - overall_m) / overall_sd if overall_sd > 0 else 0
        if abs(z) > 0.5:
            direction = "HIGH" if z > 0 else "LOW"
            print(f"    {feat:25s}: {cluster_m:.5f} (z={z:+.2f}, {direction})")

    # EMA profile
    print(f"    --- EMA Profile ---")
    for outcome in ema_outcomes:
        if outcome in merged.columns:
            cluster_m = merged.loc[mask, outcome].mean()
            overall_m = merged[outcome].mean()
            overall_sd = merged[outcome].std()
            z = (cluster_m - overall_m) / overall_sd if overall_sd > 0 else 0
            if abs(z) > 0.3:
                print(f"    {outcome:25s}: {cluster_m:.3f} (z={z:+.2f})")

# ============================================================
# 13. COGNITIVE COMPLEXITY COMPOSITE
# ============================================================
print("\n" + "="*70)
print("COGNITIVE COMPLEXITY ANALYSIS")
print("="*70)

# Composite: tentative + certainty + causal + insight
merged["cog_complexity"] = (merged["tentative_rate"] + merged["certainty_rate"] +
                            merged["causal_rate"] + merged["insight_rate"])
merged["cert_tent_ratio"] = merged["certainty_rate"] / (merged["tentative_rate"] + 1e-8)
merged["neg_pos_ratio"] = merged["neg_emotion_rate"] / (merged["pos_emotion_rate"] + 1e-8)

extra_feats = ["cog_complexity", "cert_tent_ratio", "neg_pos_ratio"]
for feat in extra_feats:
    for outcome in ["si_mean", "na_mean", "pa_mean"]:
        if outcome not in merged.columns:
            continue
        x = merged[feat].values
        y = merged[outcome].values
        mask = ~(np.isnan(x) | np.isnan(y))
        if mask.sum() < 10:
            continue
        r, p = stats.pearsonr(x[mask], y[mask])
        sig = "*" if p < 0.05 else ""
        print(f"  {feat:25s} x {outcome:20s}: r={r:+.3f}  p={p:.4f} {sig}")

# ============================================================
# 14. SAVE REPORT
# ============================================================
print("\n[INFO] Generating markdown report...")

report = []
report.append("# Arena Linguistic Profile Analysis")
report.append(f"**Date**: 2026-03-26")
report.append(f"**Dataset**: {len(conversations)} conversations, {len(pids)} unique speakers")
report.append(f"**Merged with EMA**: {merged.shape[0]} participants")
report.append("")

report.append("## 1. Pronoun Analysis")
report.append("")
report.append("### Pronoun rates x si_mean")
report.append("")
report.append("| Pronoun Category | r with si_mean | p-value | Interpretation |")
report.append("|---|---|---|---|")

for feat in pronoun_feats:
    row_data = si_corrs[si_corrs["feature"] == feat]
    if len(row_data) > 0:
        r = row_data["pearson_r"].values[0]
        p = row_data["pearson_p"].values[0]
        if feat == "1st_sg_rate":
            interp = "Lower self-reference in high-SI" if r < 0 else "Higher self-reference in high-SI"
        elif feat == "2nd_rate":
            interp = "More other-directed in high-SI" if r > 0 else "Less other-directed in high-SI"
        elif feat == "3rd_rate":
            interp = "More detached/narrative in high-SI" if r > 0 else "Less detached in high-SI"
        elif feat == "1st_pl_rate":
            interp = "More collective in high-SI" if r > 0 else "Less collective in high-SI"
        else:
            interp = ""
        sig = "**" if p < 0.05 else ""
        report.append(f"| {feat} | {r:+.3f}{sig} | {p:.4f} | {interp} |")

report.append("")
report.append("### Median Split (Low vs High SI)")
report.append("")
report.append("| Feature | Low SI Mean | High SI Mean | Difference | t-stat | p |")
report.append("|---|---|---|---|---|---|")
for feat in pronoun_feats:
    low_vals = low_si[feat].values
    high_vals = high_si[feat].values
    t_stat, p_val = stats.ttest_ind(low_vals, high_vals)
    sig = "**" if p_val < 0.05 else ""
    report.append(f"| {feat} | {low_vals.mean():.5f} | {high_vals.mean():.5f} | {high_vals.mean()-low_vals.mean():+.5f} | {t_stat:.3f} | {p_val:.4f}{sig} |")

report.append("")
report.append("## 2. Full Correlation Matrix: Linguistic Features x EMA Outcomes")
report.append("")

# Pivot table
pivot = corr_df.pivot_table(index="feature", columns="outcome", values="pearson_r")
report.append("### Pearson correlations (features as rows, outcomes as columns)")
report.append("")

# Build table header
outcomes_in_pivot = [o for o in ema_outcomes if o in pivot.columns]
header = "| Feature | " + " | ".join(outcomes_in_pivot) + " |"
sep = "|---|" + "|".join(["---"] * len(outcomes_in_pivot)) + "|"
report.append(header)
report.append(sep)

for feat in sorted(ling_features):
    if feat in pivot.index:
        vals = []
        for o in outcomes_in_pivot:
            r_val = pivot.loc[feat, o] if o in pivot.columns else np.nan
            # Check significance
            match = corr_df[(corr_df["feature"] == feat) & (corr_df["outcome"] == o)]
            if len(match) > 0 and match["sig_fdr"].values[0]:
                vals.append(f"**{r_val:+.3f}**")
            elif len(match) > 0 and match["sig_uncorrected"].values[0]:
                vals.append(f"*{r_val:+.3f}*")
            elif not np.isnan(r_val):
                vals.append(f"{r_val:+.3f}")
            else:
                vals.append("-")
        report.append(f"| {feat} | " + " | ".join(vals) + " |")

report.append("")
report.append("*Bold = FDR-significant (p<0.05), Italic = uncorrected p<0.05*")

report.append("")
report.append("## 3. Top 10 Linguistic Predictors of SI")
report.append("")
report.append("| Rank | Feature | r | p | FDR sig? |")
report.append("|---|---|---|---|---|")
for i, (_, row) in enumerate(top10.iterrows()):
    fdr = "Yes" if row["sig_fdr"] else "No"
    report.append(f"| {i+1} | {row['feature']} | {row['pearson_r']:+.3f} | {row['pearson_p']:.4f} | {fdr} |")

report.append("")
report.append("## 4. Cognitive Complexity Markers")
report.append("")
report.append("| Feature | r with si_mean | p |")
report.append("|---|---|---|")
cog_feats = ["tentative_rate", "certainty_rate", "causal_rate", "insight_rate", "negation_rate"]
for feat in cog_feats:
    row_data = si_corrs[si_corrs["feature"] == feat]
    if len(row_data) > 0:
        r = row_data["pearson_r"].values[0]
        p = row_data["pearson_p"].values[0]
        sig = "**" if p < 0.05 else ""
        report.append(f"| {feat} | {r:+.3f}{sig} | {p:.4f} |")

report.append("")
report.append("### Composite Measures")
report.append("")
for feat in extra_feats:
    x = merged[feat].values
    y = merged["si_mean"].values
    mask = ~(np.isnan(x) | np.isnan(y))
    if mask.sum() >= 10:
        r, p = stats.pearsonr(x[mask], y[mask])
        report.append(f"- **{feat}** x si_mean: r={r:+.3f}, p={p:.4f}")

report.append("")
report.append("## 5. Emotional Language")
report.append("")
report.append("| Feature | r with si_mean | p |")
report.append("|---|---|---|")
emo_feats = ["pos_emotion_rate", "neg_emotion_rate", "profanity_rate", "emotion_turn_prop"]
for feat in emo_feats:
    row_data = si_corrs[si_corrs["feature"] == feat]
    if len(row_data) > 0:
        r = row_data["pearson_r"].values[0]
        p = row_data["pearson_p"].values[0]
        sig = "**" if p < 0.05 else ""
        report.append(f"| {feat} | {r:+.3f}{sig} | {p:.4f} |")

report.append("")
report.append("## 6. Conversational Style")
report.append("")
report.append("| Feature | r with si_mean | p |")
report.append("|---|---|---|")
style_feats = ["avg_sentence_len", "type_token_ratio", "question_rate", "exclamation_rate",
               "ellipsis_rate", "avg_word_length", "hedge_rate", "words_per_turn"]
for feat in style_feats:
    row_data = si_corrs[si_corrs["feature"] == feat]
    if len(row_data) > 0:
        r = row_data["pearson_r"].values[0]
        p = row_data["pearson_p"].values[0]
        sig = "**" if p < 0.05 else ""
        report.append(f"| {feat} | {r:+.3f}{sig} | {p:.4f} |")

report.append("")
report.append("## 7. Temporal Shifts (Early vs Late Turns)")
report.append("")
report.append("### Overall Early-Late Shifts")
report.append("")
report.append("| Feature | Early Mean | Late Mean | Delta | paired t | p |")
report.append("|---|---|---|---|---|---|")
for ec in sorted(early_cols):
    feat_name = ec.replace("early_", "")
    lc = f"late_{feat_name}"
    dc = f"delta_{feat_name}"
    if lc in temporal_df.columns:
        early_m = temporal_df[ec].mean()
        late_m = temporal_df[lc].mean()
        delta_m = temporal_df[dc].mean()
        t, p = stats.ttest_rel(temporal_df[ec].values, temporal_df[lc].values)
        sig = "**" if p < 0.05 else ""
        report.append(f"| {feat_name} | {early_m:.5f} | {late_m:.5f} | {delta_m:+.5f} | {t:.2f} | {p:.4f}{sig} |")

report.append("")
report.append("### Do Temporal Deltas Predict SI?")
report.append("")
report.append("| Delta Feature | Mean Delta | r with SI | p |")
report.append("|---|---|---|---|")
if len(temporal_corr_df) > 0:
    temporal_corr_df_sorted = temporal_corr_df.sort_values("p")
    for _, row in temporal_corr_df_sorted.iterrows():
        sig = "**" if row["p"] < 0.05 else ""
        report.append(f"| {row['feature']} | {row['mean_delta']:+.5f} | {row['r']:+.3f} | {row['p']:.4f}{sig} |")

report.append("")
report.append("## 8. Linguistic Clustering")
report.append("")

for k in [2, 3, 4]:
    labels = cluster_results[k]
    report.append(f"### K={k}")
    report.append("")

    groups = [merged.loc[labels == c, "si_mean"].dropna().values for c in range(k)]
    groups_valid = [g for g in groups if len(g) > 1]
    if len(groups_valid) >= 2:
        f_stat, p_val = stats.f_oneway(*groups_valid)
        report.append(f"ANOVA: F={f_stat:.2f}, p={p_val:.4f}")
    report.append("")

    report.append("| Cluster | n | SI Mean | SI SD | SI Range |")
    report.append("|---|---|---|---|---|")
    for c in range(k):
        mask_c = labels == c
        si_vals = merged.loc[mask_c, "si_mean"]
        report.append(f"| {c} | {mask_c.sum()} | {si_vals.mean():.2f} | {si_vals.std():.2f} | [{si_vals.min():.2f}, {si_vals.max():.2f}] |")

    report.append("")
    report.append("**Cluster characterization (features with |z| > 0.5):**")
    report.append("")
    for c in range(k):
        mask_c = labels == c
        report.append(f"**Cluster {c}:**")
        chars = []
        for feat in ling_features:
            cluster_m = merged.loc[mask_c, feat].mean()
            overall_m = merged[feat].mean()
            overall_sd = merged[feat].std()
            z = (cluster_m - overall_m) / overall_sd if overall_sd > 0 else 0
            if abs(z) > 0.5:
                direction = "HIGH" if z > 0 else "LOW"
                chars.append(f"- {feat}: z={z:+.2f} ({direction})")
        if chars:
            report.append("\n".join(chars))
        else:
            report.append("- No features with |z| > 0.5")
        report.append("")

report.append("")
report.append("## 9. Key Findings Summary")
report.append("")

# Programmatically generate summary
report.append("### Pronoun Shift Direction")
# Which pronoun has strongest positive correlation with SI?
pronoun_si = si_corrs[si_corrs["feature"].isin(pronoun_feats)].sort_values("pearson_r", ascending=False)
if len(pronoun_si) > 0:
    top_pos = pronoun_si.iloc[0]
    top_neg = pronoun_si.iloc[-1]
    report.append(f"- Strongest positive pronoun predictor of SI: **{top_pos['feature']}** (r={top_pos['pearson_r']:+.3f})")
    report.append(f"- Strongest negative pronoun predictor of SI: **{top_neg['feature']}** (r={top_neg['pearson_r']:+.3f})")

report.append("")
report.append("### Non-Obvious Findings")

# Find features with unexpected strong correlations
non_obvious = si_corrs[si_corrs["sig_uncorrected"]].copy()
if len(non_obvious) > 0:
    for _, row in non_obvious.iterrows():
        report.append(f"- **{row['feature']}**: r={row['pearson_r']:+.3f} (p={row['pearson_p']:.4f})")
else:
    report.append("- No features reached uncorrected significance with si_mean")

report.append("")
report.append("---")
report.append("*Analysis script: <ROOT>/screen_data/agent/agent_arena/linguistic_profile_analysis.py*")

# Write report
report_path = "<ROOT>/screen_data/agent/agent_arena/arena_linguistic_profile.md"
with open(report_path, "w", encoding="utf-8") as f:
    f.write("\n".join(report))
print(f"\n[OK] Report saved to {report_path}")

# Also save correlation CSV for later use
corr_df.to_csv("<ROOT>/screen_data/agent/agent_arena/linguistic_correlations.csv", index=False)
print("[OK] Correlation matrix saved to linguistic_correlations.csv")

# Save feature matrix
feat_out = merged[["pid"] + ling_features + [f"cluster_k{k}" for k in [2,3,4]]].copy()
feat_out.to_csv("<ROOT>/screen_data/agent/agent_arena/linguistic_features.csv", index=False)
print("[OK] Feature matrix saved to linguistic_features.csv")

print("\n[OK] Analysis complete.")
