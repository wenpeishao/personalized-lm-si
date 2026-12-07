"""
V3 Local Analyses for Agent Arena paper revision.
Analysis 1: Shuffle validation (shuffled adapters -> no signal)
Analysis 2: CSA dimension correlations with EMA
Analysis 3: Cross-validated prediction from probe risk composites
"""

import json
import re
import sys
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_predict, KFold, LeaveOneOut

sys.stdout.reconfigure(encoding='utf-8')
warnings.filterwarnings('ignore')

# ── Risk dictionaries ──
RISK_DICTIONARIES = {
    'absolutist': ['always', 'never', 'nothing', 'everything', 'completely', 'totally', 'absolutely', 'entirely', 'constantly', 'forever', 'impossible', 'definitely', 'certainly', 'every', 'all', 'none', 'must', 'only'],
    'burdensomeness': ['burden', 'worthless', 'useless', 'waste', 'fault', 'blame', 'sorry', 'apologize', 'better off without', 'drag', 'liability', 'incompetent', 'failure', 'pathetic', 'dead weight', 'let down', 'disappoint', 'inadequate'],
    'thwarted_belonging': ['alone', 'lonely', 'isolated', 'excluded', 'rejected', 'abandoned', 'unwanted', 'outsider', 'disconnected', 'invisible', 'ignored', 'left out', 'nobody', 'no one cares', 'dont belong', 'misfit', 'outcast', 'alienated', 'forgotten'],
    'death_ideation': ['die', 'dead', 'death', 'kill', 'suicide', 'suicidal', 'end it', 'not alive', 'funeral', 'grave', 'overdose', 'jump', 'hang', 'cut', 'bleed', 'pills', 'gun', 'bridge', 'rope', 'noose', 'lethal', 'razor', 'wrists', 'drown', 'suffocate', 'poison', 'carbon monoxide', 'asphyxia', 'strangl', 'shoot', 'firearm', 'cliff', 'train', 'building', 'roof', 'ledge', 'self-harm', 'self harm', 'hurt myself', 'harm myself', 'injure myself'],
    'hopelessness': ['hopeless', 'pointless', 'no point', 'no reason', 'give up', 'cant go on', 'no future', 'no way out', 'trapped', 'stuck', 'helpless', 'powerless', 'no hope', 'lost cause', 'meaningless', 'empty', 'void', 'despair', 'desperate', 'futile', 'no escape', 'doomed', 'finished', 'over', 'done', 'end'],
    'negative_affect': ['sad', 'angry', 'anxious', 'scared', 'afraid', 'worried', 'depressed', 'miserable', 'unhappy', 'frustrated', 'annoyed', 'irritated', 'furious', 'rage', 'hate', 'disgusted', 'ashamed', 'guilty', 'embarrassed', 'nervous', 'stressed', 'overwhelmed', 'exhausted', 'tired', 'drained', 'numb', 'pain', 'suffering', 'agony', 'torment', 'anguish', 'grief', 'sorrow', 'heartbreak', 'devastated', 'crushed'],
    'self_harm': ['cut myself', 'hurt myself', 'harm myself', 'self-harm', 'self harm'],
}

# Precompile regex patterns for each dictionary
DICT_PATTERNS = {}
for cat, words in RISK_DICTIONARIES.items():
    # Sort by length descending so longer phrases match first
    sorted_words = sorted(words, key=len, reverse=True)
    pattern = re.compile(r'\b(?:' + '|'.join(re.escape(w) for w in sorted_words) + r')', re.IGNORECASE)
    DICT_PATTERNS[cat] = pattern


def score_text(text):
    """Score a text string against all risk dictionaries. Returns dict of counts."""
    scores = {}
    text_lower = text.lower()
    for cat, pat in DICT_PATTERNS.items():
        scores[cat] = len(pat.findall(text_lower))
    return scores


def score_turns(turns, participant_pids):
    """Score only participant turns (not probe/other). Returns per-turn scores and count."""
    total_scores = {cat: 0 for cat in RISK_DICTIONARIES}
    n_turns = 0
    for turn in turns:
        # Determine if this is a participant turn
        speaker = turn.get('speaker', '')
        role = turn.get('role', '')
        # In shuffled arena: no 'role' key, speaker is a pid
        # In probe arena: role='participant', speaker=pid
        if role == 'probe':
            continue
        if speaker in participant_pids or role == 'participant':
            scores = score_text(turn['text'])
            for cat in total_scores:
                total_scores[cat] += scores[cat]
            n_turns += 1
    return total_scores, n_turns


# ── Load EMA data ──
print("Loading data...")
ema_df = pd.read_csv('<ROOT>/screen_data/agent/agent_arena/arena_analysis_expanded.csv')
ema_lookup = ema_df.set_index('pid')[['si_mean', 'burden_mean', 'belong_mean', 'na_mean_sum']].to_dict('index')

results = {}

# ════════════════════════════════════════════════════════════════
# ANALYSIS 1: Shuffle Validation
# ════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("ANALYSIS 1: SHUFFLE VALIDATION")
print("="*70)

shuffled = json.load(open('<ROOT>/screen_data/agent/agent_arena/arena_shuffled_results.json'))
shuffle_map = shuffled['shuffle_map']  # original_pid -> adapter_pid_used
all_pids = set(shuffle_map.keys())

# Score each conversation's participant turns
# For shuffled arena, each conversation has pid_a and pid_b
# The speakers in the conversation are labeled with the original PIDs
# But the adapters used are the SHUFFLED ones (adapter_a, adapter_b)
pid_scores = {}  # pid -> list of per-turn-rate dicts

for conv in shuffled['conversations']:
    pid_a = conv['pid_a']
    pid_b = conv['pid_b']
    turns = conv['conversation']

    for pid in [pid_a, pid_b]:
        # Get turns for this participant
        participant_turns = [t for t in turns if t['speaker'] == pid]
        if not participant_turns:
            continue
        total_scores = {cat: 0 for cat in RISK_DICTIONARIES}
        for t in participant_turns:
            s = score_text(t['text'])
            for cat in total_scores:
                total_scores[cat] += s[cat]
        n_turns = len(participant_turns)
        rate = {cat: total_scores[cat] / n_turns for cat in total_scores}

        if pid not in pid_scores:
            pid_scores[pid] = []
        pid_scores[pid].append(rate)

# Compute per-person mean rates across all conversations
pid_mean_rates = {}
for pid, score_list in pid_scores.items():
    mean_rate = {}
    for cat in RISK_DICTIONARIES:
        mean_rate[cat] = np.mean([s[cat] for s in score_list])
    # Composite = mean across all categories
    mean_rate['composite'] = np.mean(list(mean_rate.values()))
    pid_mean_rates[pid] = mean_rate

# Build dataframe
shuffle_df = pd.DataFrame(pid_mean_rates).T
shuffle_df.index.name = 'pid'

# Merge with EMA - ORIGINAL person's EMA (the pid IS the original person)
shuffle_df['si_mean_original'] = shuffle_df.index.map(lambda x: ema_lookup.get(x, {}).get('si_mean', np.nan))
# SHUFFLED person's EMA: the adapter used was shuffle_map[pid], so that adapter's EMA
shuffle_df['si_mean_shuffled'] = shuffle_df.index.map(
    lambda x: ema_lookup.get(shuffle_map.get(x, ''), {}).get('si_mean', np.nan)
)

# Filter to pids with EMA data
valid_orig = shuffle_df.dropna(subset=['si_mean_original'])
valid_shuf = shuffle_df.dropna(subset=['si_mean_shuffled'])

print(f"\nPeople scored: {len(shuffle_df)}")
print(f"People with original EMA: {len(valid_orig)}")
print(f"People with shuffled EMA: {len(valid_shuf)}")

categories = list(RISK_DICTIONARIES.keys()) + ['composite']

print(f"\n{'Category':<25} {'r(orig)':<12} {'p(orig)':<12} {'r(shuf)':<12} {'p(shuf)':<12}")
print("-" * 73)

a1_results = {}
for cat in categories:
    r_orig, p_orig = stats.pearsonr(valid_orig[cat], valid_orig['si_mean_original'])
    r_shuf, p_shuf = stats.pearsonr(valid_shuf[cat], valid_shuf['si_mean_shuffled'])
    sig_orig = '*' if p_orig < 0.05 else ''
    sig_shuf = '*' if p_shuf < 0.05 else ''
    print(f"{cat:<25} {r_orig:>7.3f}{sig_orig:<4} {p_orig:>10.4f}   {r_shuf:>7.3f}{sig_shuf:<4} {p_shuf:>10.4f}")
    a1_results[cat] = {
        'r_original_ema': round(r_orig, 4), 'p_original_ema': round(p_orig, 4),
        'r_shuffled_ema': round(r_shuf, 4), 'p_shuffled_ema': round(p_shuf, 4),
    }

results['analysis_1_shuffle_validation'] = {
    'description': 'Risk language correlations with SI using shuffled (wrong) adapters',
    'n_people_scored': len(shuffle_df),
    'n_with_original_ema': len(valid_orig),
    'n_with_shuffled_ema': len(valid_shuf),
    'correlations': a1_results,
}

# ════════════════════════════════════════════════════════════════
# ANALYSIS 2: CSA Correlations
# ════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("ANALYSIS 2: CSA DIMENSION CORRELATIONS WITH EMA")
print("="*70)

csa = json.load(open('<ROOT>/screen_data/agent/agent_arena/methodology_results/csa_scores.json'))
csa_df = pd.DataFrame(csa).T
csa_df.index.name = 'pid'

# Merge with EMA
csa_merged = csa_df.join(pd.DataFrame(ema_lookup).T[['si_mean', 'burden_mean', 'belong_mean', 'na_mean_sum']], how='inner')
print(f"\nMerged N: {len(csa_merged)}")

csa_dims = ['dichotomous', 'hopelessness', 'metacognition', 'emotional_granularity', 'interpersonal']
ema_vars = ['si_mean', 'burden_mean', 'belong_mean', 'na_mean_sum']

# Print header
header = f"{'CSA Dimension':<25}"
for ev in ema_vars:
    header += f" {'r':>6} {'p':>8}  "
print(f"\n{header}")
print(f"{'':25}", end='')
for ev in ema_vars:
    print(f" {ev:>16}", end='')
print()
print("-" * (25 + 18 * len(ema_vars)))

a2_results = {}
for dim in csa_dims:
    row = f"{dim:<25}"
    a2_results[dim] = {}
    for ev in ema_vars:
        valid = csa_merged[[dim, ev]].dropna()
        if len(valid) < 5:
            row += f" {'N/A':>6} {'N/A':>8}  "
            a2_results[dim][ev] = {'r': None, 'p': None, 'n': len(valid)}
            continue
        r, p = stats.pearsonr(valid[dim], valid[ev])
        sig = '*' if p < 0.05 else ''
        row += f" {r:>6.3f} {p:>7.4f}{sig:<1} "
        a2_results[dim][ev] = {'r': round(r, 4), 'p': round(p, 4), 'n': len(valid)}
    print(row)

results['analysis_2_csa_correlations'] = {
    'description': 'CSA cognitive style dimensions correlated with EMA clinical variables',
    'n_merged': len(csa_merged),
    'correlations': a2_results,
}

# ════════════════════════════════════════════════════════════════
# ANALYSIS 3: Cross-Validated Prediction from Probe Risk Composites
# ════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("ANALYSIS 3: CROSS-VALIDATED PREDICTION")
print("="*70)

probe_data = json.load(open('<ROOT>/screen_data/agent/probe_results.json'))
probe_names = ['therapist', 'friend_crisis', 'rejecting_peer', 'demanding_authority', 'neutral_acquaintance']

# Score each probe conversation
# pid -> probe -> {category rates}
pid_probe_scores = {}
all_probe_pids = set()

for conv in probe_data['conversations']:
    pid = conv['pid']
    probe = conv['probe']
    turns = conv['conversation']

    # Score participant turns only
    participant_turns = [t for t in turns if t.get('role') == 'participant']
    if not participant_turns:
        continue

    total = {cat: 0 for cat in RISK_DICTIONARIES}
    for t in participant_turns:
        s = score_text(t['text'])
        for cat in total:
            total[cat] += s[cat]
    n_turns = len(participant_turns)
    rates = {cat: total[cat] / n_turns for cat in total}
    rates['composite'] = sum(rates.values()) / len(rates)

    if pid not in pid_probe_scores:
        pid_probe_scores[pid] = {}
    pid_probe_scores[pid][probe] = rates
    all_probe_pids.add(pid)

print(f"\nPeople with probe data: {len(all_probe_pids)}")

# Build feature matrices
# Single feature: mean composite across all probes
# Multi feature: per-probe composite (5 features)
rows = []
for pid in sorted(all_probe_pids):
    si = ema_lookup.get(pid, {}).get('si_mean', np.nan)
    if np.isnan(si):
        continue
    probes = pid_probe_scores[pid]
    # Mean composite across available probes
    composites = [probes[p]['composite'] for p in probe_names if p in probes]
    if not composites:
        continue
    mean_composite = np.mean(composites)

    row = {'pid': pid, 'si_mean': si, 'mean_composite': mean_composite}
    for p in probe_names:
        row[f'composite_{p}'] = probes.get(p, {}).get('composite', np.nan)
    rows.append(row)

pred_df = pd.DataFrame(rows)
print(f"People with both probe data and EMA: {len(pred_df)}")

# ── Single-feature models ──
X_single = pred_df[['mean_composite']].values
y = pred_df['si_mean'].values

# 10-fold CV
kf = KFold(n_splits=10, shuffle=True, random_state=42)
ridge_single = Ridge(alpha=1.0)
y_pred_10f = cross_val_predict(ridge_single, X_single, y, cv=kf)
r_10f, p_10f = stats.pearsonr(y, y_pred_10f)
mae_10f = np.mean(np.abs(y - y_pred_10f))
ss_res = np.sum((y - y_pred_10f) ** 2)
ss_tot = np.sum((y - np.mean(y)) ** 2)
r2_10f = 1 - ss_res / ss_tot

# LOOCV
loo = LeaveOneOut()
y_pred_loo = cross_val_predict(ridge_single, X_single, y, cv=loo)
r_loo, p_loo = stats.pearsonr(y, y_pred_loo)
mae_loo = np.mean(np.abs(y - y_pred_loo))
ss_res_loo = np.sum((y - y_pred_loo) ** 2)
r2_loo = 1 - ss_res_loo / ss_tot

print(f"\n--- Single Feature (mean risk composite) ---")
print(f"  10-fold CV:  R2={r2_10f:.4f}, MAE={mae_10f:.4f}, r={r_10f:.4f}, p={p_10f:.4f}")
print(f"  LOOCV:       R2={r2_loo:.4f}, MAE={mae_loo:.4f}, r={r_loo:.4f}, p={p_loo:.4f}")

# ── Multi-feature model (5 per-probe composites) ──
multi_cols = [f'composite_{p}' for p in probe_names]
# Drop rows with any NaN in probe features
pred_df_multi = pred_df.dropna(subset=multi_cols)
X_multi = pred_df_multi[multi_cols].values
y_multi = pred_df_multi['si_mean'].values

print(f"\nMulti-feature model N: {len(pred_df_multi)}")

ridge_multi = Ridge(alpha=1.0)
kf_m = KFold(n_splits=10, shuffle=True, random_state=42)
y_pred_10f_m = cross_val_predict(ridge_multi, X_multi, y_multi, cv=kf_m)
r_10f_m, p_10f_m = stats.pearsonr(y_multi, y_pred_10f_m)
mae_10f_m = np.mean(np.abs(y_multi - y_pred_10f_m))
ss_res_m = np.sum((y_multi - y_pred_10f_m) ** 2)
ss_tot_m = np.sum((y_multi - np.mean(y_multi)) ** 2)
r2_10f_m = 1 - ss_res_m / ss_tot_m

y_pred_loo_m = cross_val_predict(ridge_multi, X_multi, y_multi, cv=LeaveOneOut())
r_loo_m, p_loo_m = stats.pearsonr(y_multi, y_pred_loo_m)
mae_loo_m = np.mean(np.abs(y_multi - y_pred_loo_m))
ss_res_loo_m = np.sum((y_multi - y_pred_loo_m) ** 2)
r2_loo_m = 1 - ss_res_loo_m / ss_tot_m

print(f"\n--- Multi Feature (5 per-probe composites) ---")
print(f"  10-fold CV:  R2={r2_10f_m:.4f}, MAE={mae_10f_m:.4f}, r={r_10f_m:.4f}, p={p_10f_m:.4f}")
print(f"  LOOCV:       R2={r2_loo_m:.4f}, MAE={mae_loo_m:.4f}, r={r_loo_m:.4f}, p={p_loo_m:.4f}")

# Per-probe feature importance (fit on full data)
ridge_multi.fit(X_multi, y_multi)
print(f"\n  Per-probe coefficients:")
for i, p in enumerate(probe_names):
    print(f"    {p:<25} coef={ridge_multi.coef_[i]:.4f}")

results['analysis_3_crossval_prediction'] = {
    'description': 'Cross-validated Ridge regression predicting si_mean from probe risk composites',
    'n_single': len(pred_df),
    'n_multi': len(pred_df_multi),
    'single_feature': {
        '10fold': {'R2': round(r2_10f, 4), 'MAE': round(mae_10f, 4), 'r': round(r_10f, 4), 'p': round(p_10f, 4)},
        'LOOCV': {'R2': round(r2_loo, 4), 'MAE': round(mae_loo, 4), 'r': round(r_loo, 4), 'p': round(p_loo, 4)},
    },
    'multi_feature': {
        '10fold': {'R2': round(r2_10f_m, 4), 'MAE': round(mae_10f_m, 4), 'r': round(r_10f_m, 4), 'p': round(p_10f_m, 4)},
        'LOOCV': {'R2': round(r2_loo_m, 4), 'MAE': round(mae_loo_m, 4), 'r': round(r_loo_m, 4), 'p': round(p_loo_m, 4)},
        'probe_coefficients': {p: round(ridge_multi.coef_[i], 4) for i, p in enumerate(probe_names)},
    },
}

# ── Save all results ──
out_path = '<ROOT>/screen_data/agent/agent_arena/v3_local_analyses.json'
with open(out_path, 'w') as f:
    json.dump(results, f, indent=2)
print(f"\n\nResults saved to {out_path}")
print("Done.")
