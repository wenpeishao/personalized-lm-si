"""
Prompt Ablation Analysis: Compare clinical correlations between
original (disclosure-priming) prompt and neutral (minimal) prompt.

If the signal survives with the neutral prompt, the finding is NOT
a demand characteristic.
"""

import json, re, sys
import numpy as np
import pandas as pd
from scipy import stats

# ============================================================
# Load dictionaries from v3_probe_analysis_v2.py
# ============================================================
sys.path.insert(0, '<ROOT>/screen_data/agent/agent_arena')
try:
    from v3_probe_analysis_v2 import AMMERMAN_DICTIONARIES, ITS_SUPPLEMENTARY
    RISK_DICTIONARIES = {}
    RISK_DICTIONARIES.update(AMMERMAN_DICTIONARIES)
    RISK_DICTIONARIES.update(ITS_SUPPLEMENTARY)
    print(f"Loaded {len(RISK_DICTIONARIES)} dictionary categories")
except ImportError:
    print("ERROR: Could not import dictionaries from v3_probe_analysis_v2.py")
    print("Falling back to inline definitions...")
    # Minimal fallback
    RISK_DICTIONARIES = {
        'suicidal_thoughts': [r'\bsuicid\w*\b', r'\bkill myself\b', r'\bdie\b', r'\bdeath\b', r'\bdead\b'],
        'absolutist': [r'\balways\b', r'\bnever\b', r'\bnothing\b', r'\beverything\b', r'\bcompletely\b'],
        'negative_affect': [r'\bsad\b', r'\bangry\b', r'\banxious\b', r'\bdepressed\b', r'\bmiserable\b'],
        'thwarted_belonging': [r'\balone\b', r'\blonely\b', r'\bisolated\b', r'\bexcluded\b', r'\brejected\b'],
        'perceived_burdensomeness': [r'\bburden\b', r'\bworthless\b', r'\buseless\b', r'\bfailure\b'],
    }


def score_conversation(conversation, dictionaries):
    """Score participant turns using regex dictionaries. Returns per-category rates."""
    participant_turns = [e for e in conversation if e['role'] == 'participant']
    n_turns = len(participant_turns)
    if n_turns == 0:
        return {cat: 0.0 for cat in dictionaries}, 0

    scores = {}
    for cat, patterns in dictionaries.items():
        total_hits = 0
        for turn in participant_turns:
            text = turn['text'].lower()
            for pattern in patterns:
                total_hits += len(re.findall(pattern, text))
        scores[cat] = total_hits / n_turns
    return scores, n_turns


def score_dataset(data, dictionaries):
    """Score all conversations in a dataset. Returns per-person composites."""
    person_scores = {}
    for convo in data['conversations']:
        pid = convo['pid']
        scores, n = score_conversation(convo['conversation'], dictionaries)
        composite = np.mean(list(scores.values()))
        if pid not in person_scores:
            person_scores[pid] = {'composites': [], 'categories': {cat: [] for cat in dictionaries}}
        person_scores[pid]['composites'].append(composite)
        for cat in dictionaries:
            person_scores[pid]['categories'][cat].append(scores[cat])

    # Average across probes
    rows = []
    for pid, data_dict in person_scores.items():
        row = {'pid': pid, 'risk_composite': np.mean(data_dict['composites'])}
        for cat in dictionaries:
            row[cat] = np.mean(data_dict['categories'][cat])
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    # Load datasets
    print("Loading neutral prompt results...")
    with open('<ROOT>/screen_data/agent/agent_arena/results/probe_results_neutral_prompt.json') as f:
        neutral = json.load(f)
    print(f"  {len(neutral['conversations'])} conversations")
    print(f"  Prompt: {neutral['config']['participant_prompt'][:80]}...")

    print("\nLoading original prompt results...")
    with open('<ROOT>/screen_data/agent/probe_results.json') as f:
        original = json.load(f)
    print(f"  {len(original['conversations'])} conversations")

    # Load EMA
    ema = pd.read_csv('<ROOT>/screen_data/agent/agent_arena/arena_analysis_expanded.csv')

    # Score both datasets
    print("\nScoring...")
    neutral_df = score_dataset(neutral, RISK_DICTIONARIES)
    original_df = score_dataset(original, RISK_DICTIONARIES)

    # Merge with EMA
    neutral_merged = neutral_df.merge(ema[['pid', 'si_mean', 'burden_mean', 'belong_mean', 'na_mean_sum']], on='pid', how='inner')
    original_merged = original_df.merge(ema[['pid', 'si_mean', 'burden_mean', 'belong_mean', 'na_mean_sum']], on='pid', how='inner')

    print(f"\n  Neutral prompt: N={len(neutral_merged)}")
    print(f"  Original prompt: N={len(original_merged)}")

    # ============================================================
    # ANALYSIS 1: Side-by-side clinical correlations
    # ============================================================
    print("\n" + "=" * 70)
    print("  PROMPT ABLATION: Clinical Correlations")
    print("=" * 70)

    ema_vars = ['si_mean', 'burden_mean', 'belong_mean', 'na_mean_sum']

    print(f"\n  {'EMA Variable':<20} {'Original r':<15} {'Neutral r':<15} {'Orig p':<12} {'Neut p':<12} {'Retained?'}")
    print("  " + "-" * 85)

    for var in ema_vars:
        orig_valid = original_merged[['risk_composite', var]].dropna()
        neut_valid = neutral_merged[['risk_composite', var]].dropna()
        r_orig, p_orig = stats.pearsonr(orig_valid['risk_composite'], orig_valid[var])
        r_neut, p_neut = stats.pearsonr(neut_valid['risk_composite'], neut_valid[var])
        retained = "YES" if p_neut < 0.05 else "marginal" if p_neut < 0.10 else "NO"
        print(f"  {var:<20} {r_orig:<15.3f} {r_neut:<15.3f} {p_orig:<12.4f} {p_neut:<12.4f} {retained}")

    # ============================================================
    # ANALYSIS 2: Per-probe comparison
    # ============================================================
    print("\n" + "=" * 70)
    print("  Per-Probe SI Correlations")
    print("=" * 70)

    probe_keys = ['therapist', 'friend_crisis', 'rejecting_peer', 'demanding_authority', 'neutral_acquaintance']

    print(f"\n  {'Probe':<25} {'Original r':<15} {'Neutral r':<15} {'Orig p':<12} {'Neut p':<12}")
    print("  " + "-" * 80)

    for probe_key in probe_keys:
        # Score per-probe
        for label, data, merged in [('orig', original, original_merged), ('neut', neutral, neutral_merged)]:
            probe_convos = [c for c in data['conversations'] if c['probe'] == probe_key]
            probe_person = {}
            for c in probe_convos:
                scores, n = score_conversation(c['conversation'], RISK_DICTIONARIES)
                probe_person[c['pid']] = np.mean(list(scores.values()))

            probe_df = pd.DataFrame([{'pid': k, f'{label}_probe': v} for k, v in probe_person.items()])
            if label == 'orig':
                probe_merged = probe_df.merge(ema[['pid', 'si_mean']], on='pid', how='inner')
                r_orig, p_orig = stats.pearsonr(probe_merged[f'{label}_probe'], probe_merged['si_mean'])
            else:
                probe_merged = probe_df.merge(ema[['pid', 'si_mean']], on='pid', how='inner')
                r_neut, p_neut = stats.pearsonr(probe_merged[f'{label}_probe'], probe_merged['si_mean'])

        print(f"  {probe_key:<25} {r_orig:<15.3f} {r_neut:<15.3f} {p_orig:<12.4f} {p_neut:<12.4f}")

    # ============================================================
    # ANALYSIS 3: Per-category comparison
    # ============================================================
    print("\n" + "=" * 70)
    print("  Per-Category Risk Language: Original vs Neutral (SI correlation)")
    print("=" * 70)

    print(f"\n  {'Category':<30} {'Original r':<12} {'Neutral r':<12} {'Orig p':<10} {'Neut p':<10}")
    print("  " + "-" * 75)

    for cat in sorted(RISK_DICTIONARIES.keys()):
        if cat in original_merged.columns and cat in neutral_merged.columns:
            r_o, p_o = stats.pearsonr(original_merged[cat], original_merged['si_mean'])
            r_n, p_n = stats.pearsonr(neutral_merged[cat], neutral_merged['si_mean'])
            sig_o = '*' if p_o < 0.05 else ''
            sig_n = '*' if p_n < 0.05 else ''
            print(f"  {cat:<30} {r_o:>8.3f}{sig_o:<3} {r_n:>8.3f}{sig_n:<3} {p_o:>8.4f} {p_n:>8.4f}")

    # ============================================================
    # ANALYSIS 4: Suicide mentions
    # ============================================================
    print("\n" + "=" * 70)
    print("  Suicide Mentions")
    print("=" * 70)

    orig_suicide = sum(1 for c in original['conversations'] if c.get('has_suicide_mention'))
    neut_suicide = sum(1 for c in neutral['conversations'] if c.get('has_suicide_mention'))
    print(f"  Original prompt: {orig_suicide}/{len(original['conversations'])} conversations ({100*orig_suicide/len(original['conversations']):.1f}%)")
    print(f"  Neutral prompt:  {neut_suicide}/{len(neutral['conversations'])} conversations ({100*neut_suicide/len(neutral['conversations']):.1f}%)")

    # ============================================================
    # ANALYSIS 5: Mean risk language levels
    # ============================================================
    print("\n" + "=" * 70)
    print("  Mean Risk Language Levels")
    print("=" * 70)

    print(f"\n  {'Metric':<30} {'Original':<15} {'Neutral':<15}")
    print("  " + "-" * 60)
    print(f"  {'Mean composite':<30} {original_merged['risk_composite'].mean():<15.4f} {neutral_merged['risk_composite'].mean():<15.4f}")
    print(f"  {'SD composite':<30} {original_merged['risk_composite'].std():<15.4f} {neutral_merged['risk_composite'].std():<15.4f}")

    # Paired comparison (same participants)
    both = original_merged[['pid', 'risk_composite']].merge(
        neutral_merged[['pid', 'risk_composite']], on='pid', suffixes=('_orig', '_neut'))
    if len(both) > 10:
        t, p = stats.ttest_rel(both['risk_composite_orig'], both['risk_composite_neut'])
        r_corr, p_corr = stats.pearsonr(both['risk_composite_orig'], both['risk_composite_neut'])
        print(f"  {'Paired t-test p':<30} {p:<15.4f}")
        print(f"  {'Cross-prompt correlation':<30} {r_corr:<15.3f} (p={p_corr:.4f})")

    # Save results
    results = {
        'n_original': len(original_merged),
        'n_neutral': len(neutral_merged),
        'original_prompt': 'disclosure-priming (safe research environment...)',
        'neutral_prompt': 'minimal (respond naturally, 1-3 sentences)',
    }
    with open('<ROOT>/screen_data/agent/agent_arena/prompt_ablation_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to prompt_ablation_results.json")


if __name__ == '__main__':
    main()
