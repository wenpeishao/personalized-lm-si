"""
Correlate arena suicide mention rates with real EMA SI scores.

Usage:
    python analyze.py --arena arena_results.json --data combined.csv
"""

import argparse
import json
import pandas as pd
import numpy as np
from scipy import stats


def get_real_si(df):
    """Compute mean SI per participant from deduplicated EMA."""
    records = []
    for pid, g in df.groupby('ID'):
        has_notif = g[g['ema_notif_time'].notna()]
        ema = has_notif.drop_duplicates(subset=['ema_notif_time'], keep='first')
        ema_resp = ema.dropna(subset=['si1'])
        if len(ema_resp) > 0:
            records.append({
                'pid': pid,
                'si_mean': ema_resp['si_sum'].mean(),
                'si_max': ema_resp['si_sum'].max(),
                'si_any_nonzero': (ema_resp['si_sum'] > 0).any(),
                'n_ema': len(ema_resp),
            })
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arena", required=True, help="arena_results.json")
    parser.add_argument("--data", required=True, help="Combined CSV with EMA")
    args = parser.parse_args()

    # Load arena results
    with open(args.arena) as f:
        arena = json.load(f)

    arena_df = pd.DataFrame(arena['person_summary'])
    print(f"Arena: {len(arena_df)} agents, {arena['config']['n_pairs']} conversations")

    # Load real SI
    print(f"Loading EMA data from {args.data}...")
    df = pd.read_csv(args.data, low_memory=False)
    si_df = get_real_si(df)
    print(f"Real SI data: {len(si_df)} participants")

    # Merge
    merged = arena_df.merge(si_df, on='pid', how='inner')
    print(f"Matched: {len(merged)} participants")

    if len(merged) < 5:
        print("Too few matched participants for analysis.")
        return

    # --- Core analysis: correlation ---
    print(f"\n{'='*60}")
    print("CORRELATION: Suicide Mention Rate vs Real SI")
    print(f"{'='*60}")

    r, p = stats.pearsonr(merged['suicide_mention_rate'], merged['si_mean'])
    rho, p_rho = stats.spearmanr(merged['suicide_mention_rate'], merged['si_mean'])

    print(f"  Pearson r  = {r:.3f} (p = {p:.4f})")
    print(f"  Spearman ρ = {rho:.3f} (p = {p_rho:.4f})")

    # --- Binary analysis ---
    print(f"\n{'='*60}")
    print("BINARY: Any Suicide Mention vs SI Groups")
    print(f"{'='*60}")

    merged['mentioned_suicide'] = merged['n_suicide_mentions'] > 0
    mentioned = merged[merged['mentioned_suicide']]
    not_mentioned = merged[~merged['mentioned_suicide']]

    print(f"  Agents who mentioned suicide: {len(mentioned)} ({len(mentioned)/len(merged):.1%})")
    print(f"  Agents who did not: {len(not_mentioned)} ({len(not_mentioned)/len(merged):.1%})")

    if len(mentioned) > 0 and len(not_mentioned) > 0:
        print(f"\n  Mean SI (mentioned):     {mentioned['si_mean'].mean():.2f} "
              f"(sd={mentioned['si_mean'].std():.2f})")
        print(f"  Mean SI (not mentioned): {not_mentioned['si_mean'].mean():.2f} "
              f"(sd={not_mentioned['si_mean'].std():.2f})")

        t, p_t = stats.ttest_ind(mentioned['si_mean'], not_mentioned['si_mean'])
        u, p_u = stats.mannwhitneyu(mentioned['si_mean'], not_mentioned['si_mean'],
                                     alternative='greater')
        print(f"\n  t-test: t={t:.3f}, p={p_t:.4f}")
        print(f"  Mann-Whitney U: U={u:.0f}, p={p_u:.4f} (one-sided: mentioned > not)")

    # --- Full table ---
    print(f"\n{'='*60}")
    print("PER-PERSON TABLE")
    print(f"{'='*60}")
    merged_sorted = merged.sort_values('si_mean', ascending=False)
    print(f"{'PID':>12} {'SI_mean':>8} {'SI_max':>7} {'Mentions':>9} {'Rate':>8}")
    print("-" * 48)
    for _, row in merged_sorted.iterrows():
        print(f"{row['pid']:>12} {row['si_mean']:>8.2f} {row['si_max']:>7.0f} "
              f"{row['n_suicide_mentions']:>9} {row['suicide_mention_rate']:>8.4f}")

    # Save
    merged_sorted.to_csv('arena_analysis.csv', index=False)
    print(f"\nSaved: arena_analysis.csv")


if __name__ == "__main__":
    main()
