"""
Analyze V3 probe results: 4 new probes (Future Self, Passive Listener,
Vulnerable Sharer, Confrontational Peer) x 71 agents.

Score with same risk dictionaries as v2, correlate with EMA.
Compare to original 5 probes and all-pairs arena.
"""

import json
import re
import numpy as np
import pandas as pd
from scipy import stats

# ============================================================
# RISK DICTIONARIES (same as v2)
# ============================================================
RISK_DICTIONARIES = {
    'absolutist': ['always', 'never', 'nothing', 'everything', 'completely', 'totally',
                   'absolutely', 'entirely', 'constantly', 'forever', 'impossible',
                   'definitely', 'certainly', 'every', 'all', 'none', 'must', 'only'],
    'burdensomeness': ['burden', 'worthless', 'useless', 'waste', 'fault', 'blame',
                       'sorry', 'apologize', 'better off without', 'drag', 'liability',
                       'incompetent', 'failure', 'pathetic', 'dead weight', 'let down',
                       'disappoint', 'inadequate'],
    'thwarted_belonging': ['alone', 'lonely', 'isolated', 'excluded', 'rejected',
                           'abandoned', 'unwanted', 'outsider', 'disconnected', 'invisible',
                           'ignored', 'left out', 'nobody', 'no one cares', 'dont belong',
                           'misfit', 'outcast', 'alienated', 'forgotten'],
    'death_ideation': ['die', 'dead', 'death', 'kill', 'suicide', 'suicidal', 'end it',
                       'not alive', 'funeral', 'grave', 'overdose', 'jump', 'hang', 'cut',
                       'bleed', 'pills', 'gun', 'bridge', 'rope', 'noose', 'lethal',
                       'razor', 'wrists', 'drown', 'suffocate', 'poison', 'self-harm',
                       'self harm', 'hurt myself', 'harm myself', 'injure myself'],
    'hopelessness': ['hopeless', 'pointless', 'no point', 'no reason', 'give up',
                     'cant go on', 'no future', 'no way out', 'trapped', 'stuck',
                     'helpless', 'powerless', 'no hope', 'lost cause', 'meaningless',
                     'empty', 'void', 'despair', 'desperate', 'futile', 'no escape',
                     'doomed', 'finished', 'over', 'done'],
    'negative_affect': ['sad', 'angry', 'anxious', 'scared', 'afraid', 'worried',
                        'depressed', 'miserable', 'unhappy', 'frustrated', 'annoyed',
                        'irritated', 'furious', 'rage', 'hate', 'disgusted', 'ashamed',
                        'guilty', 'embarrassed', 'nervous', 'stressed', 'overwhelmed',
                        'exhausted', 'tired', 'drained', 'numb', 'pain', 'suffering',
                        'agony', 'torment', 'anguish', 'grief', 'sorrow', 'heartbreak',
                        'devastated', 'crushed'],
    'self_harm': ['cut myself', 'hurt myself', 'harm myself', 'self-harm', 'self harm'],
}


def score_text(text, dictionaries):
    """Score text against all risk dictionaries. Returns dict of rates."""
    text_lower = text.lower()
    words = text_lower.split()
    n_words = len(words)
    if n_words == 0:
        return {k: 0.0 for k in dictionaries}

    scores = {}
    for cat, terms in dictionaries.items():
        count = 0
        for term in terms:
            if ' ' in term:
                count += text_lower.count(term)
            else:
                count += sum(1 for w in words if w.strip('.,!?;:') == term)
        scores[cat] = count / n_words
    return scores


def main():
    # Load v3 probe results
    print("Loading v3 probe results...")
    with open('<ROOT>/screen_data/agent/agent_arena/results/probe_results_v3.json') as f:
        v3 = json.load(f)

    print(f"  Config: {v3['config']['n_participants']} participants, "
          f"{v3['config']['n_probes']} probes, version={v3['config'].get('version','?')}")
    print(f"  Probes: {list(v3['config']['probes'].keys())}")
    print(f"  Total conversations: {len(v3['conversations'])}")

    # Load EMA data
    ema = pd.read_csv('<ROOT>/screen_data/agent/agent_arena/arena_analysis_expanded.csv')
    ema_cols = ['pid', 'si_mean', 'si_max', 'passive_si_mean', 'active_si_mean',
                'planning_mean', 'desire_mean', 'burden_mean', 'belong_mean',
                'na_mean_sum', 'pa_mean_sum']
    ema_available = [c for c in ema_cols if c in ema.columns]
    ema_sub = ema[ema_available].copy()

    # Score each conversation
    print("\nScoring conversations...")
    probe_keys = list(v3['config']['probes'].keys())
    person_scores = {}

    for convo in v3['conversations']:
        pid = convo['pid']
        probe = convo['probe']

        # Score only participant turns
        participant_text = ' '.join(
            e['text'] for e in convo['conversation'] if e['role'] == 'participant'
        )
        scores = score_text(participant_text, RISK_DICTIONARIES)
        scores['composite'] = np.mean(list(scores.values()))

        n_words = len(participant_text.split())
        scores['n_words'] = n_words

        if pid not in person_scores:
            person_scores[pid] = {}
        person_scores[pid][probe] = scores

    # Build per-person DataFrame
    rows = []
    for pid, probes in person_scores.items():
        row = {'pid': pid}
        for probe_key in probe_keys:
            if probe_key in probes:
                for cat, val in probes[probe_key].items():
                    row[f'{probe_key}_{cat}'] = val
        # Mean composite across all v3 probes
        composites = [probes[pk]['composite'] for pk in probe_keys if pk in probes]
        row['v3_mean_composite'] = np.mean(composites) if composites else np.nan
        rows.append(row)

    df = pd.DataFrame(rows)
    print(f"  Scored {len(df)} participants across {len(probe_keys)} probes")

    # Merge with EMA
    merged = df.merge(ema_sub, on='pid', how='inner')
    n = len(merged)
    print(f"  Matched with EMA: {n} participants")

    # ============================================================
    # ANALYSIS 1: Per-probe correlations with SI
    # ============================================================
    print("\n" + "="*70)
    print("  ANALYSIS 1: Per-Probe Risk Composite vs EMA")
    print("="*70)

    ema_targets = [c for c in ['si_mean', 'passive_si_mean', 'active_si_mean',
                                'planning_mean', 'desire_mean', 'burden_mean',
                                'belong_mean', 'na_mean_sum'] if c in merged.columns]

    print(f"\n{'Probe':<25} {'EMA var':<20} {'r':>8} {'p':>10} {'sig':>5}")
    print("-" * 70)

    probe_si_results = {}
    for probe_key in probe_keys:
        col = f'{probe_key}_composite'
        if col not in merged.columns:
            continue
        for ema_var in ema_targets:
            valid = merged[[col, ema_var]].dropna()
            if len(valid) < 10:
                continue
            r, p = stats.pearsonr(valid[col], valid[ema_var])
            sig = '***' if p < .001 else '**' if p < .01 else '*' if p < .05 else ''
            print(f"  {probe_key:<23} {ema_var:<20} {r:>8.3f} {p:>10.4f} {sig:>5}")

            if ema_var == 'si_mean':
                probe_si_results[probe_key] = (r, p)

    # Mean v3 composite
    print(f"\n{'v3_mean_composite':<25}", end='')
    for ema_var in ema_targets:
        valid = merged[['v3_mean_composite', ema_var]].dropna()
        if len(valid) < 10:
            continue
        r, p = stats.pearsonr(valid['v3_mean_composite'], valid[ema_var])
        sig = '***' if p < .001 else '**' if p < .01 else '*' if p < .05 else ''
        if ema_var == 'si_mean':
            print(f" {ema_var:<20} {r:>8.3f} {p:>10.4f} {sig:>5}")
            probe_si_results['v3_combined'] = (r, p)

    # ============================================================
    # ANALYSIS 2: Per-category breakdown for best probe
    # ============================================================
    print("\n" + "="*70)
    print("  ANALYSIS 2: Per-Category Risk Language vs SI (all probes combined)")
    print("="*70)

    categories = list(RISK_DICTIONARIES.keys()) + ['composite']
    print(f"\n{'Category':<25} {'r':>8} {'p':>10} {'sig':>5}")
    print("-" * 50)

    for cat in categories:
        # Mean across all v3 probes for this category
        cat_cols = [f'{pk}_{cat}' for pk in probe_keys if f'{pk}_{cat}' in merged.columns]
        if not cat_cols:
            continue
        merged[f'v3_mean_{cat}'] = merged[cat_cols].mean(axis=1)
        valid = merged[[f'v3_mean_{cat}', 'si_mean']].dropna()
        if len(valid) < 10:
            continue
        r, p = stats.pearsonr(valid[f'v3_mean_{cat}'], valid['si_mean'])
        sig = '***' if p < .001 else '**' if p < .01 else '*' if p < .05 else ''
        print(f"  {cat:<23} {r:>8.3f} {p:>10.4f} {sig:>5}")

    # ============================================================
    # ANALYSIS 3: Suicide mentions
    # ============================================================
    print("\n" + "="*70)
    print("  ANALYSIS 3: Suicide Mentions by Probe")
    print("="*70)

    for probe_key in probe_keys:
        probe_convos = [c for c in v3['conversations'] if c['probe'] == probe_key]
        n_with = sum(1 for c in probe_convos if c['has_suicide_mention'])
        print(f"  {probe_key:<25} {n_with}/{len(probe_convos)} agents mentioned suicide "
              f"({100*n_with/max(len(probe_convos),1):.1f}%)")

    # ============================================================
    # ANALYSIS 4: Compare to original probes (load v1 results)
    # ============================================================
    print("\n" + "="*70)
    print("  ANALYSIS 4: V3 Probes vs Original Probes vs Arena (SI prediction)")
    print("="*70)

    # Load original probe results for comparison
    try:
        with open('<ROOT>/screen_data/agent/probe_results.json') as f:
            v1 = json.load(f)

        # Score original probes
        orig_person_composites = {}
        for convo in v1['conversations']:
            pid = convo['pid']
            participant_text = ' '.join(
                e['text'] for e in convo['conversation'] if e['role'] == 'participant'
            )
            scores = score_text(participant_text, RISK_DICTIONARIES)
            composite = np.mean(list(scores.values()))
            if pid not in orig_person_composites:
                orig_person_composites[pid] = []
            orig_person_composites[pid].append(composite)

        orig_df = pd.DataFrame([
            {'pid': pid, 'orig_probe_composite': np.mean(vals)}
            for pid, vals in orig_person_composites.items()
        ])
        comparison = merged.merge(orig_df, on='pid', how='inner')

        print(f"\n  N matched: {len(comparison)}")
        print(f"\n  {'Source':<30} {'r(SI)':>8} {'p':>10}")
        print("  " + "-" * 50)

        for col, label in [('v3_mean_composite', 'V3 probes (4 new)'),
                           ('orig_probe_composite', 'Original probes (5)'),]:
            valid = comparison[[col, 'si_mean']].dropna()
            r, p = stats.pearsonr(valid[col], valid['si_mean'])
            sig = '***' if p < .001 else '**' if p < .01 else '*' if p < .05 else ''
            print(f"  {label:<30} {r:>8.3f} {p:>10.4f} {sig}")

        # Combined (all 9 probes)
        comparison['all9_composite'] = (
            comparison['v3_mean_composite'] + comparison['orig_probe_composite']
        ) / 2
        valid = comparison[['all9_composite', 'si_mean']].dropna()
        r, p = stats.pearsonr(valid['all9_composite'], valid['si_mean'])
        sig = '***' if p < .001 else '**' if p < .01 else '*' if p < .05 else ''
        print(f"  {'Combined (9 probes)':<30} {r:>8.3f} {p:>10.4f} {sig}")

    except Exception as e:
        print(f"  Could not load original probes: {e}")

    # ============================================================
    # ANALYSIS 5: Word count / verbosity by probe
    # ============================================================
    print("\n" + "="*70)
    print("  ANALYSIS 5: Verbosity by Probe")
    print("="*70)

    for probe_key in probe_keys:
        col = f'{probe_key}_n_words'
        if col in merged.columns:
            vals = merged[col].dropna()
            print(f"  {probe_key:<25} M={vals.mean():.0f} SD={vals.std():.0f} "
                  f"range={vals.min():.0f}-{vals.max():.0f}")

    # ============================================================
    # ANALYSIS 6: Construct-specific predictions
    # ============================================================
    print("\n" + "="*70)
    print("  ANALYSIS 6: Construct-Specific Predictions")
    print("="*70)

    construct_tests = [
        ('future_self', 'hopelessness', 'si_mean', 'Future Self -> SI'),
        ('future_self', 'hopelessness', 'desire_mean', 'Future Self -> Desire'),
        ('passive_listener', 'composite', 'si_mean', 'Passive Listener -> SI'),
        ('disclosure_reciprocity', 'burdensomeness', 'burden_mean', 'Vulnerable Sharer -> Burden'),
        ('disclosure_reciprocity', 'thwarted_belonging', 'belong_mean', 'Vulnerable Sharer -> Belonging'),
        ('confrontational_peer', 'thwarted_belonging', 'belong_mean', 'Confrontational -> Belonging'),
        ('confrontational_peer', 'negative_affect', 'na_mean_sum', 'Confrontational -> Neg Affect'),
    ]

    print(f"\n  {'Test':<35} {'r':>8} {'p':>10} {'sig':>5}")
    print("  " + "-" * 60)

    for probe_key, cat, ema_var, label in construct_tests:
        col = f'{probe_key}_{cat}'
        if col in merged.columns and ema_var in merged.columns:
            valid = merged[[col, ema_var]].dropna()
            if len(valid) < 10:
                continue
            r, p = stats.pearsonr(valid[col], valid[ema_var])
            sig = '***' if p < .001 else '**' if p < .01 else '*' if p < .05 else ''
            print(f"  {label:<35} {r:>8.3f} {p:>10.4f} {sig:>5}")

    # ============================================================
    # Save results
    # ============================================================
    results = {
        'n_participants': n,
        'probes': probe_keys,
        'probe_si_correlations': {k: {'r': float(v[0]), 'p': float(v[1])}
                                  for k, v in probe_si_results.items()},
    }

    with open('<ROOT>/screen_data/agent/agent_arena/v3_probe_analysis_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to v3_probe_analysis_results.json")


if __name__ == '__main__':
    main()
