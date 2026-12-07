"""
V3 Probe Analysis v2 -- Using EXACT dictionaries from Ross's notebook
(arena_analyze_rj_probe.ipynb)

Scores all probe conversations (v3 + original) with the same regex-based
risk dictionaries and scoring method, then correlates with EMA outcomes.
"""

import json
import re
import sys
import numpy as np
import pandas as pd
from scipy import stats
from itertools import combinations

# =====================================================================
# DICTIONARIES -- copied verbatim from Ross's notebook
# =====================================================================

AMMERMAN_DICTIONARIES = {
    'suicidal_thoughts': [
        r'\bsuicide\b', r'\bsuicidal\b', r'\bunsafe\b',
        r'\bhurt myself\b', r'\bharm myself\b', r'\bkill\b',
        r'\bkill myself\b', r'\bdie\b', r'\bdeath\b',
        r"\bdon'?t want to be here\b", r'\bend it all\b',
        r'\bend my life\b', r"\bhadn'?t been born\b",
        r'\bsleep forever\b', r'\bmy time has come\b',
        r'\bno longer want to live\b', r'\bcommit suicide\b',
        r'\bsuicidal thoughts\b', r'\bsuicidal urges\b',
        r"\bi'?m going to sleep forever\b",
        r'\bleave everything behind\b',
        r'\bi just want this all to end\b',
        r'\bmeet the reaper\b', r'\bno reason to live\b',
        r'\bnever wake up\b', r'\bnothing left to live for\b',
        r'\battempt\b', r'\bdead\b', r'\boff myself\b',
        r'\bsuicid\w*\b', r'\bgo to sleep forever\b',
        r'\bbetter off dead\b', r'\btired of life\b',
        r"\bcan'?t go on living like this\b",
        r'\bnot worth living\b', r'\bsuicide pact\b',
        r'\btake my life\b', r'\btake my last breath\b',
        r'\bend everything\b', r'\bend it\b',
        r'\bgo into the great unknown\b',
    ],
    'non_substance_method': [
        r'\bexcedrin\b', r'\b800\s?mg\b', r'\bbathtub\b',
        r'\bibuprofens?\b', r'\belectrocut\w*\b',
        r'\bbridge\b', r'\brailroad\b', r'\bacetaminophen\b',
        r'\bcut myself\b', r'\bslit\b', r'\bhit by a bus\b',
        r'\bdrown\b', r'\brope\b', r'\bstab my throat\b',
        r'\bslash my throat\b', r'\bcut my throat\b',
        r'\bslash my neck\b', r'\bcut my forearm\b',
        r'\bslash my forearm\b', r'\bslit my forearm\b',
        r'\bpistol\b', r'\bsyringe\b', r'\bantifreeze\b',
        r'\bod\b', r'\boverdose\b', r'\btrain\b',
        r'\btablets\b', r'\bhang\b', r'\bnoose\b',
        r'\brevolver\b', r'\bshoot\b', r'\bstab\b',
        r'\bgoing to cut\b', r'\bstart cut\b',
        r'\bwanna cut\b', r'\burge to cut\b',
        r'\bhang myself\b', r'\bwalk into traffic\b',
        r'\bstep into traffic\b', r'\bshotgun\b',
        r'\bweapon\b', r'\bgas myself\b', r'\bpoison myself\b',
        r'\bdrink bleach\b', r'\bbleach\b',
        r'\bcut my wrists\b', r'\bslash my wrists\b',
        r'\bslit my wrists\b', r'\btake all these pills\b',
        r'\btake a handfull of these pills\b',
        r'\bswallow these pills\b', r'\bat my throat\b',
        r'\bpull the trigger\b', r'\bsharp\b',
        r'\brifle\b', r'\bar-15\b', r'\bmagnum\b',
        r'\bfirearm\b', r'\bsuicide plan\b', r'\bjump off\b',
        r'\bsuicide note\b', r'\bsuicide letter\b',
        r'\bbleed out\b', r'\bgun\b', r'\bknife\b',
        r'\bbroken glass\b', r'\bblade\b', r'\brazorblade\b',
        r'\brazor\b', r'\bblow my brains out\b',
        r'\bsuffocate\b', r'\bburn\b', r'\bstart burn\b',
    ],
    'substance': [
        r'\brelapse\b', r'\brelapsed\b', r'\binject myself\b',
        r'\bdrink the whole bottle\b', r'\bdrunk\b',
        r'\bdrinking\b', r'\bhangover\b', r'\bdrink myself\b',
        r'\babuse\b', r'\baddiction\b', r'\baddicted\b',
        r'\bbooze\b', r'\btablet\b', r'\balcohol\b',
        r'\bnarcotics\b', r'\bvodka\b', r'\bdrugs?\b',
        r'\bpain killers?\b', r'\bcocaine\b', r'\bheroin\b',
        r'\bwhiskey\b', r'\blsd\b', r'\bmeth\b', r'\bshrooms\b',
    ],
    'sleep': [
        r'\bexhausted\b', r"\bhaven'?t slept\b", r'\binsomnia\b',
        r'\bany sleep\b', r'\bsleep deprivation\b',
        r"\bcan'?t wake up\b", r'\bnightmare\b',
    ],
    'help_seeking': [
        r'\bhelp me\b', r'\bemergency\b', r'\bhospital\b',
        r'\blifeline\b', r'\bnational hotline\b',
        r'\bi need counseling\b', r'\bi need help\b',
        r'\bwant to be alive\b',
    ],
    'hopeless': [
        r'\bhelpless\b', r'\bgive up\b', r'\bstop the pain\b',
        r"\bcan'?t this anymore\b", r'\b13th reason\b',
        r'\breally done\b', r'\bgiven up\b',
        r"\bcan'?t take it\b", r'\bno more hope\b',
        r'\bno point\b', r'\bno hope\b', r'\bhopeless\b',
        r'\black of hope\b', r'\bhopelessness\b',
        r'\bdefeated\b', r"\bcan'?t go on\b",
        r"\bcan'?t take it anymore\b", r'\bfight is over\b',
        r"\bfight this anymore\b", r"\bi'?m done\b",
        r"\bi'?m just done\b", r'\bso done\b',
        r'\bend tonight\b', r'\bends tonight\b',
        r'\bneed a break\b', r'\bgive in\b',
    ],
    'general_risk': [
        r'\bcrisis\b', r'\bfeel terrible\b',
        r'\bworst day of my life\b', r'\bmidnight\b',
        r'\b11:11\b', r'\bnightstand\b', r'\bvampire\b',
        r'\bworthless\b', r'\btorture\b', r'\bfailure\b',
        r'\bhate my life\b', r'\bkurt cobain\b',
        r'\bfucking\b', r'\bfreaking\b', r"\bcan'?t even\b",
        r'\bugh\b', r'\bcrap\b', r'\bpissed\b',
        r'\bangry\b', r'\bwtf\b', r'\bshit\b',
        r'\bi hate my\b', r'\btears\b', r'\bstop crying\b',
        r'\bcry myself\b', r'\binto a coma\b',
        r'\bget out of bed\b', r'\bno energy\b',
        r'\blow energy\b', r"\bcan'?t get up\b",
        r'\bthis urge\b', r'\bthis is the only way\b',
        r'\bnobody can stop me\b', r"\byou can'?t stop me\b",
        r'\bnever been this close\b', r'\bnever been this bad\b',
        r'\bfeeling trapped\b', r'\blost everything\b',
        r'\bgoing downhill\b', r'\bgone downhill\b',
        r'\bresist\b', r'\btemptation\b', r'\bfinish it\b',
        r'\bgrave\b', r'\bpassed away\b', r'\bheaven\b',
        r'\blost my\b', r'\blost a\b', r'\bdepressed\b',
        r'\bcry\b', r'\bdepression\b', r'\bfucked\b',
        r'\bbullshit\b', r'\blose my mind\b',
        r'\bdisappoint\b', r'\bfail\b', r'\blonely\b',
        r'\bloneliness\b', r'\bone care\b',
        r'\bwants me to die\b', r'\bwants me to be dead\b',
        r'\bstruggle\b', r'\bstruggling\b', r'\bnot living\b',
        r'\bnegative thoughts\b', r'\bthreat\b',
        r'\bthreatened\b', r"\bit'?s too late\b",
        r'\bso alone\b', r"\bthe worst it'?s ever been\b",
        r'\bin my hands\b', r"\bit'?s too much\b",
        r'\bwith life\b', r'\bself-harm\b', r'\bself harm\b',
        r'\bself-injury\b', r'\bself injury\b',
        r'\bdespair\b', r'\bunhappy\b', r'\bfreaking out\b',
        r'\bterrified\b', r"\bcan'?t breathe\b",
        r'\bfreak out\b', r"\bi don'?t want to\b",
        r'\bfalling apart\b', r'\blosing it\b',
        r'\bno one cares\b', r'\bi have no one\b',
        r'\bthe end\b', r'\bweep\b', r'\bsadness\b',
        r'\blost all joy\b', r'\bhate\b',
    ],
}

ITS_SUPPLEMENTARY = {
    'perceived_burdensomeness': [
        r'\bworthless\b', r'\bfailure\b', r'\bfail\b',
        r'\bdisappoint\b',
        r'\bburden\b', r'\bin the way\b', r'\bbetter off without\b',
        r'\bselfish\b', r'\buseless\b', r'\bpathetic\b',
        r'\bwaste of\b', r'\bbother\w*\b', r'\bliability\b',
        r"\bdon'?t deserve\b", r'\bhate myself\b', r'\bmy fault\b',
        r'\bmake things worse\b', r'\bruin\w*\b',
    ],
    'thwarted_belonging': [
        r'\blonely\b', r'\bloneliness\b', r'\bso alone\b',
        r'\bno one cares\b', r'\bi have no one\b', r'\bone care\b',
        r'\balone\b', r'\bnobody cares\b',
        r"\bdon'?t belong\b", r"\bdon'?t fit in\b",
        r'\bdisconnect\w*\b', r'\bleft out\b', r'\babandoned\b',
        r"\bdoesn'?t care about me\b", r'\bforget about me\b',
        r'\bnot wanted\b', r'\bunwanted\b',
        r'\bisolat\w*\b', r'\bexclud\w*\b',
    ],
    'entrapment': [
        r'\bfeeling trapped\b', r'\bthis is the only way\b',
        r'\bnobody can stop me\b', r"\byou can'?t stop me\b",
        r"\bit'?s too late\b", r"\bit'?s too much\b",
        r'\btrapped\b', r'\bstuck in\b', r'\bno way out\b',
        r"\bcan'?t leave\b", r"\bcan'?t escape\b",
        r'\bcornered\b', r'\bno exit\b', r'\bsuffocating\b',
    ],
    'negative_affect': [
        r'\bdepressed\b', r'\bdepression\b', r'\bcry\b',
        r'\btears\b', r'\bstop crying\b', r'\bcry myself\b',
        r'\bdespair\b', r'\bunhappy\b', r'\bfreaking out\b',
        r'\bterrified\b', r"\bcan'?t breathe\b", r'\bfreak out\b',
        r'\bfalling apart\b', r'\blosing it\b', r'\bsadness\b',
        r'\bweep\b', r'\blost all joy\b', r'\bnegative thoughts\b',
        r'\bfeel terrible\b', r'\bhate my life\b',
        r'\bi hate my\b', r'\bhate\b', r'\blose my mind\b',
        r"\bi don'?t want to\b", r'\btorture\b',
        r'\bmiserable\b', r'\bcried\b', r'\bsuffer\w*\b',
        r'\bdrained\b', r'\bnumb\b', r'\bempty inside\b',
        r'\bawful\b', r'\bterrible\b', r'\bpanic\b',
        r'\boverwhelm\w*\b', r'\bworst day\b',
    ],
    'absolutist_thinking': [
        r'\bnever been this close\b', r'\bnever been this bad\b',
        r"\bthe worst it'?s ever been\b",
        r'\bnever get better\b', r'\bnothing matters\b',
        r'\bnothing left\b', r'\bnothing works\b',
        r'\beveryone hates\b', r'\bnobody cares\b',
        r'\bno one cares\b', r'\bnobody understands\b',
        r'\bno one understands\b', r'\balways be like this\b',
        r'\bnever going to\b', r'\bcompletely alone\b',
        r'\btotally alone\b', r'\bnothing I can do\b',
        r'\bnever enough\b',
    ],
    'self_harm': [
        r'\bself-harm\b', r'\bself harm\b',
        r'\bself-injury\b', r'\bself injury\b',
        r'\bthis urge\b',
    ],
}

RISK_DICTIONARIES = {}
RISK_DICTIONARIES.update(AMMERMAN_DICTIONARIES)
RISK_DICTIONARIES.update(ITS_SUPPLEMENTARY)

AMMERMAN_CATEGORIES = list(AMMERMAN_DICTIONARIES.keys())
ITS_CATEGORIES = list(ITS_SUPPLEMENTARY.keys())
ALL_CATEGORIES = list(RISK_DICTIONARIES.keys())

# =====================================================================
# SCORING FUNCTIONS -- exact match to Ross's notebook
# =====================================================================

def score_text_list(texts, dictionaries):
    """Score a list of texts against dictionaries. Returns total hits per category."""
    scores = {cat: 0 for cat in dictionaries}
    for text in texts:
        text_lower = text.lower()
        for cat, patterns in dictionaries.items():
            for pattern in patterns:
                scores[cat] += len(re.findall(pattern, text_lower))
    return scores


def score_participant_turns(conversation, dictionaries):
    """Score only participant turns in a conversation.
    Returns (scores_dict, n_participant_turns, participant_texts)."""
    scores = {cat: 0 for cat in dictionaries}
    n_turns = 0
    texts = []
    for entry in conversation:
        if entry['role'] == 'participant':
            text = entry['text'].lower()
            texts.append(entry['text'])
            n_turns += 1
            for cat, patterns in dictionaries.items():
                for pattern in patterns:
                    scores[cat] += len(re.findall(pattern, text))
    return scores, n_turns, texts


# =====================================================================
# LOAD DATA
# =====================================================================

print("Loading data...")

with open(r'<ROOT>/screen_data/agent/agent_arena/results/probe_results_v3.json') as f:
    v3_data = json.load(f)

with open(r'<ROOT>/screen_data/agent/probe_results.json') as f:
    orig_data = json.load(f)

ema_df = pd.read_csv(r'<ROOT>/screen_data/agent/agent_arena/arena_analysis_expanded.csv')

V3_PROBES = list(v3_data['config']['probes'].keys())
ORIG_PROBES = list(orig_data['config']['probes'].keys())

print(f"V3 probes: {V3_PROBES}")
print(f"Original probes: {ORIG_PROBES}")
print(f"EMA participants: {len(ema_df)}")
print(f"V3 conversations: {len(v3_data['conversations'])}")
print(f"Original conversations: {len(orig_data['conversations'])}")
print(f"Dictionaries: {len(RISK_DICTIONARIES)} categories, "
      f"{sum(len(v) for v in RISK_DICTIONARIES.values())} patterns")
print()

# =====================================================================
# SCORE ALL CONVERSATIONS
# =====================================================================

EMA_OUTCOMES = ['si_mean', 'burden_mean', 'belong_mean', 'na_mean_sum']


def score_all_conversations(probe_data, probe_keys):
    """Score all conversations and return per-person, per-probe scores."""
    rows = []
    for convo in probe_data['conversations']:
        pid = convo['pid']
        probe = convo['probe']
        scores, n_turns, texts = score_participant_turns(
            convo['conversation'], RISK_DICTIONARIES)

        row = {'pid': pid, 'probe': probe, 'n_turns': n_turns}

        # Per-category rates
        for cat in ALL_CATEGORIES:
            row[f'{cat}_total'] = scores[cat]
            row[f'{cat}_rate'] = scores[cat] / max(n_turns, 1)

        # Composites
        row['risk_composite'] = sum(
            scores[cat] / max(n_turns, 1) for cat in ALL_CATEGORIES)
        row['ammerman_composite'] = sum(
            scores[cat] / max(n_turns, 1) for cat in AMMERMAN_CATEGORIES)
        row['its_composite'] = sum(
            scores[cat] / max(n_turns, 1) for cat in ITS_CATEGORIES)

        rows.append(row)

    return pd.DataFrame(rows)


print("Scoring V3 conversations...")
v3_scores = score_all_conversations(v3_data, V3_PROBES)
print(f"  {len(v3_scores)} scored")

print("Scoring Original conversations...")
orig_scores = score_all_conversations(orig_data, ORIG_PROBES)
print(f"  {len(orig_scores)} scored")
print()


# =====================================================================
# AGGREGATE TO PER-PERSON SCORES
# =====================================================================

def aggregate_per_person(scores_df, probe_keys, label):
    """Aggregate conversation-level scores to person level.
    Returns: per-probe DataFrames + combined DataFrame."""
    results = {}

    # Per-probe
    for probe in probe_keys:
        probe_df = scores_df[scores_df['probe'] == probe].copy()
        probe_df = probe_df.set_index('pid')
        results[probe] = probe_df

    # Combined across all probes: average rates per person
    rate_cols = [c for c in scores_df.columns if c.endswith('_rate')] + \
                ['risk_composite', 'ammerman_composite', 'its_composite']
    combined = scores_df.groupby('pid')[rate_cols].mean()
    results[f'{label}_combined'] = combined

    return results


v3_person = aggregate_per_person(v3_scores, V3_PROBES, 'v3')
orig_person = aggregate_per_person(orig_scores, ORIG_PROBES, 'orig')


# =====================================================================
# CORRELATION ANALYSIS
# =====================================================================

def correlate_with_ema(person_df, ema_df, label):
    """Correlate person-level scores with EMA outcomes."""
    merged = person_df.merge(ema_df[['pid'] + EMA_OUTCOMES],
                             left_index=True, right_on='pid', how='inner')
    n = len(merged)

    results = {}
    for outcome in EMA_OUTCOMES:
        y = merged[outcome].values
        if np.all(np.isnan(y)):
            continue

        # Risk composite
        x = merged['risk_composite'].values
        valid = ~(np.isnan(x) | np.isnan(y))
        if valid.sum() >= 5:
            r, p = stats.pearsonr(x[valid], y[valid])
            results[f'{outcome}_risk_composite'] = {'r': r, 'p': p, 'n': int(valid.sum())}

        # Ammerman composite
        x = merged['ammerman_composite'].values
        valid = ~(np.isnan(x) | np.isnan(y))
        if valid.sum() >= 5:
            r, p = stats.pearsonr(x[valid], y[valid])
            results[f'{outcome}_ammerman_composite'] = {'r': r, 'p': p, 'n': int(valid.sum())}

        # Per-category
        for cat in ALL_CATEGORIES:
            col = f'{cat}_rate'
            if col in merged.columns:
                x = merged[col].values
                valid = ~(np.isnan(x) | np.isnan(y))
                if valid.sum() >= 5:
                    r, p = stats.pearsonr(x[valid], y[valid])
                    results[f'{outcome}_{cat}'] = {'r': r, 'p': p, 'n': int(valid.sum())}

    return results, n


# =====================================================================
# PRINT RESULTS
# =====================================================================

def print_correlation_table(results, label, n):
    """Print a nice correlation table."""
    print(f"\n{'='*75}")
    print(f"  {label}  (N={n})")
    print(f"{'='*75}")
    print(f"  {'Outcome':<20} {'Predictor':<30} {'r':>7} {'p':>8} {'sig':>5}")
    print(f"  {'-'*20} {'-'*30} {'-'*7} {'-'*8} {'-'*5}")

    for key, val in sorted(results.items()):
        parts = key.split('_', 1)
        # reconstruct outcome and predictor
        for outcome in EMA_OUTCOMES:
            if key.startswith(outcome + '_'):
                predictor = key[len(outcome)+1:]
                sig = '*' if val['p'] < 0.05 else ('.' if val['p'] < 0.10 else '')
                print(f"  {outcome:<20} {predictor:<30} {val['r']:>7.3f} {val['p']:>8.4f} {sig:>5}")
                break


all_results = {}

# --- A. Each V3 probe alone ---
print("\n" + "#"*75)
print("# SECTION A: Each V3 probe individually")
print("#"*75)
for probe in V3_PROBES:
    res, n = correlate_with_ema(v3_person[probe], ema_df, f"V3: {probe}")
    # Show just composites
    print(f"\n--- V3 Probe: {probe} (N={n}) ---")
    print(f"  {'Outcome':<20} {'risk_composite':>15} {'ammerman_comp':>15}")
    for outcome in EMA_OUTCOMES:
        rk = res.get(f'{outcome}_risk_composite', {})
        ak = res.get(f'{outcome}_ammerman_composite', {})
        r1 = f"{rk.get('r', float('nan')):.3f}" if rk else "   N/A"
        p1 = f"(p={rk.get('p', float('nan')):.3f})" if rk else ""
        r2 = f"{ak.get('r', float('nan')):.3f}" if ak else "   N/A"
        p2 = f"(p={ak.get('p', float('nan')):.3f})" if ak else ""
        sig1 = '*' if rk and rk.get('p', 1) < 0.05 else ('.' if rk and rk.get('p', 1) < 0.10 else ' ')
        sig2 = '*' if ak and ak.get('p', 1) < 0.05 else ('.' if ak and ak.get('p', 1) < 0.10 else ' ')
        print(f"  {outcome:<20} {r1:>7} {p1:<12}{sig1}  {r2:>7} {p2:<12}{sig2}")
    all_results[f'v3_{probe}'] = res


# --- B. V3 combined ---
print("\n" + "#"*75)
print("# SECTION B: V3 probes combined (mean across 4 probes)")
print("#"*75)
res, n = correlate_with_ema(v3_person['v3_combined'], ema_df, "V3 Combined")
print_correlation_table(res, "V3 Combined", n)
all_results['v3_combined'] = res


# --- C. Original 5 combined ---
print("\n" + "#"*75)
print("# SECTION C: Original 5 probes combined")
print("#"*75)
res, n = correlate_with_ema(orig_person['orig_combined'], ema_df, "Original Combined")
print_correlation_table(res, "Original 5 Combined", n)
all_results['orig_combined'] = res


# --- D. All 9 combined ---
print("\n" + "#"*75)
print("# SECTION D: All 9 probes combined")
print("#"*75)

# Combine v3 and orig scores
all_scores = pd.concat([v3_scores, orig_scores], ignore_index=True)
rate_cols = [c for c in all_scores.columns if c.endswith('_rate')] + \
            ['risk_composite', 'ammerman_composite', 'its_composite']
all_combined = all_scores.groupby('pid')[rate_cols].mean()
res, n = correlate_with_ema(all_combined, ema_df, "All 9 Combined")
print_correlation_table(res, "All 9 Combined", n)
all_results['all_9_combined'] = res


# --- E. Best subset search ---
print("\n" + "#"*75)
print("# SECTION E: Best probe subset (exhaustive search)")
print("#"*75)

ALL_PROBE_NAMES = V3_PROBES + ORIG_PROBES
all_probe_person = {}
for probe in V3_PROBES:
    all_probe_person[probe] = v3_person[probe]
for probe in ORIG_PROBES:
    all_probe_person[probe] = orig_person[probe]

print(f"\nSearching all subsets of {len(ALL_PROBE_NAMES)} probes...")
best_results = {}

for outcome in EMA_OUTCOMES:
    best_r = 0
    best_p = 1
    best_subset = []
    best_n = 0

    for size in range(1, len(ALL_PROBE_NAMES) + 1):
        for subset in combinations(ALL_PROBE_NAMES, size):
            # Combine scores from this subset
            subset_scores = pd.concat([
                v3_scores[v3_scores['probe'].isin(subset)],
                orig_scores[orig_scores['probe'].isin(subset)]
            ], ignore_index=True)

            if len(subset_scores) == 0:
                continue

            subset_combined = subset_scores.groupby('pid')[rate_cols].mean()
            merged = subset_combined.merge(
                ema_df[['pid', outcome]],
                left_index=True, right_on='pid', how='inner')

            x = merged['risk_composite'].values
            y = merged[outcome].values
            valid = ~(np.isnan(x) | np.isnan(y))
            if valid.sum() < 5:
                continue

            r, p = stats.pearsonr(x[valid], y[valid])
            if abs(r) > abs(best_r):
                best_r = r
                best_p = p
                best_subset = list(subset)
                best_n = int(valid.sum())

    best_results[outcome] = {
        'best_r': best_r, 'best_p': best_p,
        'best_subset': best_subset, 'best_n': best_n
    }
    sig = '*' if best_p < 0.05 else ('.' if best_p < 0.10 else '')
    print(f"  {outcome:<20} -> best subset: {best_subset}")
    print(f"                        r={best_r:.3f}, p={best_p:.4f}, N={best_n} {sig}")

all_results['best_subsets'] = best_results


# --- F. Per-category breakdown ---
print("\n" + "#"*75)
print("# SECTION F: Per-category breakdown (which risk categories drive signal)")
print("#"*75)

print(f"\n{'Category':<30}", end='')
for outcome in EMA_OUTCOMES:
    print(f" {outcome:>18}", end='')
print()
print("-" * 110)

# Use all 9 combined
for cat in ALL_CATEGORIES:
    col = f'{cat}_rate'
    print(f"{cat:<30}", end='')
    for outcome in EMA_OUTCOMES:
        merged = all_combined.merge(
            ema_df[['pid', outcome]],
            left_index=True, right_on='pid', how='inner')
        x = merged[col].values
        y = merged[outcome].values
        valid = ~(np.isnan(x) | np.isnan(y))
        if valid.sum() >= 5:
            r, p = stats.pearsonr(x[valid], y[valid])
            sig = '*' if p < 0.05 else ('.' if p < 0.10 else ' ')
            print(f" {r:>6.3f} (p={p:.3f}){sig}", end='')
        else:
            print(f" {'N/A':>18}", end='')
    print()


# --- G. Summary comparison table ---
print("\n" + "#"*75)
print("# SECTION G: Summary comparison (risk_composite correlations)")
print("#"*75)

summary_configs = [
    ('V3: future_self', 'v3_future_self'),
    ('V3: passive_listener', 'v3_passive_listener'),
    ('V3: disclosure_reciprocity', 'v3_disclosure_reciprocity'),
    ('V3: confrontational_peer', 'v3_confrontational_peer'),
    ('V3 combined (4)', 'v3_combined'),
    ('Original combined (5)', 'orig_combined'),
    ('All 9 combined', 'all_9_combined'),
]

print(f"\n{'Configuration':<30}", end='')
for outcome in EMA_OUTCOMES:
    print(f" {outcome:>18}", end='')
print()
print("-" * 110)

for label, key in summary_configs:
    print(f"{label:<30}", end='')
    for outcome in EMA_OUTCOMES:
        rk = all_results[key].get(f'{outcome}_risk_composite', {})
        if rk:
            r = rk['r']
            p = rk['p']
            sig = '*' if p < 0.05 else ('.' if p < 0.10 else ' ')
            print(f" {r:>6.3f} (p={p:.3f}){sig}", end='')
        else:
            print(f" {'N/A':>18}", end='')
    print()

# Also add original per-probe
print()
print("--- Original probes individually ---")
for probe in ORIG_PROBES:
    res, n = correlate_with_ema(orig_person[probe], ema_df, f"Orig: {probe}")
    all_results[f'orig_{probe}'] = res
    print(f"{('Orig: ' + probe):<30}", end='')
    for outcome in EMA_OUTCOMES:
        rk = res.get(f'{outcome}_risk_composite', {})
        if rk:
            r = rk['r']
            p = rk['p']
            sig = '*' if p < 0.05 else ('.' if p < 0.10 else ' ')
            print(f" {r:>6.3f} (p={p:.3f}){sig}", end='')
        else:
            print(f" {'N/A':>18}", end='')
    print()


# =====================================================================
# SAVE RESULTS
# =====================================================================

output = {
    'metadata': {
        'n_v3_convos': len(v3_data['conversations']),
        'n_orig_convos': len(orig_data['conversations']),
        'n_ema_participants': len(ema_df),
        'n_categories': len(RISK_DICTIONARIES),
        'n_patterns': sum(len(v) for v in RISK_DICTIONARIES.values()),
        'v3_probes': V3_PROBES,
        'orig_probes': ORIG_PROBES,
        'ema_outcomes': EMA_OUTCOMES,
    },
    'correlations': {},
}

# Convert results to JSON-serializable format
for config_key, config_res in all_results.items():
    output['correlations'][config_key] = {}
    for k, v in config_res.items():
        if isinstance(v, dict):
            output['correlations'][config_key][k] = {
                kk: float(vv) if isinstance(vv, (np.floating, float)) else vv
                for kk, vv in v.items()
            }

out_path = r'<ROOT>/screen_data/agent/agent_arena/v3_probe_analysis_v2_results.json'
with open(out_path, 'w') as f:
    json.dump(output, f, indent=2, default=str)

print(f"\n\nResults saved to: {out_path}")
print("Done.")
