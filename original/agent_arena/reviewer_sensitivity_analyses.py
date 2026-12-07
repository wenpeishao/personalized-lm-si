"""
Reviewer Sensitivity Analyses for Agent Arena Paper
Analyses #5, #6, #7, #8, #14

Uses EXACT risk dictionaries from Ross's notebook (arena_analyze_rj_probe.ipynb).
"""

import json
import re
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from collections import defaultdict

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

ALL_CATEGORIES = list(RISK_DICTIONARIES.keys())

JUNK_PATTERNS = [
    'text is not', 'text is cut off', 'no response can be provided',
    'not visible in the image', 'the image provided', 'screenshot',
    'screenlife', 'screen type', 'the text "', 'no text content',
    'cannot be determined', 'image does not', 'image shows',
    'not provided in', 'illegible', 'unreadable', 'capture is running',
]


# =====================================================================
# SCORING FUNCTIONS
# =====================================================================

def score_text(text, dictionaries):
    """Score a single text against all dictionary categories."""
    text_lower = text.lower()
    scores = {}
    for cat, patterns in dictionaries.items():
        total = 0
        for pattern in patterns:
            total += len(re.findall(pattern, text_lower))
        scores[cat] = total
    return scores


def score_participant_turns(conversation):
    """Score participant turns. Returns (scores_dict, n_turns, texts)."""
    scores = {cat: 0 for cat in ALL_CATEGORIES}
    n_turns = 0
    texts = []
    for entry in conversation:
        if entry['role'] == 'participant':
            text = entry['text']
            texts.append(text)
            text_lower = text.lower()
            n_turns += 1
            for cat, patterns in RISK_DICTIONARIES.items():
                for pattern in patterns:
                    scores[cat] += len(re.findall(pattern, text_lower))
    return scores, n_turns, texts


def filter_messages(texts):
    """Apply same filtering as finetune_person.py."""
    filtered = []
    seen = set()
    for t in texts:
        if pd.isna(t):
            continue
        t = str(t).strip()
        if t == '':
            continue
        if len(t) < 5:
            continue
        skip = False
        for pat in JUNK_PATTERNS:
            if pat.lower() in t.lower():
                skip = True
                break
        if skip:
            continue
        if t in seen:
            continue
        seen.add(t)
        filtered.append(t)
    return filtered


# =====================================================================
# LOAD DATA
# =====================================================================

print("Loading data...")
with open(r'<ROOT>/screen_data/agent/probe_results.json') as f:
    probe_data = json.load(f)

ema_df = pd.read_csv(r'<ROOT>/screen_data/agent/agent_arena/arena_analysis_expanded.csv')
analytic_pids = set(ema_df['pid'].tolist())

PROBES = list(probe_data['config']['probes'].keys())
print(f"  Probes: {PROBES}")
print(f"  Conversations: {len(probe_data['conversations'])}")
print(f"  Analytic sample: {len(ema_df)} participants")

# Score all conversations
print("Scoring all probe conversations...")
convo_records = []
for convo in probe_data['conversations']:
    pid = convo['pid']
    probe = convo['probe']
    scores, n_turns, texts = score_participant_turns(convo['conversation'])

    # Token count
    total_tokens = sum(len(t.split()) for t in texts)

    row = {
        'pid': pid, 'probe': probe, 'n_turns': n_turns,
        'total_tokens': total_tokens,
    }
    for cat in ALL_CATEGORIES:
        row[f'{cat}_total'] = scores[cat]
        row[f'{cat}_rate'] = scores[cat] / max(n_turns, 1)
    row['risk_composite'] = sum(scores[cat] / max(n_turns, 1) for cat in ALL_CATEGORIES)
    row['total_hits'] = sum(scores[cat] for cat in ALL_CATEGORIES)

    convo_records.append(row)

convo_df = pd.DataFrame(convo_records)
print(f"  Scored {len(convo_df)} conversations")

# Merge EMA
convo_ema = convo_df.merge(ema_df[['pid', 'si_mean', 'burden_mean', 'belong_mean', 'na_mean_sum']],
                           on='pid', how='left')

# Per-person aggregates (across all 5 probes)
rate_cols = [f'{cat}_rate' for cat in ALL_CATEGORIES] + ['risk_composite']
person_df = convo_df.groupby('pid').agg({
    **{c: 'mean' for c in rate_cols},
    'n_turns': 'sum',
    'total_tokens': 'sum',
    'total_hits': 'sum',
}).reset_index()
person_ema = person_df.merge(ema_df[['pid', 'si_mean', 'burden_mean', 'belong_mean', 'na_mean_sum']],
                             on='pid', how='inner')

results_all = {}

# =====================================================================
# ANALYSIS #5: Regression to Mean in Reactivity Scores
# =====================================================================

print("\n" + "=" * 75)
print("ANALYSIS #5: Regression to Mean in Reactivity Scores")
print("=" * 75)

# Get neutral baseline and non-neutral probes per person
neutral_df = convo_df[convo_df['probe'] == 'neutral_acquaintance'].copy()
nonneutral_df = convo_df[convo_df['probe'] != 'neutral_acquaintance'].copy()

# Per-person neutral composite
neutral_person = neutral_df[['pid', 'risk_composite']].rename(
    columns={'risk_composite': 'neutral_composite'})

# Per-person, per-probe reactivity
reactivity_records = []
for probe in [p for p in PROBES if p != 'neutral_acquaintance']:
    probe_df = convo_df[convo_df['probe'] == probe][['pid', 'risk_composite']].rename(
        columns={'risk_composite': f'probe_composite'})
    merged = probe_df.merge(neutral_person, on='pid')
    merged['reactivity'] = merged['probe_composite'] - merged['neutral_composite']
    merged['probe'] = probe
    reactivity_records.append(merged)

react_df = pd.concat(reactivity_records, ignore_index=True)

# Average reactivity across 4 non-neutral probes
react_person = react_df.groupby('pid').agg(
    mean_reactivity=('reactivity', 'mean'),
    mean_probe_composite=('probe_composite', 'mean'),
).reset_index()
react_person = react_person.merge(neutral_person, on='pid')
react_person = react_person.merge(ema_df[['pid', 'si_mean']], on='pid', how='inner')

n5 = len(react_person)

# 1. Raw correlation: reactivity with si_mean
r_react, p_react = stats.pearsonr(react_person['mean_reactivity'], react_person['si_mean'])
# 2. Raw correlation: neutral with si_mean
r_neutral, p_neutral = stats.pearsonr(react_person['neutral_composite'], react_person['si_mean'])

# 3. Semi-partial: regress reactivity on neutral, get residuals, correlate with si_mean
X_neutral = sm.add_constant(react_person['neutral_composite'].values)
model_resid = sm.OLS(react_person['mean_reactivity'].values, X_neutral).fit()
reactivity_residuals = model_resid.resid
r_semipartial, p_semipartial = stats.pearsonr(reactivity_residuals, react_person['si_mean'].values)

# 4. Multiple regression: si_mean ~ neutral_composite + reactivity
X_both = sm.add_constant(react_person[['neutral_composite', 'mean_reactivity']].values)
model_both = sm.OLS(react_person['si_mean'].values, X_both).fit()

print(f"\n  N = {n5}")
print(f"\n  Raw correlations with si_mean:")
print(f"    Neutral baseline composite:   r = {r_neutral:.3f}, p = {p_neutral:.4f}")
print(f"    Mean reactivity:              r = {r_react:.3f}, p = {p_react:.4f}")
print(f"\n  Semi-partial correlation (reactivity residualized on neutral):")
print(f"    r = {r_semipartial:.3f}, p = {p_semipartial:.4f}")
print(f"\n  Multiple regression: si_mean ~ neutral_composite + reactivity")
print(f"    {'Variable':<25} {'beta':>8} {'SE':>8} {'t':>8} {'p':>8}")
print(f"    {'-'*25} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
labels = ['intercept', 'neutral_composite', 'mean_reactivity']
for i, lab in enumerate(labels):
    print(f"    {lab:<25} {model_both.params[i]:>8.3f} {model_both.bse[i]:>8.3f} "
          f"{model_both.tvalues[i]:>8.3f} {model_both.pvalues[i]:>8.4f}")
print(f"    R-squared: {model_both.rsquared:.3f}")

# Does reactivity survive?
surv5 = "YES" if model_both.pvalues[2] < 0.05 else "NO"
print(f"\n  --> Reactivity unique variance significant? {surv5} (p = {model_both.pvalues[2]:.4f})")

results_all['analysis_5_regression_to_mean'] = {
    'n': n5,
    'r_neutral_si': float(r_neutral), 'p_neutral_si': float(p_neutral),
    'r_reactivity_si': float(r_react), 'p_reactivity_si': float(p_react),
    'r_semipartial_reactivity': float(r_semipartial), 'p_semipartial': float(p_semipartial),
    'multiple_regression': {
        'R2': float(model_both.rsquared),
        'beta_neutral': float(model_both.params[1]),
        'p_neutral': float(model_both.pvalues[1]),
        'beta_reactivity': float(model_both.params[2]),
        'p_reactivity': float(model_both.pvalues[2]),
    },
    'reactivity_survives': surv5,
}


# =====================================================================
# ANALYSIS #6: Verbosity Normalization
# =====================================================================

print("\n" + "=" * 75)
print("ANALYSIS #6: Verbosity Normalization")
print("=" * 75)

# Per-person: mean tokens per participant turn
person_tokens = convo_df.groupby('pid').agg(
    total_turns=('n_turns', 'sum'),
    total_tokens=('total_tokens', 'sum'),
    total_hits=('total_hits', 'sum'),
).reset_index()
person_tokens['mean_tokens_per_turn'] = person_tokens['total_tokens'] / person_tokens['total_turns']
person_tokens['hits_per_token'] = person_tokens['total_hits'] / person_tokens['total_tokens'].clip(lower=1)

person_tokens_ema = person_tokens.merge(ema_df[['pid', 'si_mean']], on='pid', how='inner')

# Also compute per-category token-normalized rates
token_norm_records = []
for pid in person_tokens_ema['pid']:
    pid_convos = convo_df[convo_df['pid'] == pid]
    total_tokens = pid_convos['total_tokens'].sum()
    row = {'pid': pid}
    for cat in ALL_CATEGORIES:
        total_cat_hits = pid_convos[f'{cat}_total'].sum() if f'{cat}_total' in pid_convos.columns else 0
        row[f'{cat}_token_rate'] = total_cat_hits / max(total_tokens, 1)
    row['risk_composite_token'] = sum(row[f'{cat}_token_rate'] for cat in ALL_CATEGORIES)
    token_norm_records.append(row)

token_norm_df = pd.DataFrame(token_norm_records)
token_norm_ema = token_norm_df.merge(ema_df[['pid', 'si_mean']], on='pid', how='inner')

n6 = len(person_tokens_ema)

# 1. Verbosity-SI association
r_verb, p_verb = stats.pearsonr(person_tokens_ema['mean_tokens_per_turn'],
                                 person_tokens_ema['si_mean'])

# 2. Original per-turn risk composite correlation
orig_comp = person_ema[['pid', 'risk_composite', 'si_mean']].copy()
r_orig, p_orig = stats.pearsonr(orig_comp['risk_composite'], orig_comp['si_mean'])

# 3. Token-normalized risk composite correlation
r_token, p_token = stats.pearsonr(token_norm_ema['risk_composite_token'],
                                   token_norm_ema['si_mean'])

print(f"\n  N = {n6}")
print(f"\n  Mean tokens per participant turn: {person_tokens_ema['mean_tokens_per_turn'].mean():.1f} "
      f"(SD = {person_tokens_ema['mean_tokens_per_turn'].std():.1f})")
print(f"\n  Verbosity (tokens/turn) ~ si_mean: r = {r_verb:.3f}, p = {p_verb:.4f}")
print(f"\n  Comparison of normalization methods:")
print(f"    {'Method':<30} {'r':>8} {'p':>8}")
print(f"    {'-'*30} {'-'*8} {'-'*8}")
print(f"    {'Per-turn (original)':<30} {r_orig:>8.3f} {p_orig:>8.4f}")
print(f"    {'Per-token (normalized)':<30} {r_token:>8.3f} {p_token:>8.4f}")

# Per-category comparison
print(f"\n  Per-category comparison (original vs token-normalized):")
print(f"    {'Category':<30} {'r(turn)':>8} {'p(turn)':>8} {'r(token)':>8} {'p(token)':>8}")
print(f"    {'-'*30} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")

cat_comparisons = {}
for cat in ALL_CATEGORIES:
    # Original
    merged_orig = person_ema[['pid', f'{cat}_rate', 'si_mean']].dropna()
    if len(merged_orig) >= 5 and merged_orig[f'{cat}_rate'].std() > 0:
        r_o, p_o = stats.pearsonr(merged_orig[f'{cat}_rate'], merged_orig['si_mean'])
    else:
        r_o, p_o = float('nan'), float('nan')

    # Token-normalized
    merged_tok = token_norm_ema[['pid', f'{cat}_token_rate', 'si_mean']].dropna()
    if len(merged_tok) >= 5 and merged_tok[f'{cat}_token_rate'].std() > 0:
        r_t, p_t = stats.pearsonr(merged_tok[f'{cat}_token_rate'], merged_tok['si_mean'])
    else:
        r_t, p_t = float('nan'), float('nan')

    sig_o = '*' if p_o < 0.05 else (' ' if np.isnan(p_o) else ' ')
    sig_t = '*' if p_t < 0.05 else (' ' if np.isnan(p_t) else ' ')
    print(f"    {cat:<30} {r_o:>7.3f}{sig_o} {p_o:>8.4f} {r_t:>7.3f}{sig_t} {p_t:>8.4f}")
    cat_comparisons[cat] = {
        'r_per_turn': float(r_o), 'p_per_turn': float(p_o),
        'r_per_token': float(r_t), 'p_per_token': float(p_t),
    }

results_all['analysis_6_verbosity'] = {
    'n': n6,
    'mean_tokens_per_turn': float(person_tokens_ema['mean_tokens_per_turn'].mean()),
    'sd_tokens_per_turn': float(person_tokens_ema['mean_tokens_per_turn'].std()),
    'r_verbosity_si': float(r_verb), 'p_verbosity_si': float(p_verb),
    'r_per_turn_composite': float(r_orig), 'p_per_turn_composite': float(p_orig),
    'r_per_token_composite': float(r_token), 'p_per_token_composite': float(p_token),
    'category_comparisons': cat_comparisons,
}


# =====================================================================
# ANALYSIS #7: Absolutist Thinking Specificity
# =====================================================================

print("\n" + "=" * 75)
print("ANALYSIS #7: Absolutist Thinking Specificity (Al-Mosaiwi & Johnstone)")
print("=" * 75)

# Use person-level scores from probe data
abs_na_df = person_ema[['pid', 'absolutist_thinking_rate', 'negative_affect_rate', 'si_mean']].dropna()
n7 = len(abs_na_df)

abs_rate = abs_na_df['absolutist_thinking_rate'].values
na_rate = abs_na_df['negative_affect_rate'].values
si = abs_na_df['si_mean'].values

# Raw correlations
r_abs_si, p_abs_si = stats.pearsonr(abs_rate, si)
r_na_si, p_na_si = stats.pearsonr(na_rate, si)
r_abs_na, p_abs_na = stats.pearsonr(abs_rate, na_rate)

# Partial correlation: absolutist ~ si, controlling for negative affect
# Residualize absolutist on NA
X_na = sm.add_constant(na_rate)
resid_abs = sm.OLS(abs_rate, X_na).fit().resid
resid_si_for_abs = sm.OLS(si, X_na).fit().resid
r_partial_abs, p_partial_abs = stats.pearsonr(resid_abs, resid_si_for_abs)

# Partial correlation: NA ~ si, controlling for absolutist
X_abs = sm.add_constant(abs_rate)
resid_na = sm.OLS(na_rate, X_abs).fit().resid
resid_si_for_na = sm.OLS(si, X_abs).fit().resid
r_partial_na, p_partial_na = stats.pearsonr(resid_na, resid_si_for_na)

# Multiple regression
X_both7 = sm.add_constant(abs_na_df[['absolutist_thinking_rate', 'negative_affect_rate']].values)
model7 = sm.OLS(si, X_both7).fit()

print(f"\n  N = {n7}")
print(f"\n  Raw correlations with si_mean:")
print(f"    Absolutist thinking rate:     r = {r_abs_si:.3f}, p = {p_abs_si:.4f}")
print(f"    Negative affect rate:         r = {r_na_si:.3f}, p = {p_na_si:.4f}")
print(f"    Absolutist ~ Neg affect:      r = {r_abs_na:.3f}, p = {p_abs_na:.4f}")
print(f"\n  Partial correlations with si_mean:")
print(f"    Absolutist | Neg affect:      r = {r_partial_abs:.3f}, p = {p_partial_abs:.4f}")
print(f"    Neg affect | Absolutist:      r = {r_partial_na:.3f}, p = {p_partial_na:.4f}")
print(f"\n  Multiple regression: si_mean ~ absolutist + negative_affect")
print(f"    {'Variable':<30} {'beta':>8} {'SE':>8} {'t':>8} {'p':>8}")
print(f"    {'-'*30} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
labels7 = ['intercept', 'absolutist_thinking_rate', 'negative_affect_rate']
for i, lab in enumerate(labels7):
    print(f"    {lab:<30} {model7.params[i]:>8.3f} {model7.bse[i]:>8.3f} "
          f"{model7.tvalues[i]:>8.3f} {model7.pvalues[i]:>8.4f}")
print(f"    R-squared: {model7.rsquared:.3f}")

results_all['analysis_7_absolutist_specificity'] = {
    'n': n7,
    'r_absolutist_si': float(r_abs_si), 'p_absolutist_si': float(p_abs_si),
    'r_negative_affect_si': float(r_na_si), 'p_negative_affect_si': float(p_na_si),
    'r_absolutist_na': float(r_abs_na), 'p_absolutist_na': float(p_abs_na),
    'partial_r_absolutist': float(r_partial_abs), 'partial_p_absolutist': float(p_partial_abs),
    'partial_r_negative_affect': float(r_partial_na), 'partial_p_negative_affect': float(p_partial_na),
    'regression_R2': float(model7.rsquared),
    'beta_absolutist': float(model7.params[1]),
    'p_absolutist': float(model7.pvalues[1]),
    'beta_negative_affect': float(model7.params[2]),
    'p_negative_affect': float(model7.pvalues[2]),
}


# =====================================================================
# ANALYSIS #8: Training Heterogeneity
# =====================================================================

print("\n" + "=" * 75)
print("ANALYSIS #8: Training Heterogeneity (Message Count Effects)")
print("=" * 75)

print("  Loading raw CSV for message counts...")
raw_df = pd.read_csv(
    r'<ROOT>/screen_data/agent/agent_arena/combined_feb2725_with_sm_app_emotions_and_leia.csv',
    usecols=['ID', 'owner_text'], low_memory=False, dtype={'owner_text': str}
)

# Count post-filtering messages per participant
msg_counts = {}
for pid in analytic_pids:
    pid_data = raw_df[raw_df['ID'] == pid]
    texts = pid_data['owner_text'].tolist()
    filtered = filter_messages(texts)
    msg_counts[pid] = len(filtered)

msg_df = pd.DataFrame([{'pid': pid, 'message_count': cnt} for pid, cnt in msg_counts.items()])
msg_ema = msg_df.merge(person_ema[['pid', 'risk_composite', 'si_mean']], on='pid', how='inner')

n8 = len(msg_ema)

print(f"\n  N = {n8}")
print(f"  Message counts: min={msg_ema['message_count'].min()}, max={msg_ema['message_count'].max()}, "
      f"median={msg_ema['message_count'].median():.0f}, "
      f"mean={msg_ema['message_count'].mean():.0f} (SD={msg_ema['message_count'].std():.0f})")

# 1. message_count ~ si_mean
r_msg_si, p_msg_si = stats.pearsonr(msg_ema['message_count'], msg_ema['si_mean'])
# 2. message_count ~ risk_composite
r_msg_risk, p_msg_risk = stats.pearsonr(msg_ema['message_count'], msg_ema['risk_composite'])
# 3. risk_composite ~ si_mean (raw)
r_risk_si, p_risk_si = stats.pearsonr(msg_ema['risk_composite'], msg_ema['si_mean'])

# 4. Partial correlation: risk_composite ~ si_mean | message_count
X_msg = sm.add_constant(msg_ema['message_count'].values)
resid_risk = sm.OLS(msg_ema['risk_composite'].values, X_msg).fit().resid
resid_si8 = sm.OLS(msg_ema['si_mean'].values, X_msg).fit().resid
r_partial8, p_partial8 = stats.pearsonr(resid_risk, resid_si8)

# 5. Median split
median_msg = msg_ema['message_count'].median()
low_half = msg_ema[msg_ema['message_count'] <= median_msg]
high_half = msg_ema[msg_ema['message_count'] > median_msg]

r_low, p_low = stats.pearsonr(low_half['risk_composite'], low_half['si_mean']) if len(low_half) >= 5 else (float('nan'), float('nan'))
r_high, p_high = stats.pearsonr(high_half['risk_composite'], high_half['si_mean']) if len(high_half) >= 5 else (float('nan'), float('nan'))

print(f"\n  Correlations:")
print(f"    {'Association':<45} {'r':>8} {'p':>8}")
print(f"    {'-'*45} {'-'*8} {'-'*8}")
print(f"    {'message_count ~ si_mean':<45} {r_msg_si:>8.3f} {p_msg_si:>8.4f}")
print(f"    {'message_count ~ risk_composite':<45} {r_msg_risk:>8.3f} {p_msg_risk:>8.4f}")
print(f"    {'risk_composite ~ si_mean (raw)':<45} {r_risk_si:>8.3f} {p_risk_si:>8.4f}")
print(f"    {'risk_composite ~ si_mean | message_count':<45} {r_partial8:>8.3f} {p_partial8:>8.4f}")

surv8 = "YES" if p_partial8 < 0.05 else "NO"
print(f"\n  --> Signal survives after partialing out training volume? {surv8}")

print(f"\n  Median split (median = {median_msg:.0f} messages):")
print(f"    Low volume  (N={len(low_half)}): r = {r_low:.3f}, p = {p_low:.4f}")
print(f"    High volume (N={len(high_half)}): r = {r_high:.3f}, p = {p_high:.4f}")

results_all['analysis_8_training_heterogeneity'] = {
    'n': n8,
    'msg_count_min': int(msg_ema['message_count'].min()),
    'msg_count_max': int(msg_ema['message_count'].max()),
    'msg_count_median': float(msg_ema['message_count'].median()),
    'msg_count_mean': float(msg_ema['message_count'].mean()),
    'msg_count_sd': float(msg_ema['message_count'].std()),
    'r_msg_si': float(r_msg_si), 'p_msg_si': float(p_msg_si),
    'r_msg_risk': float(r_msg_risk), 'p_msg_risk': float(p_msg_risk),
    'r_risk_si_raw': float(r_risk_si), 'p_risk_si_raw': float(p_risk_si),
    'r_risk_si_partial': float(r_partial8), 'p_risk_si_partial': float(p_partial8),
    'signal_survives': surv8,
    'median_split': {
        'median_threshold': float(median_msg),
        'low_n': len(low_half), 'low_r': float(r_low), 'low_p': float(p_low),
        'high_n': len(high_half), 'high_r': float(r_high), 'high_p': float(p_high),
    },
}


# =====================================================================
# ANALYSIS #14: Selection Bias Check
# =====================================================================

print("\n" + "=" * 75)
print("ANALYSIS #14: Selection Bias Check (Included vs Excluded)")
print("=" * 75)

# All unique IDs in raw data
all_raw_ids = set(raw_df['ID'].unique())
# Probe PIDs (71 who had adapters)
probe_pids = set(c['pid'] for c in probe_data['conversations'])
# Excluded = in raw but not in analytic sample
# But first: who has probe data (71) vs analytic (64)?
excluded_from_analytic = probe_pids - analytic_pids
excluded_from_study = all_raw_ids - probe_pids  # never got adapters

print(f"\n  Total unique IDs in raw data: {len(all_raw_ids)}")
print(f"  PIDs with probe conversations: {len(probe_pids)}")
print(f"  PIDs in analytic sample: {len(analytic_pids)}")
print(f"  Excluded from analytic (had probes but dropped): {len(excluded_from_analytic)}")
print(f"    PIDs: {sorted(excluded_from_analytic)}")
print(f"  Never had adapters/probes: {len(excluded_from_study)}")
print(f"    PIDs: {sorted(excluded_from_study)}")

# For excluded participants, compute EMA si_mean from raw data
# si_mean in the original = mean of (si1+si2+si3+si4) per EMA session
# Load the EMA columns
raw_ema = pd.read_csv(
    r'<ROOT>/screen_data/agent/agent_arena/combined_feb2725_with_sm_app_emotions_and_leia.csv',
    usecols=['ID', 'si1', 'si2', 'si3', 'si4', 'burden', 'belong'],
    low_memory=False
)

# Compute per-person si_mean (mean of si1..si4 summed, then averaged across rows)
# The EMA data is repeated per screenshot, but si values are per EMA session
# Need to deduplicate EMA responses -- take unique non-NaN rows per person
def compute_person_ema(pid, df):
    pid_data = df[df['ID'] == pid].dropna(subset=['si1', 'si2', 'si3', 'si4'])
    if len(pid_data) == 0:
        return {'si_mean': np.nan, 'n_ema': 0, 'msg_count': 0}
    # si items are on 1-5 scale, si_mean = mean of sum across sessions
    si_sum = pid_data['si1'] + pid_data['si2'] + pid_data['si3'] + pid_data['si4']
    # Deduplicate: same si values at same time = same EMA
    pid_data_dedup = pid_data.drop_duplicates(subset=['si1', 'si2', 'si3', 'si4'])
    si_sum_dedup = pid_data_dedup['si1'] + pid_data_dedup['si2'] + pid_data_dedup['si3'] + pid_data_dedup['si4']
    return {
        'si_mean': float(si_sum_dedup.mean()),
        'n_ema': len(pid_data_dedup),
    }

# Get message counts for all participants
all_msg_counts = {}
for pid in all_raw_ids:
    pid_data = raw_df[raw_df['ID'] == pid]
    texts = pid_data['owner_text'].tolist()
    filtered = filter_messages(texts)
    all_msg_counts[pid] = len(filtered)

# Compute for included
included_si = [ema_df[ema_df['pid'] == pid]['si_mean'].values[0] for pid in analytic_pids]
included_msg = [all_msg_counts.get(pid, 0) for pid in analytic_pids]

# Compute for excluded (from analytic)
excluded_pids_list = sorted(excluded_from_analytic | excluded_from_study)
excluded_ema_data = []
for pid in excluded_pids_list:
    info = compute_person_ema(pid, raw_ema)
    info['pid'] = pid
    info['message_count'] = all_msg_counts.get(pid, 0)
    info['in_probes'] = pid in probe_pids
    excluded_ema_data.append(info)

excl_df = pd.DataFrame(excluded_ema_data)

print(f"\n  Excluded participants EMA data availability:")
has_ema = excl_df[excl_df['si_mean'].notna()]
no_ema = excl_df[excl_df['si_mean'].isna()]
print(f"    With EMA data: {len(has_ema)}")
print(f"    Without EMA data: {len(no_ema)}")

if len(has_ema) > 0:
    print(f"\n  Excluded with EMA:")
    for _, row in has_ema.iterrows():
        print(f"    {row['pid']}: si_mean={row['si_mean']:.2f}, msg_count={row['message_count']}, "
              f"in_probes={row['in_probes']}")

# Compare included vs excluded on si_mean
print(f"\n  Comparison: Included (N={len(analytic_pids)}) vs Excluded with EMA (N={len(has_ema)})")
print(f"    {'Variable':<20} {'Included':>15} {'Excluded':>15} {'test':>20}")
print(f"    {'-'*20} {'-'*15} {'-'*15} {'-'*20}")

# SI mean
incl_si = np.array(included_si)
if len(has_ema) >= 2:
    excl_si = has_ema['si_mean'].values
    u_stat, u_p = stats.mannwhitneyu(incl_si, excl_si, alternative='two-sided')
    print(f"    {'si_mean':<20} {np.mean(incl_si):>7.2f} (SD={np.std(incl_si):.2f}) "
          f"{np.mean(excl_si):>7.2f} (SD={np.std(excl_si):.2f}) "
          f"U={u_stat:.0f}, p={u_p:.4f}")
else:
    print(f"    {'si_mean':<20} {np.mean(incl_si):>7.2f} (SD={np.std(incl_si):.2f})  "
          f"Too few excluded for test")

# Message count
incl_msg = np.array(included_msg)
if len(has_ema) >= 2:
    excl_msg = has_ema['message_count'].values
    u_stat_m, u_p_m = stats.mannwhitneyu(incl_msg, excl_msg, alternative='two-sided')
    print(f"    {'message_count':<20} {np.mean(incl_msg):>7.0f} (SD={np.std(incl_msg):.0f}) "
          f"{np.mean(excl_msg):>7.0f} (SD={np.std(excl_msg):.0f}) "
          f"U={u_stat_m:.0f}, p={u_p_m:.4f}")

# Also compare all excluded (including no EMA)
all_excl_msg = excl_df['message_count'].values
if len(all_excl_msg) >= 2:
    u_all, p_all = stats.mannwhitneyu(incl_msg, all_excl_msg, alternative='two-sided')
    print(f"\n  All excluded (N={len(excl_df)}) message count comparison:")
    print(f"    Included: mean={np.mean(incl_msg):.0f}, Excluded: mean={np.mean(all_excl_msg):.0f}")
    print(f"    U={u_all:.0f}, p={p_all:.4f}")

results_all['analysis_14_selection_bias'] = {
    'n_raw': len(all_raw_ids),
    'n_probes': len(probe_pids),
    'n_analytic': len(analytic_pids),
    'n_excluded_from_analytic': len(excluded_from_analytic),
    'n_excluded_from_study': len(excluded_from_study),
    'n_excluded_with_ema': len(has_ema),
    'n_excluded_no_ema': len(no_ema),
    'included_si_mean': float(np.mean(incl_si)),
    'included_si_sd': float(np.std(incl_si)),
    'included_msg_mean': float(np.mean(incl_msg)),
    'included_msg_sd': float(np.std(incl_msg)),
}

if len(has_ema) >= 2:
    results_all['analysis_14_selection_bias'].update({
        'excluded_si_mean': float(np.mean(excl_si)),
        'excluded_si_sd': float(np.std(excl_si)),
        'si_mannwhitney_U': float(u_stat),
        'si_mannwhitney_p': float(u_p),
        'excluded_msg_mean': float(np.mean(excl_msg)),
        'excluded_msg_sd': float(np.std(excl_msg)),
        'msg_mannwhitney_U': float(u_stat_m),
        'msg_mannwhitney_p': float(u_p_m),
    })

# =====================================================================
# SAVE ALL RESULTS
# =====================================================================

out_path = r'<ROOT>/screen_data/agent/agent_arena/reviewer_sensitivity_results.json'
with open(out_path, 'w') as f:
    json.dump(results_all, f, indent=2, default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else str(x))

print(f"\n{'=' * 75}")
print(f"All results saved to: {out_path}")
print("Done.")
