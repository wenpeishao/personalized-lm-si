# -*- coding: utf-8 -*-
# Temporal-split validation of the expression readout (adapters trained on the first vs second half of
# each person's messages). Imported as a module by revision/cluster/rb_temporal_expression.py; the
# dictionary and scoring part is also provided on its own as analysis/dictionary_scoring.py.
"""
Temporal Split Validation for Agent Arena
==========================================
Tests whether LoRA adapters trained on FIRST HALF vs SECOND HALF of
participants' messages produce similar clinical correlations, establishing
that the adapters capture stable traits rather than transient states.

Analyses:
  A. Stability Test: first-half vs second-half composite correlation + ICC
  B. Clinical Prediction: side-by-side correlations with EMA outcomes
  C. Per-Probe Stability: per-probe first-half vs second-half correlations
  D. Per-Category Stability: per-category first-half vs second-half rates
  E. Split-Half Reliability: Spearman-Brown corrected coefficient
"""

import json
import re
import numpy as np
import pandas as pd
from scipy import stats

# =====================================================================
# DICTIONARIES -- from Ross's notebook (arena_analyze_rj_probe.ipynb)
# Copied from v3_probe_analysis_v2.py which extracted them verbatim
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

# =====================================================================
# SCORING FUNCTIONS
# =====================================================================

def score_participant_turns(conversation, dictionaries):
    """Score only participant turns. Returns (scores_dict, n_turns)."""
    scores = {cat: 0 for cat in dictionaries}
    n_turns = 0
    for entry in conversation:
        if entry['role'] == 'participant':
            text = entry['text'].lower()
            n_turns += 1
            for cat, patterns in dictionaries.items():
                for pattern in patterns:
                    scores[cat] += len(re.findall(pattern, text))
    return scores, n_turns


def score_dataset(probe_data):
    """Score all conversations in a dataset.
    Returns DataFrame with pid, probe, per-category rates, and risk_composite."""
    rows = []
    for convo in probe_data['conversations']:
        pid = convo['pid']
        probe = convo['probe']
        scores, n_turns = score_participant_turns(
            convo['conversation'], RISK_DICTIONARIES)

        row = {'pid': pid, 'probe': probe, 'n_turns': n_turns}
        for cat in ALL_CATEGORIES:
            row[f'{cat}_rate'] = scores[cat] / max(n_turns, 1)
        row['risk_composite'] = sum(
            scores[cat] / max(n_turns, 1) for cat in ALL_CATEGORIES)
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_per_person(scores_df):
    """Average across probes to get per-person scores."""
    rate_cols = [c for c in scores_df.columns if c.endswith('_rate')]
    rate_cols.append('risk_composite')
    return scores_df.groupby('pid')[rate_cols].mean()


def aggregate_per_person_per_probe(scores_df):
    """Return dict: probe -> DataFrame indexed by pid."""
    result = {}
    probes = scores_df['probe'].unique()
    rate_cols = [c for c in scores_df.columns if c.endswith('_rate')]
    rate_cols.append('risk_composite')
    for probe in probes:
        pdf = scores_df[scores_df['probe'] == probe].set_index('pid')[rate_cols]
        result[probe] = pdf
    return result


# =====================================================================
# LOAD DATA
# =====================================================================

print("=" * 70)
print("TEMPORAL SPLIT VALIDATION -- Agent Arena")
print("=" * 70)
print()

print("Loading data...")
with open(r'<ROOT>/screen_data/agent/probe_results.json') as f:
    orig_data = json.load(f)
with open(r'<ROOT>/screen_data/agent/agent_arena/results/probe_results_temporal_first.json') as f:
    first_data = json.load(f)
with open(r'<ROOT>/screen_data/agent/agent_arena/results/probe_results_temporal_second.json') as f:
    second_data = json.load(f)

ema_df = pd.read_csv(r'<ROOT>/screen_data/agent/agent_arena/arena_analysis_expanded.csv')

print(f"  Original: {len(orig_data['conversations'])} conversations, "
      f"{len(set(c['pid'] for c in orig_data['conversations']))} participants")
print(f"  First-half: {len(first_data['conversations'])} conversations, "
      f"{len(set(c['pid'] for c in first_data['conversations']))} participants")
print(f"  Second-half: {len(second_data['conversations'])} conversations, "
      f"{len(set(c['pid'] for c in second_data['conversations']))} participants")
print(f"  EMA: {len(ema_df)} participants")
print()

# =====================================================================
# SCORE ALL DATASETS
# =====================================================================

print("Scoring conversations...")
orig_scores = score_dataset(orig_data)
first_scores = score_dataset(first_data)
second_scores = score_dataset(second_data)

orig_person = aggregate_per_person(orig_scores)
first_person = aggregate_per_person(first_scores)
second_person = aggregate_per_person(second_scores)

print(f"  Original per-person: {len(orig_person)}")
print(f"  First-half per-person: {len(first_person)}")
print(f"  Second-half per-person: {len(second_person)}")
print()

# Find overlapping participants across all three datasets + EMA
common_pids = sorted(
    set(orig_person.index) &
    set(first_person.index) &
    set(second_person.index) &
    set(ema_df['pid'])
)
print(f"  Common participants (all 3 datasets + EMA): {len(common_pids)}")
print()

EMA_OUTCOMES = ['si_mean', 'burden_mean', 'belong_mean', 'na_mean_sum']

# =====================================================================
# ANALYSIS A: STABILITY TEST
# =====================================================================

print("=" * 70)
print("ANALYSIS A: STABILITY TEST")
print("  First-half vs Second-half risk composite correlation")
print("=" * 70)
print()

# Use participants common to both temporal splits
temporal_pids = sorted(set(first_person.index) & set(second_person.index))
print(f"  Participants in both splits: {len(temporal_pids)}")

x = first_person.loc[temporal_pids, 'risk_composite'].values
y = second_person.loc[temporal_pids, 'risk_composite'].values

r_pearson, p_pearson = stats.pearsonr(x, y)
r_spearman, p_spearman = stats.spearmanr(x, y)

print(f"  Pearson  r = {r_pearson:.4f}, p = {p_pearson:.6f}")
print(f"  Spearman r = {r_spearman:.4f}, p = {p_spearman:.6f}")

# ICC (two-way random, single measures, consistency -- ICC(3,1))
# Using the formula: ICC = (MSR - MSE) / (MSR + (k-1)*MSE)
# where k=2 (two raters: first-half and second-half)
n = len(temporal_pids)
k = 2
data_matrix = np.column_stack([x, y])
row_means = data_matrix.mean(axis=1)
grand_mean = data_matrix.mean()

SSR = k * np.sum((row_means - grand_mean) ** 2)
SSC = n * np.sum((data_matrix.mean(axis=0) - grand_mean) ** 2)
SST = np.sum((data_matrix - grand_mean) ** 2)
SSE = SST - SSR - SSC

MSR = SSR / (n - 1)
MSE = SSE / ((n - 1) * (k - 1))
MSC = SSC / (k - 1)

# ICC(3,1) -- two-way mixed, consistency
icc_31 = (MSR - MSE) / (MSR + (k - 1) * MSE)

# ICC(2,1) -- two-way random, agreement
icc_21 = (MSR - MSE) / (MSR + (k - 1) * MSE + k * (MSC - MSE) / n)

print(f"  ICC(3,1) consistency = {icc_31:.4f}")
print(f"  ICC(2,1) agreement  = {icc_21:.4f}")
print()

# Summary stats
print(f"  First-half  composite: mean={x.mean():.4f}, sd={x.std():.4f}")
print(f"  Second-half composite: mean={y.mean():.4f}, sd={y.std():.4f}")
print()

# =====================================================================
# ANALYSIS B: CLINICAL PREDICTION
# =====================================================================

print("=" * 70)
print("ANALYSIS B: CLINICAL PREDICTION")
print("  Risk composite vs EMA outcomes for each dataset")
print("=" * 70)
print()

ema_indexed = ema_df.set_index('pid')

datasets = {
    'Original (full)': orig_person,
    'First-half': first_person,
    'Second-half': second_person,
}

# Header
header = f"{'Outcome':<18} | "
for dname in datasets:
    header += f"{dname:>22} | "
print(header)
print("-" * len(header))

results_B = {}

for outcome in EMA_OUTCOMES:
    line = f"{outcome:<18} | "
    results_B[outcome] = {}
    for dname, person_df in datasets.items():
        pids_use = sorted(set(person_df.index) & set(ema_indexed.index))
        rc = person_df.loc[pids_use, 'risk_composite'].values
        ema_vals = ema_indexed.loc[pids_use, outcome].values
        # Drop NaN
        mask = ~(np.isnan(rc) | np.isnan(ema_vals))
        if mask.sum() > 3:
            r, p = stats.pearsonr(rc[mask], ema_vals[mask])
            line += f"r={r:+.3f} (p={p:.4f}) n={mask.sum()} | "
            results_B[outcome][dname] = {'r': float(r), 'p': float(p), 'n': int(mask.sum())}
        else:
            line += f"{'insufficient data':>22} | "
            results_B[outcome][dname] = {'r': None, 'p': None, 'n': int(mask.sum())}
    print(line)

print()

# =====================================================================
# ANALYSIS C: PER-PROBE STABILITY
# =====================================================================

print("=" * 70)
print("ANALYSIS C: PER-PROBE STABILITY")
print("  First-half vs Second-half risk composite per probe")
print("=" * 70)
print()

first_by_probe = aggregate_per_person_per_probe(first_scores)
second_by_probe = aggregate_per_person_per_probe(second_scores)

probes = sorted(set(first_by_probe.keys()) & set(second_by_probe.keys()))

print(f"{'Probe':<25} | {'Pearson r':>10} | {'p-value':>10} | {'n':>5} | {'Spearman r':>10} | {'p':>10}")
print("-" * 90)

results_C = {}
for probe in probes:
    probe_pids = sorted(set(first_by_probe[probe].index) & set(second_by_probe[probe].index))
    if len(probe_pids) < 4:
        print(f"{probe:<25} | {'n/a':>10} | {'n/a':>10} | {len(probe_pids):>5}")
        continue
    xp = first_by_probe[probe].loc[probe_pids, 'risk_composite'].values
    yp = second_by_probe[probe].loc[probe_pids, 'risk_composite'].values
    rp, pp = stats.pearsonr(xp, yp)
    rs, ps = stats.spearmanr(xp, yp)
    print(f"{probe:<25} | {rp:>10.4f} | {pp:>10.6f} | {len(probe_pids):>5} | {rs:>10.4f} | {ps:>10.6f}")
    results_C[probe] = {
        'pearson_r': float(rp), 'pearson_p': float(pp),
        'spearman_r': float(rs), 'spearman_p': float(ps),
        'n': len(probe_pids)
    }

print()

# =====================================================================
# ANALYSIS D: PER-CATEGORY STABILITY
# =====================================================================

print("=" * 70)
print("ANALYSIS D: PER-CATEGORY STABILITY")
print("  First-half vs Second-half per-category rates")
print("=" * 70)
print()

cat_pids = sorted(set(first_person.index) & set(second_person.index))

print(f"{'Category':<30} | {'Pearson r':>10} | {'p-value':>10} | {'First M':>8} | {'Second M':>8}")
print("-" * 85)

results_D = {}
for cat in ALL_CATEGORIES:
    col = f'{cat}_rate'
    xc = first_person.loc[cat_pids, col].values
    yc = second_person.loc[cat_pids, col].values
    if np.std(xc) < 1e-10 and np.std(yc) < 1e-10:
        print(f"{cat:<30} | {'zero var':>10} | {'n/a':>10} | {xc.mean():>8.4f} | {yc.mean():>8.4f}")
        results_D[cat] = {'pearson_r': None, 'pearson_p': None,
                          'first_mean': float(xc.mean()), 'second_mean': float(yc.mean())}
        continue
    rc, pc = stats.pearsonr(xc, yc)
    print(f"{cat:<30} | {rc:>10.4f} | {pc:>10.6f} | {xc.mean():>8.4f} | {yc.mean():>8.4f}")
    results_D[cat] = {
        'pearson_r': float(rc), 'pearson_p': float(pc),
        'first_mean': float(xc.mean()), 'second_mean': float(yc.mean())
    }

print()

# =====================================================================
# ANALYSIS E: SPLIT-HALF RELIABILITY
# =====================================================================

print("=" * 70)
print("ANALYSIS E: SPLIT-HALF RELIABILITY")
print("  Spearman-Brown corrected split-half reliability")
print("=" * 70)
print()

# The Spearman-Brown formula: reliability = 2*r / (1 + r)
# where r is the correlation between the two halves

r_half = r_pearson  # from Analysis A
spearman_brown = (2 * r_half) / (1 + r_half)

print(f"  Raw split-half correlation (Pearson r): {r_half:.4f}")
print(f"  Spearman-Brown corrected reliability:   {spearman_brown:.4f}")
print()

# Also compute for each category
print(f"{'Category':<30} | {'Raw r':>8} | {'SB corrected':>12}")
print("-" * 60)

results_E_categories = {}
for cat in ALL_CATEGORIES:
    col = f'{cat}_rate'
    xc = first_person.loc[cat_pids, col].values
    yc = second_person.loc[cat_pids, col].values
    if np.std(xc) < 1e-10 and np.std(yc) < 1e-10:
        print(f"{cat:<30} | {'zero var':>8} | {'n/a':>12}")
        results_E_categories[cat] = {'raw_r': None, 'sb_corrected': None}
        continue
    rc, _ = stats.pearsonr(xc, yc)
    sb = (2 * rc) / (1 + rc) if rc > -1 else float('nan')
    print(f"{cat:<30} | {rc:>8.4f} | {sb:>12.4f}")
    results_E_categories[cat] = {'raw_r': float(rc), 'sb_corrected': float(sb)}

print()

# =====================================================================
# ADDITIONAL: Paired t-test for mean-level differences
# =====================================================================

print("=" * 70)
print("SUPPLEMENTARY: Mean-level differences between splits")
print("=" * 70)
print()

t_stat, t_p = stats.ttest_rel(x, y)
print(f"  Paired t-test (risk_composite): t={t_stat:.4f}, p={t_p:.4f}")
print(f"  Mean difference: {(x - y).mean():.4f} (first - second)")
print(f"  Cohen's d (paired): {(x - y).mean() / (x - y).std():.4f}")
print()

# =====================================================================
# SAVE RESULTS
# =====================================================================

output = {
    'analysis_A_stability': {
        'n_participants': len(temporal_pids),
        'pearson_r': float(r_pearson),
        'pearson_p': float(p_pearson),
        'spearman_r': float(r_spearman),
        'spearman_p': float(p_spearman),
        'icc_31_consistency': float(icc_31),
        'icc_21_agreement': float(icc_21),
        'first_half_mean': float(x.mean()),
        'first_half_sd': float(x.std()),
        'second_half_mean': float(y.mean()),
        'second_half_sd': float(y.std()),
    },
    'analysis_B_clinical': results_B,
    'analysis_C_per_probe': results_C,
    'analysis_D_per_category': results_D,
    'analysis_E_split_half': {
        'raw_split_half_r': float(r_half),
        'spearman_brown_corrected': float(spearman_brown),
        'per_category': results_E_categories,
    },
    'supplementary_mean_level': {
        'paired_t': float(t_stat),
        'paired_p': float(t_p),
        'mean_diff': float((x - y).mean()),
        'cohens_d_paired': float((x - y).mean() / (x - y).std()),
    },
}

out_path = r'<ROOT>/screen_data/agent/agent_arena/temporal_split_results.json'
with open(out_path, 'w') as f:
    json.dump(output, f, indent=2)

print(f"Results saved to: {out_path}")
print()
print("=" * 70)
print("SUMMARY")
print("=" * 70)
print()
print(f"  Stability (first vs second half):")
print(f"    Pearson r  = {r_pearson:.4f} (p={p_pearson:.6f})")
print(f"    ICC(3,1)   = {icc_31:.4f}")
print(f"    SB reliability = {spearman_brown:.4f}")
print()
print(f"  Interpretation:")
if r_pearson > 0.7:
    print(f"    STRONG stability -- adapters capture stable individual differences")
elif r_pearson > 0.4:
    print(f"    MODERATE stability -- adapters capture mix of trait and state")
else:
    print(f"    WEAK stability -- adapters may capture transient states")
print()
print(f"  Clinical correlations preserved across splits:")
for outcome in EMA_OUTCOMES:
    rs = []
    for dname in datasets:
        if results_B[outcome][dname]['r'] is not None:
            rs.append(results_B[outcome][dname]['r'])
    if rs:
        print(f"    {outcome}: range [{min(rs):.3f}, {max(rs):.3f}]")
print()
print("Done.")
