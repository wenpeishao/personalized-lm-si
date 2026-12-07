# -*- coding: utf-8 -*-
# Risk-language dictionary definitions and scoring functions.
# This module is imported (exec'd) by the analysis scripts in this directory;
# it defines score_dataset() and aggregate_per_person(). The dictionaries
# themselves are reproduced in full in Appendix C.7 of the technical appendix.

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

validated_DICTIONARIES = {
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
RISK_DICTIONARIES.update(validated_DICTIONARIES)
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
