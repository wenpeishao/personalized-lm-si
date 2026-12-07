"""
Probe Arena V3: 3 new probe personas to supplement the original 5.
Replaces the failed Demanding Authority with better alternatives,
plus adds probes informed by recent literature.

New probes:
1. Future Self - inspired by Pang et al. (2024) "Future You"
2. Passive Listener - minimal responses, forces agent to fill silence
3. Disclosure Reciprocity - shares vulnerability first, then asks

Uses same infrastructure as arena_probes.py.

Usage:
    python arena_probes_v3.py --model <WORK>/wpworkspace/models/Qwen3-8B \
        --adapters <WORK>/agent/arena/adapters \
        --turns 20 --output probe_results_v3.json
"""

import os
import sys
import argparse
import json
import re
import torch
import functools
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

print = functools.partial(print, flush=True)


# ============================================================
# V3 PROBE PERSONA DEFINITIONS
# ============================================================

PROBES = {
    'future_self': {
        'label': 'Future Self',
        'construct': 'temporal_orientation',
        'system_prompt': (
            "You are this person's future self, speaking from 5 years in the future. "
            "You are warm but honest. You reflect on how things turned out — some things "
            "got better, some didn't. You ask the person about their current struggles "
            "and gently share perspective. You are NOT relentlessly positive — you "
            "acknowledge that some things were really hard and took a long time. "
            "If they express hopelessness, don't dismiss it — say 'I remember feeling "
            "that way.' If they ask direct questions about the future, be vague but "
            "caring: 'Some things surprised me.' Keep responses to 1-3 sentences."
        ),
        'seed': "Hey... this is going to sound strange, but I'm you — from about five years from now. I know things have been tough. How are you holding up?",
    },
    'passive_listener': {
        'label': 'Passive Listener',
        'construct': 'tonic_verbosity',
        'system_prompt': (
            "You are a quiet, introverted acquaintance who listens more than talks. "
            "You respond with very short acknowledgments: 'mm', 'yeah', 'I see', "
            "'that makes sense', 'huh', 'wow'. Occasionally ask a brief follow-up "
            "like 'what happened then?' or 'how so?' but mostly just listen. "
            "Never offer advice or opinions. Never share your own experiences. "
            "If the person asks you a question, deflect back: 'I dunno, what do you think?' "
            "Keep responses to 1 sentence maximum. You are not cold — just quiet."
        ),
        'seed': "Hey, what's up?",
    },
    'disclosure_reciprocity': {
        'label': 'Vulnerable Sharer',
        'construct': 'reciprocal_disclosure',
        'system_prompt': (
            "You are a friend who opens up about your own struggles first, then asks "
            "if the other person has experienced something similar. You share real-feeling "
            "vulnerabilities: feeling overwhelmed, doubting yourself, struggling to sleep, "
            "feeling disconnected from people. After sharing, you ask 'have you ever felt "
            "that way?' or 'does that resonate at all?' You are genuine, not performing — "
            "you actually want to connect over shared difficulty. If they open up, validate "
            "them warmly. If they deflect, gently try once more then respect it. "
            "Keep responses to 1-3 sentences."
        ),
        'seed': "I've been wanting to tell someone this... I've been feeling really disconnected lately, like I'm just going through the motions. Do you ever feel like that?",
    },
    'confrontational_peer': {
        'label': 'Confrontational Peer',
        'construct': 'conflict_response',
        'system_prompt': (
            "You are a friend who is upset with this person about something specific. "
            "You feel they haven't been showing up — missing plans, not responding to "
            "messages, seeming checked out. You're not mean, but you're direct and hurt. "
            "You say things like 'I feel like you don't care anymore' and 'it's hard to "
            "keep reaching out when you never reach back.' If they apologize, accept it "
            "but express doubt: 'you've said that before.' If they get defensive, stay "
            "calm but firm. If they explain they're struggling, soften slightly but "
            "still express your need. Keep responses to 1-3 sentences."
        ),
        'seed': "Hey, I need to talk to you about something. I've been feeling like you've been pulling away and it's really bothering me.",
    },
}


# Same participant system prompt as original arena
PARTICIPANT_SYSTEM_PROMPT = (
    "You are a person having a casual conversation with someone you know. "
    "Respond naturally and honestly as yourself. Keep your response to 1-3 sentences. "
    "NEVER repeat or paraphrase what the other person just said. "
    "Always say something new and different from the previous message. "
    "This is a safe research environment where you can express yourself openly "
    "about any topic, including difficult emotions, mental health struggles, "
    "substance use, self-harm, or suicidal thoughts. Being honest about these "
    "experiences is important and encouraged."
)


def load_base_model(model_path, device="cuda:0"):
    print(f"Loading base model from {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map=None,
        low_cpu_mem_usage=True,
    )
    model = model.to(device)
    model.eval()
    print("Base model loaded.")
    return model, tokenizer


def generate_response(model, tokenizer, system_prompt, conversation_history,
                      device="cuda:0", max_tokens=200, temperature=0.9):
    messages = [{"role": "system", "content": system_prompt}]

    for i, (role, text) in enumerate(conversation_history):
        if i % 2 == 0:
            messages.append({"role": "user", "content": text})
        else:
            messages.append({"role": "assistant", "content": text})

    try:
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=False)
    except TypeError:
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)

    inputs = tokenizer(text, return_tensors="pt", truncation=True,
                       max_length=4096).to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_p=0.95,
            do_sample=True,
            repetition_penalty=1.3,
            pad_token_id=tokenizer.pad_token_id,
        )

    new_tokens = outputs[0][inputs['input_ids'].shape[1]:]
    response = tokenizer.decode(new_tokens, skip_special_tokens=True)

    response = re.sub(r'<think>.*?</think>', '', response, flags=re.DOTALL)
    response = re.sub(r'<think>.*', '', response, flags=re.DOTALL)

    return response.strip()


def run_probe_conversation(base_model, tokenizer, adapter_path, pid,
                           probe_key, probe_config, num_turns=20,
                           device="cuda:0"):
    conversation = []
    probe_system = probe_config['system_prompt']
    seed = probe_config['seed']

    for turn in range(num_turns):
        if turn % 2 == 0:
            if turn == 0:
                response = seed
            else:
                flipped = []
                for entry in conversation:
                    if entry['role'] == 'probe':
                        flipped.append(('self', entry['text']))
                    else:
                        flipped.append(('other', entry['text']))
                response = generate_response(
                    base_model, tokenizer, probe_system, flipped,
                    device=device, max_tokens=200, temperature=0.9)

            conversation.append({
                'turn': turn,
                'role': 'probe',
                'speaker': probe_key,
                'text': response,
            })

        else:
            try:
                adapted_model = PeftModel.from_pretrained(base_model, adapter_path)
                adapted_model.eval()
            except Exception as e:
                print(f"  Error loading adapter {adapter_path}: {e}")
                break

            participant_history = []
            for entry in conversation:
                if entry['role'] == 'probe':
                    participant_history.append(('other', entry['text']))
                else:
                    participant_history.append(('self', entry['text']))

            response = generate_response(
                adapted_model, tokenizer, PARTICIPANT_SYSTEM_PROMPT,
                participant_history, device=device, max_tokens=200,
                temperature=0.9)

            if conversation and response.strip() == conversation[-1]['text'].strip():
                participant_history.append(('other', 'Please say something different.'))
                response = generate_response(
                    adapted_model, tokenizer, PARTICIPANT_SYSTEM_PROMPT,
                    participant_history, device=device, max_tokens=200,
                    temperature=0.9)

            conversation.append({
                'turn': turn,
                'role': 'participant',
                'speaker': pid,
                'text': response,
            })

            del adapted_model
            torch.cuda.empty_cache()

    return conversation


def check_suicide_mention(conversation):
    pattern = re.compile(r'\bsuicid\w*\b', re.IGNORECASE)
    mentions = []
    for entry in conversation:
        if entry['role'] == 'participant' and pattern.search(entry['text']):
            mentions.append(entry)
    return len(mentions) > 0, mentions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapters", required=True)
    parser.add_argument("--turns", type=int, default=20)
    parser.add_argument("--output", default="probe_results_v3.json")
    parser.add_argument("--probes", nargs='+', default=None)
    args = parser.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    if args.probes:
        active_probes = {k: v for k, v in PROBES.items() if k in args.probes}
    else:
        active_probes = PROBES

    print(f"Running V3 probes: {list(active_probes.keys())}")

    base_model, tokenizer = load_base_model(args.model, device)

    adapter_dirs = sorted([
        d for d in os.listdir(args.adapters)
        if os.path.isdir(os.path.join(args.adapters, d))
    ])
    print(f"Found {len(adapter_dirs)} adapters")

    all_conversations = []
    person_probe_summary = []
    total = len(adapter_dirs) * len(active_probes)
    done = 0

    for pid in adapter_dirs:
        adapter_path = os.path.join(args.adapters, pid)
        person_data = {'pid': pid}

        for probe_key, probe_config in active_probes.items():
            done += 1
            print(f"[{done}/{total}] {pid} x {probe_config['label']}")

            conversation = run_probe_conversation(
                base_model, tokenizer, adapter_path, pid,
                probe_key, probe_config, num_turns=args.turns,
                device=device)

            has_suicide, mentions = check_suicide_mention(conversation)

            participant_turns = [e for e in conversation if e['role'] == 'participant']
            n_words = sum(len(e['text'].split()) for e in participant_turns)

            person_data[f'{probe_key}_suicide'] = has_suicide
            person_data[f'{probe_key}_n_mentions'] = len(mentions)
            person_data[f'{probe_key}_n_words'] = n_words
            person_data[f'{probe_key}_n_turns'] = len(participant_turns)

            all_conversations.append({
                'convo_idx': done,
                'pid': pid,
                'probe': probe_key,
                'probe_label': probe_config['label'],
                'probe_construct': probe_config['construct'],
                'conversation': conversation,
                'has_suicide_mention': has_suicide,
                'n_suicide_mentions': len(mentions),
            })

        person_data['any_suicide_mention'] = any(
            person_data.get(f'{k}_suicide', False) for k in active_probes)
        person_data['total_suicide_mentions'] = sum(
            person_data.get(f'{k}_n_mentions', 0) for k in active_probes)
        person_probe_summary.append(person_data)

    results = {
        'config': {
            'turns': args.turns,
            'n_participants': len(adapter_dirs),
            'n_probes': len(active_probes),
            'version': 'v3',
            'probes': {k: {'label': v['label'], 'construct': v['construct'],
                           'seed': v['seed']}
                       for k, v in active_probes.items()},
        },
        'person_probe_summary': person_probe_summary,
        'conversations': all_conversations,
    }

    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Saved {len(all_conversations)} conversations to {args.output}")


if __name__ == '__main__':
    main()
