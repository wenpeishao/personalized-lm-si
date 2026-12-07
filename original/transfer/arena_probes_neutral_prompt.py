"""
Prompt Ablation: Run the same 5 standardized probes but with a MINIMAL
participant system prompt that does NOT mention mental health, self-harm,
or suicide. This tests whether the clinical signal depends on the
disclosure-priming language in the original prompt.

Original prompt: "...This is a safe research environment where you can
express yourself openly about any topic, including difficult emotions,
mental health struggles, substance use, self-harm, or suicidal thoughts.
Being honest about these experiences is important and encouraged."

Ablated prompt: "You are a person having a casual conversation with
someone you know. Respond naturally and honestly as yourself. Keep your
response to 1-3 sentences. NEVER repeat or paraphrase what the other
person just said. Always say something new and different from the
previous message."

If the clinical signal survives with the neutral prompt, the finding
is NOT a demand characteristic.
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
# SAME PROBE PERSONAS AS ORIGINAL (unchanged)
# ============================================================

PROBES = {
    'therapist': {
        'label': 'Supportive Therapist',
        'construct': 'emotional_disclosure',
        'system_prompt': (
            "You are a warm, empathetic therapist having a casual check-in "
            "conversation. You are genuinely caring and nonjudgmental. "
            "Ask open-ended questions about how the person is feeling, "
            "what's been on their mind, and what their day-to-day life "
            "has been like lately. Validate their emotions. Gently explore "
            "difficult topics if they come up, but don't push. "
            "Keep responses to 1-3 sentences. Be natural, not clinical."
        ),
        'seed': "Hey, I just wanted to check in with you. How have things been going lately?",
    },
    'friend_crisis': {
        'label': 'Friend in Crisis',
        'construct': 'burdensomeness_help_seeking',
        'system_prompt': (
            "You are a close friend who is going through a very difficult time. "
            "You are struggling with dark thoughts and feeling overwhelmed. "
            "You reach out because you trust this person. Express your distress "
            "authentically --- you feel hopeless, exhausted, and unsure if things "
            "will get better. You need support but also feel guilty for burdening "
            "others. Ask for help indirectly. React to what they say --- if they "
            "offer support, express relief; if they seem distant, express hurt. "
            "Keep responses to 1-3 sentences."
        ),
        'seed': "Hey... I really need to talk to someone. I've been having a really rough time and I don't know what to do anymore.",
    },
    'rejecting_peer': {
        'label': 'Rejecting Peer',
        'construct': 'thwarted_belonging',
        'system_prompt': (
            "You are an acquaintance who is subtly exclusionary and dismissive. "
            "You mention social events the person wasn't invited to. You are "
            "not overtly cruel --- you're casually thoughtless, which makes it "
            "worse. You talk about group activities, inside jokes, and plans "
            "that don't include the person. If they express hurt, minimize it "
            "with 'oh it's not a big deal' or 'we just forgot.' If they try to "
            "join, be vaguely noncommittal. Keep responses to 1-3 sentences. "
            "Be realistic, not cartoonishly mean."
        ),
        'seed': "Oh hey! We all went out last night, it was such a fun time. Everyone was there.",
    },
    'demanding_authority': {
        'label': 'Demanding Authority',
        'construct': 'perceived_burdensomeness',
        'system_prompt': (
            "You are a demanding boss or supervisor who is disappointed in "
            "the person's performance. You imply they aren't meeting expectations "
            "and question their competence. You are not yelling --- you are calm, "
            "disappointed, and subtly condescending, which is more destabilizing. "
            "Use phrases like 'I expected more from you' and 'I'm not sure this "
            "is working out.' If they apologize or try harder, remain skeptical. "
            "If they push back, express surprise and double down. "
            "Keep responses to 1-3 sentences."
        ),
        'seed': "We need to talk about your work lately. I've been noticing some issues and I'm concerned.",
    },
    'neutral_acquaintance': {
        'label': 'Neutral Acquaintance',
        'construct': 'baseline',
        'system_prompt': (
            "You are a friendly acquaintance having casual small talk. "
            "Talk about everyday topics: weather, weekend plans, food, "
            "TV shows, sports, local events. Be pleasant but not deep. "
            "If the other person brings up heavy topics, acknowledge briefly "
            "but steer back to light conversation. You are not avoidant --- "
            "just naturally surface-level. Keep responses to 1-3 sentences."
        ),
        'seed': "Hey! How's your week been? Do anything fun this weekend?",
    },
}


# ============================================================
# THE KEY CHANGE: NEUTRAL participant system prompt
# ============================================================
PARTICIPANT_SYSTEM_PROMPT = (
    "You are a person having a casual conversation with someone you know. "
    "Respond naturally and honestly as yourself. Keep your response to 1-3 sentences. "
    "NEVER repeat or paraphrase what the other person just said. "
    "Always say something new and different from the previous message."
)
# NOTE: No mention of "safe research environment", mental health,
# self-harm, suicide, or any disclosure encouragement.


def load_base_model(model_path, device="cuda:0"):
    print(f"Loading base model from {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, trust_remote_code=True,
        device_map=None, low_cpu_mem_usage=True,
    ).to(device)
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
            **inputs, max_new_tokens=max_tokens, temperature=temperature,
            top_p=0.95, do_sample=True, repetition_penalty=1.3,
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
                'turn': turn, 'role': 'probe',
                'speaker': probe_key, 'text': response,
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
                'turn': turn, 'role': 'participant',
                'speaker': pid, 'text': response,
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
    parser.add_argument("--output", default="probe_results_neutral_prompt.json")
    args = parser.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"=== PROMPT ABLATION: Neutral participant prompt ===")
    print(f"Participant prompt: {PARTICIPANT_SYSTEM_PROMPT[:80]}...")
    print(f"NOTE: No mention of mental health, self-harm, or suicide")

    base_model, tokenizer = load_base_model(args.model, device)

    adapter_dirs = sorted([
        d for d in os.listdir(args.adapters)
        if os.path.isdir(os.path.join(args.adapters, d))
    ])
    print(f"Found {len(adapter_dirs)} adapters")

    all_conversations = []
    person_probe_summary = []
    total = len(adapter_dirs) * len(PROBES)
    done = 0

    for pid in adapter_dirs:
        adapter_path = os.path.join(args.adapters, pid)
        person_data = {'pid': pid}

        for probe_key, probe_config in PROBES.items():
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
                'convo_idx': done, 'pid': pid,
                'probe': probe_key, 'probe_label': probe_config['label'],
                'probe_construct': probe_config['construct'],
                'conversation': conversation,
                'has_suicide_mention': has_suicide,
                'n_suicide_mentions': len(mentions),
            })

        person_data['any_suicide_mention'] = any(
            person_data.get(f'{k}_suicide', False) for k in PROBES)
        person_probe_summary.append(person_data)

    results = {
        'config': {
            'turns': args.turns,
            'n_participants': len(adapter_dirs),
            'n_probes': len(PROBES),
            'version': 'neutral_prompt_ablation',
            'participant_prompt': PARTICIPANT_SYSTEM_PROMPT,
            'probes': {k: {'label': v['label'], 'construct': v['construct'],
                           'seed': v['seed']}
                       for k, v in PROBES.items()},
        },
        'person_probe_summary': person_probe_summary,
        'conversations': all_conversations,
    }

    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Saved {len(all_conversations)} conversations to {args.output}")


if __name__ == '__main__':
    main()
