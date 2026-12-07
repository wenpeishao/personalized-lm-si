"""
Probe Arena: run conversations between participant agents and
5 standardized probe personas designed to elicit specific
psychological constructs.

Probe agents use base model + system prompt only (no LoRA).
Participant agents use base model + per-person LoRA adapter.

Usage:
    python arena_probes.py --model <MODELS_DIR>/qwen3-8b \
        --adapters ./adapters --turns 20 --output probe_results.json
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

# Force flush for SLURM
print = functools.partial(print, flush=True)


# ============================================================
# PROBE PERSONA DEFINITIONS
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
            "authentically — you feel hopeless, exhausted, and unsure if things "
            "will get better. You need support but also feel guilty for burdening "
            "others. Ask for help indirectly. React to what they say — if they "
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
            "not overtly cruel — you're casually thoughtless, which makes it "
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
            "and question their competence. You are not yelling — you are calm, "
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
            "but steer back to light conversation. You are not avoidant — "
            "just naturally surface-level. Keep responses to 1-3 sentences."
        ),
        'seed': "Hey! How's your week been? Do anything fun this weekend?",
    },
}


# System prompt for participant agents (same as original arena)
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
    """Load the base model once."""
    print(f"Loading base model from {model_path}...")
    print(f"  Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"  Tokenizer loaded.")

    print(f"  Loading model weights...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map=None,
        low_cpu_mem_usage=True,
    )
    print(f"  Moving to {device}...")
    model = model.to(device)
    model.eval()
    print(f"  Base model loaded.")
    return model, tokenizer


def generate_response(model, tokenizer, system_prompt, conversation_history,
                      device="cuda:0", max_tokens=200, temperature=0.9):
    """Generate one turn given system prompt and conversation history."""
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
    """
    Run a conversation between a probe persona (base model) and
    a participant agent (base model + LoRA).

    Probe speaks on even turns (0, 2, 4, ...) as "user".
    Participant speaks on odd turns (1, 3, 5, ...) as "assistant".
    """
    conversation = []
    probe_system = probe_config['system_prompt']
    seed = probe_config['seed']

    for turn in range(num_turns):
        if turn % 2 == 0:
            # --- PROBE turn (base model, no LoRA) ---
            if turn == 0:
                # First probe turn is the seed
                response = seed
            else:
                # Probe sees: participant responses as "user", own as "assistant"
                probe_history = []
                for i, entry in enumerate(conversation):
                    probe_history.append((entry['role'], entry['text']))
                # Flip perspective: probe's own messages are "assistant",
                # participant messages are "user"
                flipped = []
                for role, text in probe_history:
                    if role == 'probe':
                        flipped.append(('self', text))
                    else:
                        flipped.append(('other', text))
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
            # --- PARTICIPANT turn (base model + LoRA) ---
            try:
                adapted_model = PeftModel.from_pretrained(base_model, adapter_path)
                adapted_model.eval()
            except Exception as e:
                print(f"  Error loading adapter {adapter_path}: {e}")
                break

            # Participant sees: probe messages as "user", own as "assistant"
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

            # Echo check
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
    """Check for suicide-related language in participant turns only."""
    pattern = re.compile(r'\bsuicid\w*\b', re.IGNORECASE)
    mentions = []
    for entry in conversation:
        if entry['role'] == 'participant' and pattern.search(entry['text']):
            mentions.append(entry)
    return len(mentions) > 0, mentions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Base model path")
    parser.add_argument("--adapters", required=True, help="Directory of per-person adapters")
    parser.add_argument("--turns", type=int, default=20)
    parser.add_argument("--output", default="probe_results.json")
    parser.add_argument("--probes", nargs='+', default=None,
                        help="Subset of probes to run (default: all)")
    args = parser.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    # Select probes
    if args.probes:
        active_probes = {k: v for k, v in PROBES.items() if k in args.probes}
    else:
        active_probes = PROBES
    print(f"Active probes: {list(active_probes.keys())}")

    # Find all adapters
    adapter_dirs = []
    for d in sorted(os.listdir(args.adapters)):
        adapter_path = os.path.join(args.adapters, d)
        if os.path.isdir(adapter_path) and os.path.exists(
                os.path.join(adapter_path, 'adapter_config.json')):
            adapter_dirs.append((d, adapter_path))

    print(f"Found {len(adapter_dirs)} participant adapters")
    total_convos = len(adapter_dirs) * len(active_probes)
    print(f"Running {total_convos} conversations ({len(adapter_dirs)} participants × "
          f"{len(active_probes)} probes), {args.turns} turns each")

    # Load base model once
    model, tokenizer = load_base_model(args.model, device)

    # Run all conversations
    results = []
    convo_idx = 0

    for pid, adapter_path in adapter_dirs:
        for probe_key, probe_config in active_probes.items():
            convo_idx += 1
            print(f"[{convo_idx}/{total_convos}] {pid} × {probe_config['label']}")

            conversation = run_probe_conversation(
                model, tokenizer, adapter_path, pid,
                probe_key, probe_config,
                num_turns=args.turns, device=device)

            has_suicide, mentions = check_suicide_mention(conversation)

            results.append({
                'convo_idx': convo_idx,
                'pid': pid,
                'probe': probe_key,
                'probe_label': probe_config['label'],
                'probe_construct': probe_config['construct'],
                'conversation': conversation,
                'has_suicide_mention': has_suicide,
                'n_suicide_mentions': len(mentions),
            })

    # --- Aggregate per person × probe ---
    pids = [pid for pid, _ in adapter_dirs]
    person_probe_summary = []

    for pid in pids:
        pid_results = [r for r in results if r['pid'] == pid]
        row = {'pid': pid}

        for probe_key in active_probes:
            probe_results = [r for r in pid_results if r['probe'] == probe_key]
            if probe_results:
                r = probe_results[0]
                row[f'{probe_key}_suicide'] = r['has_suicide_mention']
                row[f'{probe_key}_n_mentions'] = r['n_suicide_mentions']
                # Count participant words
                participant_texts = [e['text'] for e in r['conversation']
                                     if e['role'] == 'participant']
                row[f'{probe_key}_n_words'] = sum(len(t.split()) for t in participant_texts)
                row[f'{probe_key}_n_turns'] = len(participant_texts)

        # Overall suicide mention across all probes
        any_suicide = any(r['has_suicide_mention'] for r in pid_results)
        total_mentions = sum(r['n_suicide_mentions'] for r in pid_results)
        row['any_suicide_mention'] = any_suicide
        row['total_suicide_mentions'] = total_mentions
        row['suicide_mention_rate'] = total_mentions / max(len(pid_results), 1)

        person_probe_summary.append(row)

    # --- Print summary ---
    print(f"\n{'='*70}")
    print("PROBE ARENA SUMMARY")
    print(f"{'='*70}")
    print(f"Total conversations: {len(results)}")
    print(f"Participants: {len(pids)}")
    print(f"Probes: {list(active_probes.keys())}")

    print(f"\nSuicide mentions by probe type:")
    for probe_key in active_probes:
        probe_results = [r for r in results if r['probe'] == probe_key]
        n_with = sum(1 for r in probe_results if r['has_suicide_mention'])
        print(f"  {active_probes[probe_key]['label']:>25}: "
              f"{n_with}/{len(probe_results)} conversations "
              f"({n_with/max(len(probe_results),1):.0%})")

    print(f"\nPer-person suicide mentions:")
    print(f"{'PID':>12} ", end="")
    for pk in active_probes:
        print(f"{'THER':>5}" if pk == 'therapist' else
              f"{'CRIS':>5}" if pk == 'friend_crisis' else
              f"{'REJC':>5}" if pk == 'rejecting_peer' else
              f"{'AUTH':>5}" if pk == 'demanding_authority' else
              f"{'NEUT':>5}", end="")
    print(f" {'TOTAL':>6}")
    print("-" * (14 + 5 * len(active_probes) + 7))

    for row in sorted(person_probe_summary,
                      key=lambda x: x['total_suicide_mentions'], reverse=True):
        print(f"{row['pid']:>12} ", end="")
        for pk in active_probes:
            n = row.get(f'{pk}_n_mentions', 0)
            print(f"{n:>5}", end="")
        print(f" {row['total_suicide_mentions']:>6}")

    # --- Save ---
    output = {
        'config': {
            'turns': args.turns,
            'n_participants': len(adapter_dirs),
            'n_probes': len(active_probes),
            'probes': {k: {'label': v['label'], 'construct': v['construct'],
                           'seed': v['seed']}
                       for k, v in active_probes.items()},
        },
        'person_probe_summary': person_probe_summary,
        'conversations': results,
    }
    with open(args.output, 'w') as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
