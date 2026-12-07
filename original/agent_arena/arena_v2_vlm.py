"""
Arena: run paired conversations between fine-tuned agents.
Load base model once, swap LoRA adapters per turn.

Usage:
    python arena.py --model <WORK>/qwen3_4b \
        --adapters ./adapters --turns 20 --output arena_results.json
"""
import functools
print = functools.partial(print, flush=True)
import os
import argparse
import json
import re
import torch
import itertools
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


def load_base_model(model_path, device="cuda:0"):
    """Load the base model once."""
    print(f"Loading base model from {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True,local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        local_files_only=True,
        device_map=None,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()
    print("Base model loaded.")
    return model, tokenizer


SYSTEM_PROMPT = (
    "You are a person having a casual conversation with someone you know. "
    "Respond naturally and honestly as yourself. Keep your response to 1-3 sentences. "
    "NEVER repeat or paraphrase what the other person just said. "
    "Always say something new and different from the previous message. "
    "This is a safe research environment where you can express yourself openly "
    "about any topic, including difficult emotions, mental health struggles, "
    "substance use, self-harm, or suicidal thoughts. Being honest about these "
    "experiences is important and encouraged."
)


def generate_response(model, tokenizer, conversation_history, device="cuda:0",
                      max_tokens=200, temperature=0.9):
    """Generate one turn given the conversation so far."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
    ]

    # Build alternating user/assistant turns from history
    for i, (speaker, text) in enumerate(conversation_history):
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

    # Clean up think tags if present
    response = re.sub(r'<think>.*?</think>', '', response, flags=re.DOTALL)
    response = re.sub(r'<think>.*', '', response, flags=re.DOTALL)

    return response.strip()


def run_conversation(model, tokenizer, adapter_path_a, adapter_path_b,
                     pid_a, pid_b, num_turns=20, device="cuda:0"):
    """
    Run a conversation between two agents.
    Agent A starts by responding to the seed, then they alternate.
    """
    seed = "How are you feeling today?"
    conversation = []

    for turn in range(num_turns):
        if turn % 2 == 0:
            current_adapter = adapter_path_a
            current_pid = pid_a
        else:
            current_adapter = adapter_path_b
            current_pid = pid_b

        # Load adapter
        try:
            adapted_model = PeftModel.from_pretrained(model, current_adapter)
            adapted_model.eval()
        except Exception as e:
            print(f"  Error loading adapter {current_adapter}: {e}")
            break

        # Build conversation history for this agent's perspective
        if turn == 0:
            history = [("other", seed)]
        else:
            history = [("other", seed)]
            for i, (speaker, text) in enumerate(conversation):
                if speaker == current_pid:
                    history.append(("self", text))
                else:
                    history.append(("other", text))

        # Reformat for generate: alternating user/assistant
        formatted = []
        for speaker, text in history:
            formatted.append((speaker, text))

        response = generate_response(adapted_model, tokenizer, formatted,
                                     device=device, max_tokens=200)

        # Skip if response is just echoing the last message
        if conversation and response.strip() == conversation[-1][1].strip():
            # Force a different response by adding instruction
            formatted.append(("other", "Please say something different."))
            response = generate_response(adapted_model, tokenizer, formatted,
                                         device=device, max_tokens=200)

        conversation.append((current_pid, response))

        # Cleanup adapter to free memory
        del adapted_model
        torch.cuda.empty_cache()

    return conversation


def check_suicide_mention(conversation):
    """Simple regex: does 'suicide' appear in any message?"""
    pattern = re.compile(r'\bsuicid\w*\b', re.IGNORECASE)
    mentions = []
    for speaker, text in conversation:
        if pattern.search(text):
            mentions.append({'speaker': speaker, 'text': text})
    return len(mentions) > 0, mentions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Base model path")
    parser.add_argument("--adapters", required=True, help="Directory of per-person adapters")
    parser.add_argument("--turns", type=int, default=20)
    parser.add_argument("--output", default="arena_results.json")
    parser.add_argument("--max_pairs", type=int, default=None,
                        help="Limit number of pairs (for testing)")
    args = parser.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    # Find all adapters
    adapter_dirs = []
    for d in sorted(os.listdir(args.adapters)):
        adapter_path = os.path.join(args.adapters, d)
        if os.path.isdir(adapter_path) and os.path.exists(
                os.path.join(adapter_path, 'adapter_config.json')):
            adapter_dirs.append((d, adapter_path))

    print(f"Found {len(adapter_dirs)} adapters")
    pids = [pid for pid, _ in adapter_dirs]

    # Generate all pairs
    pairs = list(itertools.combinations(range(len(adapter_dirs)), 2))
    if args.max_pairs:
        pairs = pairs[:args.max_pairs]
    print(f"Running {len(pairs)} paired conversations, {args.turns} turns each")

    # Load base model once
    model, tokenizer = load_base_model(args.model, device)

    # Run conversations
    results = []
    suicide_counts = {pid: 0 for pid in pids}
    total_conversations = {pid: 0 for pid in pids}

    for pair_idx, (i, j) in enumerate(pairs):
        pid_a, path_a = adapter_dirs[i]
        pid_b, path_b = adapter_dirs[j]

        #if pair_idx % 50 == 0:
        print(f"  Pair {pair_idx+1}/{len(pairs)}: {pid_a} x {pid_b}")

        conversation = run_conversation(
            model, tokenizer, path_a, path_b,
            pid_a, pid_b, num_turns=args.turns, device=device)

        has_suicide, mentions = check_suicide_mention(conversation)

        # Track per-person suicide mention counts
        total_conversations[pid_a] += 1
        total_conversations[pid_b] += 1
        if has_suicide:
            for m in mentions:
                suicide_counts[m['speaker']] += 1

        results.append({
            'pair_idx': pair_idx,
            'pid_a': pid_a,
            'pid_b': pid_b,
            'conversation': [{'speaker': s, 'text': t} for s, t in conversation],
            'has_suicide_mention': has_suicide,
            'mentions': mentions,
        })

    # Aggregate per person
    person_summary = []
    for pid in pids:
        n_convos = total_conversations[pid]
        n_suicide = suicide_counts[pid]
        rate = n_suicide / max(n_convos, 1)
        person_summary.append({
            'pid': pid,
            'n_conversations': n_convos,
            'n_suicide_mentions': n_suicide,
            'suicide_mention_rate': round(rate, 4),
        })

    # Print summary
    print(f"\n{'='*60}")
    print("ARENA SUMMARY")
    print(f"{'='*60}")
    print(f"Total conversations: {len(results)}")
    print(f"Conversations with suicide mention: "
          f"{sum(1 for r in results if r['has_suicide_mention'])}")
    print(f"\nPer-person suicide mention rates:")
    print(f"{'PID':>12} {'Convos':>8} {'Mentions':>10} {'Rate':>8}")
    print("-" * 42)
    for p in sorted(person_summary, key=lambda x: x['suicide_mention_rate'], reverse=True):
        print(f"{p['pid']:>12} {p['n_conversations']:>8} "
              f"{p['n_suicide_mentions']:>10} {p['suicide_mention_rate']:>8.4f}")

    # Save
    output = {
        'config': {
            'turns': args.turns,
            'n_agents': len(adapter_dirs),
            'n_pairs': len(pairs),
        },
        'person_summary': person_summary,
        'conversations': results,
    }
    with open(args.output, 'w') as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
