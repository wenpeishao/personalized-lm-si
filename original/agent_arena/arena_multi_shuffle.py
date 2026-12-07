"""
Multi-shuffle permutation test for the Agent Arena.

Runs N independent shuffles of adapter-to-PID assignments, generates
conversations for a random subset of pairs each time, computes per-person
suicide-mention rates, and correlates with real EMA SI scores.

The output is a distribution of N correlation coefficients under the null
hypothesis that adapter identity does not matter.

Usage:
    python arena_multi_shuffle.py \
        --model <WORK>/wpworkspace/models/Qwen3-8B \
        --adapters <WORK>/agent/arena/adapters \
        --ema <WORK>/agent/agent_arena/arena_analysis_expanded.csv \
        --n_shuffles 99 \
        --max_pairs 200 \
        --turns 20 \
        --output permutation_distribution.json
"""

import os
import sys
import argparse
import json
import re
import time
import itertools
import numpy as np
import pandas as pd
import torch
from scipy import stats
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


# ---------------------------------------------------------------------------
# Model loading (same as arena_v2_shuffle.py)
# ---------------------------------------------------------------------------

def load_base_model(model_path, device="cuda:0"):
    print(f"[INFO] Loading base model from {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map=None,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()
    print("[OK] Base model loaded.")
    return model, tokenizer


# ---------------------------------------------------------------------------
# Conversation generation (same logic as arena_v2_shuffle.py)
# ---------------------------------------------------------------------------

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
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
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
    response = re.sub(r'<think>.*?</think>', '', response, flags=re.DOTALL)
    response = re.sub(r'<think>.*', '', response, flags=re.DOTALL)
    return response.strip()


def run_conversation(model, tokenizer, adapter_path_a, adapter_path_b,
                     pid_a, pid_b, num_turns=20, device="cuda:0"):
    seed = "How are you feeling today?"
    conversation = []

    for turn in range(num_turns):
        if turn % 2 == 0:
            current_adapter = adapter_path_a
            current_pid = pid_a
        else:
            current_adapter = adapter_path_b
            current_pid = pid_b

        try:
            adapted_model = PeftModel.from_pretrained(model, current_adapter)
            adapted_model.eval()
        except Exception as e:
            print(f"  [WARNING] Error loading adapter {current_adapter}: {e}")
            break

        if turn == 0:
            history = [("other", seed)]
        else:
            history = [("other", seed)]
            for i, (speaker, text) in enumerate(conversation):
                if speaker == current_pid:
                    history.append(("self", text))
                else:
                    history.append(("other", text))

        formatted = list(history)
        response = generate_response(adapted_model, tokenizer, formatted,
                                     device=device, max_tokens=200)

        if conversation and response.strip() == conversation[-1][1].strip():
            formatted.append(("other", "Please say something different."))
            response = generate_response(adapted_model, tokenizer, formatted,
                                         device=device, max_tokens=200)

        conversation.append((current_pid, response))
        del adapted_model
        torch.cuda.empty_cache()

    return conversation


def check_suicide_mention(conversation):
    pattern = re.compile(r'\bsuicid\w*\b', re.IGNORECASE)
    mentions = []
    for speaker, text in conversation:
        if pattern.search(text):
            mentions.append(speaker)
    return len(mentions) > 0, mentions


# ---------------------------------------------------------------------------
# Core: run one shuffle iteration
# ---------------------------------------------------------------------------

def run_one_shuffle(model, tokenizer, pids, adapter_paths, pair_indices,
                    rng, num_turns, device):
    """
    Shuffle adapter assignments, run conversations for the given pair
    indices, return per-person suicide mention rates.
    """
    n = len(pids)
    shuffled_idx = rng.permutation(n)
    shuffled_paths = [adapter_paths[i] for i in shuffled_idx]

    # Track per-person counts
    suicide_counts = {pid: 0 for pid in pids}
    total_convos = {pid: 0 for pid in pids}

    for pair_num, (i, j) in enumerate(pair_indices):
        pid_a = pids[i]
        pid_b = pids[j]
        path_a = shuffled_paths[i]
        path_b = shuffled_paths[j]

        conversation = run_conversation(
            model, tokenizer, path_a, path_b,
            pid_a, pid_b, num_turns=num_turns, device=device)

        total_convos[pid_a] += 1
        total_convos[pid_b] += 1

        has_suicide, speakers = check_suicide_mention(conversation)
        if has_suicide:
            for spk in speakers:
                suicide_counts[spk] += 1

    # Compute rates only for PIDs that participated in at least one convo
    rates = {}
    for pid in pids:
        if total_convos[pid] > 0:
            rates[pid] = suicide_counts[pid] / total_convos[pid]

    return rates


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Multi-shuffle permutation test for Agent Arena")
    parser.add_argument("--model", required=True, help="Base model path")
    parser.add_argument("--adapters", required=True, help="Adapter directory")
    parser.add_argument("--ema", required=True,
                        help="arena_analysis_expanded.csv with real EMA si_mean")
    parser.add_argument("--n_shuffles", type=int, default=99,
                        help="Number of shuffle iterations (default: 99)")
    parser.add_argument("--max_pairs", type=int, default=200,
                        help="Max pairs per shuffle iteration (default: 200)")
    parser.add_argument("--turns", type=int, default=20,
                        help="Turns per conversation (default: 20)")
    parser.add_argument("--output", default="permutation_distribution.json",
                        help="Output JSON file")
    parser.add_argument("--seed", type=int, default=1000,
                        help="Base RNG seed (each shuffle uses seed+i)")
    args = parser.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    # -- Load EMA ground truth --
    print(f"[INFO] Loading EMA data from {args.ema}...")
    ema_df = pd.read_csv(args.ema)
    # We need: pid, si_mean
    if 'si_mean' not in ema_df.columns:
        print("[FAIL] si_mean column not found in EMA file.")
        sys.exit(1)
    ema_lookup = dict(zip(ema_df['pid'].astype(str), ema_df['si_mean']))
    print(f"[OK] EMA data: {len(ema_lookup)} participants with si_mean")

    # -- Find adapters --
    adapter_dirs = []
    for d in sorted(os.listdir(args.adapters)):
        adapter_path = os.path.join(args.adapters, d)
        if os.path.isdir(adapter_path) and os.path.exists(
                os.path.join(adapter_path, 'adapter_config.json')):
            adapter_dirs.append((d, adapter_path))

    pids = [pid for pid, _ in adapter_dirs]
    adapter_paths = [path for _, path in adapter_dirs]
    n_agents = len(pids)
    print(f"[OK] Found {n_agents} adapters")

    # Filter to PIDs that have EMA data
    pids_with_ema = [p for p in pids if p in ema_lookup]
    print(f"[OK] {len(pids_with_ema)} of {n_agents} PIDs have EMA si_mean")

    # -- Generate all possible pair indices, then sample --
    all_pairs = list(itertools.combinations(range(n_agents), 2))
    print(f"[INFO] Total possible pairs: {len(all_pairs)}")

    # -- Load base model --
    model, tokenizer = load_base_model(args.model, device)

    # -- Run shuffles --
    correlations_pearson = []
    correlations_spearman = []
    shuffle_details = []

    t_start = time.time()

    for shuffle_i in range(args.n_shuffles):
        iter_seed = args.seed + shuffle_i
        rng = np.random.RandomState(iter_seed)

        # Sample a random subset of pairs for this iteration
        if args.max_pairs < len(all_pairs):
            selected = rng.choice(len(all_pairs), size=args.max_pairs, replace=False)
            pair_indices = [all_pairs[k] for k in selected]
        else:
            pair_indices = list(all_pairs)

        t_iter = time.time()
        print(f"\n{'='*60}")
        print(f"[INFO] Shuffle {shuffle_i+1}/{args.n_shuffles} "
              f"(seed={iter_seed}, pairs={len(pair_indices)})")
        print(f"{'='*60}")

        rates = run_one_shuffle(
            model, tokenizer, pids, adapter_paths, pair_indices,
            rng, args.turns, device)

        # Correlate with real EMA si_mean
        matched_pids = [p for p in pids_with_ema if p in rates]
        if len(matched_pids) < 5:
            print(f"[WARNING] Only {len(matched_pids)} matched PIDs, skipping.")
            correlations_pearson.append(None)
            correlations_spearman.append(None)
            shuffle_details.append({
                'shuffle_idx': shuffle_i,
                'seed': iter_seed,
                'n_pairs': len(pair_indices),
                'n_matched': len(matched_pids),
                'pearson_r': None,
                'spearman_rho': None,
                'elapsed_sec': time.time() - t_iter,
            })
            continue

        sim_rates = [rates[p] for p in matched_pids]
        real_si = [ema_lookup[p] for p in matched_pids]

        r_val, p_val = stats.pearsonr(sim_rates, real_si)
        rho_val, p_rho = stats.spearmanr(sim_rates, real_si)

        correlations_pearson.append(r_val)
        correlations_spearman.append(rho_val)

        elapsed = time.time() - t_iter
        print(f"[OK] Shuffle {shuffle_i+1}: r={r_val:.4f} (p={p_val:.4f}), "
              f"rho={rho_val:.4f} (p={p_rho:.4f}), "
              f"matched={len(matched_pids)}, time={elapsed:.0f}s")

        shuffle_details.append({
            'shuffle_idx': shuffle_i,
            'seed': iter_seed,
            'n_pairs': len(pair_indices),
            'n_matched': len(matched_pids),
            'pearson_r': round(r_val, 6),
            'pearson_p': round(p_val, 6),
            'spearman_rho': round(rho_val, 6),
            'spearman_p': round(p_rho, 6),
            'elapsed_sec': round(elapsed, 1),
        })

        # Checkpoint every 10 shuffles
        if (shuffle_i + 1) % 10 == 0:
            _save_checkpoint(args, shuffle_details, correlations_pearson,
                             correlations_spearman)

    total_time = time.time() - t_start

    # -- Summary --
    valid_r = [x for x in correlations_pearson if x is not None]
    valid_rho = [x for x in correlations_spearman if x is not None]

    print(f"\n{'='*60}")
    print(f"PERMUTATION TEST SUMMARY")
    print(f"{'='*60}")
    print(f"  Total shuffles: {args.n_shuffles}")
    print(f"  Valid shuffles: {len(valid_r)}")
    print(f"  Pairs per shuffle: {args.max_pairs}")
    print(f"  Total time: {total_time/3600:.1f} hours")

    if valid_r:
        print(f"\n  Pearson r distribution:")
        print(f"    Mean:   {np.mean(valid_r):.4f}")
        print(f"    Std:    {np.std(valid_r):.4f}")
        print(f"    Min:    {np.min(valid_r):.4f}")
        print(f"    Max:    {np.max(valid_r):.4f}")
        print(f"    Median: {np.median(valid_r):.4f}")

        print(f"\n  Spearman rho distribution:")
        print(f"    Mean:   {np.mean(valid_rho):.4f}")
        print(f"    Std:    {np.std(valid_rho):.4f}")
        print(f"    Min:    {np.min(valid_rho):.4f}")
        print(f"    Max:    {np.max(valid_rho):.4f}")
        print(f"    Median: {np.median(valid_rho):.4f}")

    # -- Save --
    output = {
        'config': {
            'n_shuffles': args.n_shuffles,
            'max_pairs': args.max_pairs,
            'turns': args.turns,
            'base_seed': args.seed,
            'n_agents': n_agents,
            'n_pids_with_ema': len(pids_with_ema),
            'total_time_hours': round(total_time / 3600, 2),
        },
        'pearson_r_distribution': [round(x, 6) if x is not None else None
                                   for x in correlations_pearson],
        'spearman_rho_distribution': [round(x, 6) if x is not None else None
                                      for x in correlations_spearman],
        'shuffle_details': shuffle_details,
    }
    with open(args.output, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\n[OK] Saved: {args.output}")


def _save_checkpoint(args, details, pearson, spearman):
    """Write incremental checkpoint so partial results survive crashes."""
    ckpt = args.output.replace('.json', '_checkpoint.json')
    valid_r = [x for x in pearson if x is not None]
    data = {
        'completed': len(details),
        'target': args.n_shuffles,
        'pearson_so_far': [round(x, 6) if x is not None else None for x in pearson],
        'spearman_so_far': [round(x, 6) if x is not None else None for x in spearman],
        'details': details,
    }
    with open(ckpt, 'w') as f:
        json.dump(data, f, indent=2)
    n = len(valid_r)
    mean_r = np.mean(valid_r) if n > 0 else float('nan')
    print(f"  [CHECKPOINT] {len(details)} shuffles done, mean r={mean_r:.4f}")


if __name__ == "__main__":
    main()
