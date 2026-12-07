"""
Temporal Split Validation: Train LoRA adapters on FIRST HALF of each
participant's messages chronologically, then run probes to see if
the learned style is stable (not transient state).

If first-half adapters produce similar clinical correlations as
full adapters, the LoRA captures stable traits.

Usage:
    python finetune_temporal_split.py --data data.csv \
        --model <WORK>/wpworkspace/models/Qwen3-8B \
        --output ./adapters_temporal --split first
"""

import os
import argparse
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType
import functools

print = functools.partial(print, flush=True)


JUNK_PATTERNS = [
    'text is not', 'text is cut off', 'no response can be provided',
    'not visible in the image', 'the image provided', 'screenshot',
    'screenlife', 'screen type', 'the text "', 'no text content',
    'cannot be determined', 'image does not', 'image shows',
    'not provided in', 'illegible', 'unreadable', 'capture is running',
]


class MessageDataset(Dataset):
    def __init__(self, messages, tokenizer, max_length=256):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = []
        for msg in messages:
            msg = str(msg).strip()
            if len(msg) < 5:
                continue
            formatted = tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": "You are a person having a conversation. Respond naturally as yourself."},
                    {"role": "user", "content": "How are you?"},
                    {"role": "assistant", "content": msg},
                ],
                tokenize=False,
            )
            self.samples.append(formatted)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.samples[idx], truncation=True, max_length=self.max_length,
            padding='max_length', return_tensors='pt',
        )
        input_ids = encoding['input_ids'].squeeze(0)
        attention_mask = encoding['attention_mask'].squeeze(0)
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100
        return {'input_ids': input_ids, 'attention_mask': attention_mask, 'labels': labels}


def filter_messages(pid_data):
    messages = pid_data['owner_text'].dropna()
    messages = messages[messages.str.strip() != '']
    for pattern in JUNK_PATTERNS:
        messages = messages[~messages.str.contains(pattern, case=False, na=False)]
    messages = messages[messages.str.len() >= 5]
    messages = messages.drop_duplicates()
    return messages


def train_adapter(messages, model, tokenizer, save_path, device, epochs=3, batch_size=4, lr=5e-5):
    """Train a LoRA adapter on a list of messages."""
    lora_config = LoraConfig(
        r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
        bias="none", task_type=TaskType.CAUSAL_LM, lora_dropout=0.05,
    )
    peft_model = get_peft_model(model, lora_config)

    dataset = MessageDataset(messages, tokenizer, max_length=256)
    if len(dataset) < 10:
        print(f"    Only {len(dataset)} samples, skipping")
        del peft_model
        return False

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    optimizer = torch.optim.AdamW(peft_model.parameters(), lr=lr, weight_decay=0.01)

    peft_model.train()
    for epoch in range(epochs):
        total_loss = 0
        n_batches = 0
        for batch in loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            outputs = peft_model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            if torch.isnan(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(peft_model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()
            total_loss += loss.item()
            n_batches += 1
        avg_loss = total_loss / max(n_batches, 1)
        print(f"    Epoch {epoch+1}/{epochs} loss={avg_loss:.4f}")

    os.makedirs(save_path, exist_ok=True)
    peft_model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)
    print(f"    Saved: {save_path}")

    # Clean up PEFT model but keep base model
    del peft_model, optimizer
    torch.cuda.empty_cache()
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", default="./adapters_temporal")
    parser.add_argument("--split", choices=['first', 'second', 'both'], default='both')
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--min_messages", type=int, default=50)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print(f"Loading data...")
    df = pd.read_csv(args.data, low_memory=False)

    # Get eligible PIDs (same as original)
    pids = df['ID'].unique()
    eligible = []
    for pid in pids:
        pid_data = df[df['ID'] == pid]
        msgs = filter_messages(pid_data)
        if len(msgs) >= args.min_messages:
            eligible.append(pid)
    print(f"Eligible PIDs: {len(eligible)}")

    # Load base model ONCE
    print(f"Loading model from {args.model}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, trust_remote_code=True,
        device_map=None, low_cpu_mem_usage=True,
    ).to(device)

    results = {'split_info': {}, 'trained': [], 'skipped': []}

    for i, pid in enumerate(sorted(eligible)):
        print(f"[{i+1}/{len(eligible)}] {pid}")
        pid_data = df[df['ID'] == pid]
        msgs = filter_messages(pid_data)
        msg_list = msgs.tolist()  # preserves chronological order from CSV
        n = len(msg_list)
        mid = n // 2

        results['split_info'][pid] = {
            'total_messages': n,
            'first_half': mid,
            'second_half': n - mid,
        }

        splits_to_train = []
        if args.split in ('first', 'both'):
            splits_to_train.append(('first_half', msg_list[:mid]))
        if args.split in ('second', 'both'):
            splits_to_train.append(('second_half', msg_list[mid:]))

        for split_name, split_msgs in splits_to_train:
            print(f"  {split_name}: {len(split_msgs)} messages")
            save_path = os.path.join(args.output, split_name, pid)
            ok = train_adapter(split_msgs, base_model, tokenizer, save_path,
                               device, args.epochs, args.batch_size, args.lr)
            if ok:
                results['trained'].append(f"{pid}/{split_name}")
            else:
                results['skipped'].append(f"{pid}/{split_name}")

    # Save summary
    summary_path = os.path.join(args.output, 'temporal_split_summary.json')
    import json
    with open(summary_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nDone. Trained: {len(results['trained'])}, Skipped: {len(results['skipped'])}")
    print(f"Summary: {summary_path}")


if __name__ == '__main__':
    main()
