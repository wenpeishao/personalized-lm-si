"""
Fine-tune a LoRA adapter for one participant on their messages.
Learns their conversational style via causal LM loss on owner_text.

Usage:
    python finetune_person.py --data data.csv --pid <PID> \
        --model <MODELS_DIR>/qwen3-4b --output ./adapters
"""

import os
import argparse
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType

os.environ['TRANSFORMERS_USE_TF'] = 'FALSE'


JUNK_PATTERNS = [
    'text is not',
    'text is cut off',
    'no response can be provided',
    'not visible in the image',
    'the image provided',
    'screenshot',
    'screenlife',
    'screen type',
    'the text "',
    'no text content',
    'cannot be determined',
    'image does not',
    'image shows',
    'not provided in',
    'illegible',
    'unreadable',
    'capture is running',
]


class MessageDataset(Dataset):
    """Simple dataset: each item is one message formatted for causal LM."""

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
            self.samples[idx],
            truncation=True,
            max_length=self.max_length,
            padding='max_length',
            return_tensors='pt',
        )
        input_ids = encoding['input_ids'].squeeze(0)
        attention_mask = encoding['attention_mask'].squeeze(0)
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100
        return {'input_ids': input_ids, 'attention_mask': attention_mask, 'labels': labels}


def filter_messages(pid_data):
    """Extract and clean owner_text, removing OCR/VL artifacts."""
    messages = pid_data['owner_text'].dropna()
    messages = messages[messages.str.strip() != '']

    # Remove OCR/VL model artifacts
    for pattern in JUNK_PATTERNS:
        messages = messages[~messages.str.contains(pattern, case=False, na=False)]

    # Remove very short messages
    messages = messages[messages.str.len() >= 5]

    # Remove exact duplicates (same message repeated from screenshot overlap)
    messages = messages.drop_duplicates()

    return messages.tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--pid", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", default="./adapters")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Load participant messages
    print(f"Loading data for {args.pid}...")
    df = pd.read_csv(args.data, low_memory=False)
    pid_data = df[df['ID'] == args.pid]
    messages = filter_messages(pid_data)
    print(f"  Messages after filtering: {len(messages)}")

    if len(messages) < 20:
        print(f"  SKIPPING {args.pid}: only {len(messages)} messages after filtering.")
        return

    # Show a few examples
    print(f"  Sample messages:")
    for msg in messages[:5]:
        print(f"    \"{msg[:80]}\"")

    # Load model and tokenizer
    print(f"Loading model from {args.model}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map=None,
        low_cpu_mem_usage=True,
    ).to(device)

    # Apply LoRA
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        lora_dropout=0.05,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Create dataset
    dataset = MessageDataset(messages, tokenizer, max_length=256)
    print(f"  Training samples: {len(dataset)}")

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    # Train
    model.train()
    for epoch in range(args.epochs):
        total_loss = 0
        n_batches = 0

        for batch in loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss

            if torch.isnan(loss):
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()

            total_loss += loss.item()
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        print(f"  Epoch {epoch+1}/{args.epochs} — loss: {avg_loss:.4f}")

    # Save adapter only
    save_path = os.path.join(args.output, args.pid)
    os.makedirs(save_path, exist_ok=True)
    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)
    print(f"  Saved adapter: {save_path}")


if __name__ == "__main__":
    main()
