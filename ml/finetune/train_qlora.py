#!/usr/bin/env python
"""4-bit QLoRA fine-tuning for a 6 GB GPU (Qwen2.5-3B-Instruct by default).
Memory plan: NF4 weights (~2 GB) + LoRA r=16 + gradient checkpointing + batch 1 + 8-bit paged AdamW + max_len 1024.
If you still hit OOM: --max-len 768, --r 8, or close other GPU apps."""
import argparse
import json
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments

ROOT = Path(__file__).resolve().parents[2]


class SFT(Dataset):
    def __init__(self, path, tok, max_len):
        self.items, dropped = [], 0
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            m = json.loads(line)["messages"]
            prompt = tok.apply_chat_template(m[:-1], tokenize=False, add_generation_prompt=True)
            full = prompt + m[-1]["content"] + "<|im_end|>\n"
            p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
            ids = tok(full, add_special_tokens=False)["input_ids"]
            if len(ids) > max_len:
                dropped += 1
                continue
            self.items.append((ids, [-100] * len(p_ids) + ids[len(p_ids):]))
        print(f"{path}: kept {len(self.items)}, dropped {dropped} longer than {max_len} tokens")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return {"input_ids": self.items[i][0], "labels": self.items[i][1]}


def collate(batch, pad):
    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.tensor([b["input_ids"] + [pad] * (n - len(b["input_ids"])) for b in batch])
    lab = torch.tensor([b["labels"] + [-100] * (n - len(b["labels"])) for b in batch])
    return {"input_ids": ids, "labels": lab, "attention_mask": (ids != pad).long() | (lab != -100).long()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--train", default=str(ROOT / "data/processed/sft_train.jsonl"))
    ap.add_argument("--dev", default=str(ROOT / "data/processed/sft_dev.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "ml/finetune/adapter"))
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--r", type=int, default=16)
    a = ap.parse_args()
    assert torch.cuda.is_available(), "CUDA GPU required"
    bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float16
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.pad_token = tok.pad_token or tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(a.model, quantization_config=bnb, device_map={"": 0}, torch_dtype=dtype)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.05, task_type="CAUSAL_LM",
                           target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()
    train, dev = SFT(a.train, tok, a.max_len), SFT(a.dev, tok, a.max_len)
    args = TrainingArguments(
        output_dir=a.out, per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=a.grad_accum, num_train_epochs=a.epochs, max_steps=a.max_steps,
        learning_rate=a.lr, lr_scheduler_type="cosine", warmup_ratio=0.03, bf16=bf16, fp16=not bf16,
        optim="paged_adamw_8bit", gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=10, eval_strategy="steps", eval_steps=100, save_steps=100, save_total_limit=2,
        report_to="none", remove_unused_columns=False)
    Trainer(model=model, args=args, train_dataset=train, eval_dataset=dev, data_collator=lambda b: collate(b, tok.pad_token_id)).train()
    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    print("LoRA adapter saved to", a.out, "| peak VRAM GB:", round(torch.cuda.max_memory_allocated() / 1e9, 2))


if __name__ == "__main__":
    main()
