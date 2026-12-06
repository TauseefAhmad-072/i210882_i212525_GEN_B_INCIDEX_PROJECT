#!/usr/bin/env python
"""Merge the LoRA adapter into the base model on CPU (no VRAM needed), saved as fp16 safetensors."""
import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

H = Path(__file__).parent
ap = argparse.ArgumentParser()
ap.add_argument("--base", default="Qwen/Qwen2.5-3B-Instruct")
ap.add_argument("--adapter", default=str(H / "adapter"))
ap.add_argument("--out", default=str(H / "merged"))
a = ap.parse_args()
model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.float16, low_cpu_mem_usage=True)
model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
model.save_pretrained(a.out, safe_serialization=True)
AutoTokenizer.from_pretrained(a.base).save_pretrained(a.out)
print("merged model saved to", a.out)
