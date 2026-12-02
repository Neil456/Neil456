"""Merge LoRA adapter(s) into a base model and save a standalone bf16 checkpoint (+ tokenizer) for vLLM / GRPO.

  python scripts/merge_lora.py --base Qwen/Qwen3.5-9B --revision <sha> --adapters ckpt/sft/final --out /workspace/merged_sft
  python scripts/merge_lora.py --base /workspace/merged_sft --adapters ckpt/grpo/final --out /workspace/merged_rl
With no --adapters the base is simply re-saved (used by the toolchain smoke test to check the save -> vLLM path).
"""
import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--revision", default=None)
ap.add_argument("--adapters", nargs="*", default=[])
ap.add_argument("--out", required=True)
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.base, revision=a.revision)
model = AutoModelForCausalLM.from_pretrained(a.base, revision=a.revision, dtype=torch.bfloat16)
for ad in a.adapters:
    model = PeftModel.from_pretrained(model, ad).merge_and_unload()
model.save_pretrained(a.out, safe_serialization=True, max_shard_size="5GB")
tok.save_pretrained(a.out)
print(f"[merge] saved {a.out} ({len(a.adapters)} adapter(s) merged); architectures={model.config.architectures}")
