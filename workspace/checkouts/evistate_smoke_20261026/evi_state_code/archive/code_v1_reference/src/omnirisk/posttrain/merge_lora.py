"""Merge the official qwen-vl-finetune SFT LoRA adapter into Qwen3-VL-4B, producing the DPO starting model.

python -m omnirisk.posttrain.merge_lora --base Qwen/Qwen3-VL-4B-Instruct --adapter outputs/sft --out outputs/sft_merged
"""

from __future__ import annotations

import argparse

import torch


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    base = AutoModelForImageTextToText.from_pretrained(a.base, dtype=torch.bfloat16)
    merged = PeftModel.from_pretrained(base, a.adapter).merge_and_unload()
    merged.save_pretrained(a.out, safe_serialization=True)
    AutoProcessor.from_pretrained(a.base).save_pretrained(a.out)
    print(f"merged {a.adapter} into {a.base} -> {a.out}")


if __name__ == "__main__":
    main()
