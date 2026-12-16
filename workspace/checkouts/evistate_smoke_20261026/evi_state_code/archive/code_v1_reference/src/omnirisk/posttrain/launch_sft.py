"""Run the official qwen-vl-finetune trainer with OmniRisk datasets registered at runtime.

Launched by torchrun (see scripts/posttrain/sft_lora_qwen3vl_4b.sh). All CLI flags are
passed through unchanged to the official HfArgumentParser.

Env:
  QWEN_VL_FINETUNE_DIR     path to Qwen3-VL/qwen-vl-finetune (official checkout)
  OMNIRISK_QWEN_DATASETS   JSON file: {name: {"annotation_path": ..., "data_path": ...}}
  ATTN_IMPL                attention implementation, default flash_attention_2
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def main() -> None:
    root = Path(os.environ["QWEN_VL_FINETUNE_DIR"]).resolve()
    # train_qwen.py does `from trainer import ...`, which needs its own directory on sys.path.
    sys.path[:0] = [str(root), str(root / "qwenvl" / "train")]

    import qwenvl.data as qwen_data

    registry = json.loads(Path(os.environ["OMNIRISK_QWEN_DATASETS"]).read_text())
    clash = set(registry) & set(qwen_data.data_dict)
    if clash:
        raise ValueError(f"dataset names already registered upstream: {sorted(clash)}")
    qwen_data.data_dict.update(registry)

    from qwenvl.train.train_qwen import train

    train(attn_implementation=os.environ.get("ATTN_IMPL", "flash_attention_2"))


if __name__ == "__main__":
    main()
