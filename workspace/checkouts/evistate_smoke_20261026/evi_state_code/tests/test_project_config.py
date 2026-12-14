"""Project bootstrap checks."""

from pathlib import Path


def test_required_config_groups_exist() -> None:
    """Keep the minimal experiment configuration available."""
    root = Path(__file__).parents[1]
    for relative_path in (
        "conf/data/synthetic.yaml",
        "conf/model/c2.yaml",
        "conf/model/p.yaml",
        "conf/trainer/gpu.yaml",
        "conf/encoder/qwen3_vl_4b_lora.yaml",
        "conf/data/research_7d.yaml",
        "conf/data/engineering_28d.yaml",
        "conf/data/research_28d.yaml",
        "conf/trainer/smoke_cpu.yaml",
        "conf/label/research_7d_v1.yaml",
        "conf/policy/research_7d_v1.yaml",
    ):
        assert (root / relative_path).is_file()
