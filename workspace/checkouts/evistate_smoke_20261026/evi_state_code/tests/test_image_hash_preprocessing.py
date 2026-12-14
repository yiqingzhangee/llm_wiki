from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from evi_state.image_hash_preprocessing import main, process_jsonl


def test_process_jsonl_deduplicates_identical_downloaded_bytes(
    tmp_path: Path,
) -> None:
    image_bytes = b"same-image-bytes"
    source = tmp_path / "source.img"
    source.write_bytes(image_bytes)
    input_path = tmp_path / "input.jsonl"
    input_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "asset_id": "first",
                        "available_time": 100,
                        "image_url": f"{source.as_uri()}?signature=one",
                    }
                ),
                json.dumps(
                    {
                        "asset_id": "second",
                        "available_time": 101,
                        "image_url": f"{source.as_uri()}?signature=two",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    output_path = tmp_path / "output.jsonl"

    summary = process_jsonl(input_path, output_path)

    assert summary == {"input_rows": 2, "unique_assets": 1, "failed_rows": 0}
    assert [json.loads(line) for line in output_path.read_text().splitlines()] == [
        {
            "asset_id": "first",
            "available_time": 100,
            "image_sha256": hashlib.sha256(image_bytes).hexdigest(),
            "source_locator": source.as_uri(),
        }
    ]


def test_main_writes_a_summary_for_a_single_local_asset(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = tmp_path / "source.img"
    source.write_bytes(b"one-image")
    input_path = tmp_path / "input.jsonl"
    input_path.write_text(
        json.dumps(
            {
                "asset_id": "single",
                "available_time": 100,
                "image_url": source.as_uri(),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    output_path = tmp_path / "output.jsonl"

    assert main([str(input_path), str(output_path)]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "failed_rows": 0,
        "input_rows": 1,
        "unique_assets": 1,
    }
