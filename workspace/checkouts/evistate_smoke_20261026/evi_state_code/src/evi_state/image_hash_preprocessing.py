"""Fixture-first byte-hash deduplication for explicit image URL inputs."""

from __future__ import annotations

import hashlib
import json
from argparse import ArgumentParser
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
from urllib.request import urlopen


def process_jsonl(input_path: Path, output_path: Path) -> dict[str, int]:
    """Hash image bytes and write the first successful row for each hash."""
    input_rows = 0
    failed_rows = 0
    seen_hashes: set[str] = set()
    output_rows: list[dict[str, object]] = []

    for line in input_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        input_rows += 1
        try:
            row = json.loads(line)
            asset_id = str(row["asset_id"])
            available_time = int(row["available_time"])
            image_url = str(row["image_url"])
            source_locator = _without_query(image_url)
            image_sha256 = _download_sha256(source_locator)
        except (KeyError, TypeError, ValueError, OSError):
            failed_rows += 1
            continue

        if image_sha256 in seen_hashes:
            continue
        seen_hashes.add(image_sha256)
        output_rows.append(
            {
                "asset_id": asset_id,
                "available_time": available_time,
                "image_sha256": image_sha256,
                "source_locator": source_locator,
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "".join(
            json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
            for row in output_rows
        ),
        encoding="utf-8",
    )
    return {
        "input_rows": input_rows,
        "unique_assets": len(output_rows),
        "failed_rows": failed_rows,
    }


def _without_query(image_url: str) -> str:
    parts = urlsplit(image_url)
    if parts.scheme not in {"file", "http", "https"}:
        raise ValueError("unsupported image URL scheme")
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


def _download_sha256(image_url: str) -> str:
    digest = hashlib.sha256()
    with urlopen(image_url, timeout=30) as response:
        for chunk in iter(lambda: response.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(arguments: list[str] | None = None) -> int:
    """Process an explicit JSONL input and print its summary."""
    parser = ArgumentParser()
    parser.add_argument("input_path", type=Path)
    parser.add_argument("output_path", type=Path)
    parsed = parser.parse_args(arguments)
    print(json.dumps(process_jsonl(parsed.input_path, parsed.output_path), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
