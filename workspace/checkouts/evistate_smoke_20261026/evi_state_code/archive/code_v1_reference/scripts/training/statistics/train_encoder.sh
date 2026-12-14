#!/bin/bash
# E1: behavior-statistics encoder (FT-Transformer) + linear risk probe on GPU.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
cd "${REPO}"
uv run python -m omnirisk.training.statistics.train \
    --samples "${SAMPLES:?set SAMPLES to the ProbeSample file from build_samples}" \
    --out "${OUT:-outputs/statistics/encoder.pt}" \
    --device "${DEVICE:-cuda}" "$@"
