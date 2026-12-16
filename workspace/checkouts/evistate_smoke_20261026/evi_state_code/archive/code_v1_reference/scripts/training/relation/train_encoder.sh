#!/bin/bash
# E1: relation-observation encoder + linear risk probe on GPU.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
cd "${REPO}"
uv run python -m omnirisk.training.relation.train \
    --samples "${SAMPLES:?set SAMPLES to the ProbeSample file from build_samples}" \
    --out "${OUT:-outputs/relation/encoder.pt}" \
    --device "${DEVICE:-cuda}" "$@"
