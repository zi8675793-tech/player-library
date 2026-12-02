#!/usr/bin/env bash
# Run on the EBQwen GPU host from player-library; never run this locally.
# Usage: bash scripts/run_stage1_recall_remote.sh GAMES_ROOT MANIFEST EBQWEN_DIR [OUT]
# RAW_SCORES can override the existing E-BARD raw score fixture path.
set -euo pipefail
if [[ $# -lt 3 || $# -gt 4 ]]; then
  echo 'Usage: run_stage1_recall_remote.sh GAMES_ROOT MANIFEST EBQWEN_DIR [OUT]' >&2
  exit 2
fi
cd "$(dirname "$0")/.."
export PYTHONPATH=".:${PYTHONPATH:-}"
run_out="${4:-var/ocr-track-calibration/run-$(date -u +%Y%m%dT%H%M%SZ)}"
raw_scores="${RAW_SCORES:-var/model-adaptation/run-20261129T041632Z/ocr/raw-scores.jsonl}"
if [[ -e "$run_out" ]]; then
  echo "Refusing to overwrite existing run: $run_out" >&2
  exit 2
fi
mkdir -p "$run_out"
# All fitting uses pre-existing real calibration tracks, no L2 manifest labels.
uv run python -m app.features.ocr_track_calibration fit \
  --raw "$raw_scores" --out "$run_out/calibration" | tee "$run_out/fit.log"
# Inference receives only frozen machine input/crop paths and the fitted model.
uv run python -m app.features.ocr_track_calibration infer \
  --games-root "$1" --weights-dir "$3" --device cuda \
  --calibration "$run_out/calibration/calibration.json" \
  --out "$run_out/inference" | tee "$run_out/inference.log"
# The manifest is opened only after predictions and their hashes are frozen.
uv run python scripts/eval_l2_physical_gate.py \
  --manifest "$2" --games-root "$1" --boundary-margin 15 \
  --out "$run_out/baseline-gate" | tee "$run_out/baseline-gate.log"
uv run python scripts/eval_l2_physical_gate.py \
  --manifest "$2" --games-root "$run_out/inference/games" --boundary-margin 15 \
  --out "$run_out/gate" | tee "$run_out/gate.log"
uv run python - "$run_out" <<'PY'
import hashlib
import json
import sys
from pathlib import Path
run = Path(sys.argv[1])
frozen = json.loads((run / 'inference/frozen-hashes.json').read_text())
for rel, expected in frozen['outputs'].items():
    assert hashlib.sha256((run / 'inference' / rel).read_bytes()).hexdigest() == expected
old = json.loads((run / 'baseline-gate/gate.json').read_text())
new = json.loads((run / 'gate/gate.json').read_text())
summary = {'baseline_stage1': old['stage1_candidate_generation'],
           'new_stage1': new['stage1_candidate_generation'],
           'new_stage2': new['stage2_arbitration'],
           'positive_n': new['positive_n'], 'negative_n': new['negative_n']}
(run / 'recall-comparison.json').write_text(json.dumps(summary, indent=2))
(run / 'handoff.txt').write_text(
    'Production EBQwen raw scores + track temperature/conformal + legibility/digit gates.\n'
    'Calibration: calibration/report.json (track risk/coverage; synthetic direction only).\n'
    'Inference frozen before scoring: inference/frozen-hashes.json.\n'
    'Baseline/new stages: recall-comparison.json. Original inputs unchanged.\n'
    'No default policy change; timeline rescue candidates remain subject to SwitchArbiter.\n')
print(json.dumps(summary, ensure_ascii=False, indent=2))
PY
