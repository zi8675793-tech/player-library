#!/usr/bin/env bash
# Run ON the remote 4090D. Install the official SAMURAI fork into the selected
# Python environment beforehand; no installation, download, SSH or DB mutation.
# Example (replace paths; use a new timestamp for every run):
# SAMURAI_ROOT=/root/autodl-tmp/samurai SAMURAI_PYTHON=/path/to/gpu-env/bin/python \
# bash scripts/run_samurai_drift_remote.sh \
#   --db /path/to/frozen.sqlite3 --match-id t3-real-basketball \
#   --video-root /path/to/test/video --segments 3_6_0 11_6_0 3_8_71 \
#   --checkpoint /path/to/sam2.1_hiera_large.pt --window-frames 90 \
#   --out-dir "var/segment-trim/run-$(date -u +%Y%m%dT%H%M%SZ)"
set -euo pipefail
: "${SAMURAI_ROOT:?Set SAMURAI_ROOT to the official yangchris11/samurai checkout}"
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${SAMURAI_ROOT}/sam2:${project_root}${PYTHONPATH:+:${PYTHONPATH}}"
cd -- "${project_root}"
exec "${SAMURAI_PYTHON:-python}" -m app.features.track_drift "$@"
