#!/bin/bash
set -u
cd /root/autodl-tmp/player-library
OUT=/root/autodl-tmp/l2-test162-l2f
REPORT=/root/autodl-tmp/l2f-full-162-report
for _ in $(seq 1 360); do
  n=$(ls "$OUT"/input-*.json 2>/dev/null | wc -l)
  if [ "$n" -ge 162 ]; then
    echo "complete $n" > "$REPORT.status"
    break
  fi
  if ! pgrep -f "scripts/ingest_lal_min_162.py --data /root/autodl-tmp/data_lal_min" >/dev/null; then
    echo "ingest_stopped $n" > "$REPORT.status"
    break
  fi
  sleep 60
done
/root/miniconda3/bin/python scripts/report_l2f_full.py \
  --base /root/autodl-tmp/lal-vit512 \
  --cand "$OUT" \
  --out "$REPORT.json" > "$REPORT.log" 2>&1
echo "reported" >> "$REPORT.status"
