#!/bin/bash
set -u
cd /root/autodl-tmp/player-library
MAIN=/root/autodl-tmp/l2-test162-l2f
REPORT=/root/autodl-tmp/l2f-full-162-report

for _ in $(seq 1 240); do
  n=$(pgrep -f "scripts/ingest_lal_min_162.py" | wc -l)
  if [ "$n" -eq 0 ]; then
    break
  fi
  sleep 60
done
echo "shards_stopped $(date -Is)" > "$REPORT.status"

/root/miniconda3/bin/python scripts/merge_evidence_shards.py \
  --main "$MAIN" \
  --shard /root/autodl-tmp/l2-shard-0 \
  --shard /root/autodl-tmp/l2-shard-1 \
  --shard /root/autodl-tmp/l2-shard-2 \
  --match-id 20250501_LAL_MIN > /root/autodl-tmp/l2-merge.log 2>&1
echo "merged $(date -Is)" >> "$REPORT.status"

/root/miniconda3/bin/python scripts/report_l2f_full.py \
  --base /root/autodl-tmp/lal-vit512 \
  --cand "$MAIN" \
  --out "$REPORT.json" > "$REPORT.log" 2>&1
echo "reported $(date -Is)" >> "$REPORT.status"
