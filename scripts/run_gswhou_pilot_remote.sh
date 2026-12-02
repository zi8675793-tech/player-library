#!/usr/bin/env bash
# Execute native modules from a verified, committed bundle; never patch source.
set -euo pipefail
T="$(cd "$(dirname "$0")/.." && pwd)"
R=/dev/shm/gswhou-pilot/var/run-20261202T204747Z
A=/root/autodl-tmp/runs/gswhou-pilot
DATA=/root/autodl-tmp/data/20250429_GSW_HOU
PY=/root/miniconda3/bin/python
export PYTHONDONTWRITEBYTECODE=1 EBQWEN_BATCH_LIMIT=1 PLAYER_LIBRARY_APPEARANCE_BATCH=1
unset PLAYER_LIBRARY_SEGMENT_TRIM_SCORES
cd "$T"
archive() { rsync -a "$R/" "$A/run-20261202T204747Z/"; }
failed() { printf 'failed\n' > "$R/stage.txt"; archive || true; }
trap failed ERR
printf 'waiting_for_tracking\n' > "$R/stage.txt"
for attempt in $(seq 1 180); do
    test ! -f "$DATA/track/179/video_meta.json" || break
    sleep 5
done
export PILOT_RUN="$R" PILOT_ARCHIVE="$A" PILOT_DATA="$DATA" PILOT_SOURCE="$T"
"$PY" - <<'PY'
import hashlib,json,os,subprocess,sys
from pathlib import Path
sys.path.insert(0,os.environ['PILOT_SOURCE'])
from run_py310_module import _install_py310_backports
_install_py310_backports()
from scripts.preflight_run import _aggregate_directory_sha
r,a,d,t=(Path(os.environ[k]) for k in ['PILOT_RUN','PILOT_ARCHIVE','PILOT_DATA','PILOT_SOURCE'])
selection=json.loads((a/'selection.json').read_text())
assets={k:[] for k in ['videos','tracks','video_meta','model_weights','drift_scores']}
def record(kind,path):
    if path.is_dir():digest=_aggregate_directory_sha(path)[0]
    else:
        h=hashlib.sha256()
        with path.open('rb') as f:
            for b in iter(lambda:f.read(4194304),b''):h.update(b)
        digest=h.hexdigest()
    assets[kind].append({'path':str(path),'sha256':digest})
    return digest
(r/'video-by-id').mkdir(exist_ok=True)
for item in selection['clips']:
    clip=item['clip_id'];video=d/item['name']
    assert record('videos',video)==item['sha256'],video
    folder=d/'track'/clip;meta=json.loads((folder/'video_meta.json').read_text())
    assert meta['processed_frames']==meta['frame_count']==item['frame_count'],clip
    assert all(meta[k]==item[k] for k in ['fps','width','height']),clip
    record('tracks',folder/'tracks.jsonl');record('video_meta',folder/'video_meta.json')
    link=r/'video-by-id'/(clip+'.mp4')
    if link.is_symlink():assert link.resolve()==video.resolve()
    else:link.symlink_to(video)
record('model_weights',Path('/root/autodl-tmp/player-library/models/model.pth.tar-60'))
record('model_weights',Path('/root/autodl-tmp/models/EBQwen2.5-VL-3B'))
record('drift_scores',r/'drift/drift-scores.json')
m={'source':{'commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()},
   'entry':'scripts/ingest_lal_min_162.py','assets':assets,
   'source_fingerprints':str(a/'expected-source-fingerprints.json'),
   'match_id':'20250429_GSW_HOU','clips':[x['clip_id'] for x in selection['clips']],
   'drift_usage':'auxiliary real SAMURAI boundary asset; trim environment unset'}
(r/'run.manifest.json').write_text(json.dumps(m,indent=2)+'\n')
PY
printf 'preflight\n' > "$R/stage.txt"
"$PY" run_py310_module.py scripts.preflight_run --arm gswhou-arm1-fixed \
    --manifest "$R/run.manifest.json" --run-root "$R" > "$R/preflight.log" 2>&1
archive
printf 'ingesting\n' > "$R/stage.txt"
"$PY" run_py310_module.py scripts.run_with_preflight --run-root "$R" -- \
    "$PY" "$T/run_py310_module.py" scripts.ingest_lal_min_162 \
    --arm gswhou-arm1-fixed --data "$DATA" --videos "$DATA" \
    --match-id 20250429_GSW_HOU --out "$R/evidence" --device cuda \
    --weights-path /root/autodl-tmp/player-library/models/model.pth.tar-60 \
    --ocr-weights-path /root/autodl-tmp/models/EBQwen2.5-VL-3B > "$R/ingest.log" 2>&1
archive
printf 'building_gallery\n' > "$R/stage.txt"
"$PY" run_py310_module.py scripts.eval_lal_min_162_task4 \
    --match-id 20250429_GSW_HOU --source-run "$R/evidence" --out-dir "$R/gallery" \
    --phase-a-only --adaptive-palette --allow-orphan-crops > "$R/gallery-build.log" 2>&1
"$PY" run_py310_module.py show_gallery --database "$R/gallery/player-library.sqlite3" \
    --match-id 20250429_GSW_HOU > "$R/gallery.txt"
"$PY" run_py310_module.py scripts.extract_track_crops --tracks-root "$DATA/track" \
    --video-root "$R/video-by-id" --out "$DATA/track" > "$R/upstream-crops.log" 2>&1
printf 'complete\n' > "$R/stage.txt"
archive
