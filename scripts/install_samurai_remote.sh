#!/usr/bin/env bash
# Prepared only. Run on the remote host; creates a separate checkout/environment.
# Sources: https://github.com/yangchris11/samurai
# SHA: official facebook/sam2.1-hiera-large Hugging Face LFS object digest.
set -euo pipefail
samurai_revision=76ba195984892b0d1e3db5d9c9f90bb62175680a
weight_url=https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
weight_sha=2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318
install_root="${SAMURAI_ROOT:-/root/autodl-tmp/samurai-76ba195}"
install_python="${SAMURAI_PYTHON:-/root/autodl-tmp/samurai-env/bin/python}"
if [[ "${1:-}" == --dry-run ]]; then
  printf 'clone=%s\nrevision=%s\ncheckpoint_url=%s\ncheckpoint_sha256=%s\nroot=%s\npython=%s\n' \
    https://github.com/yangchris11/samurai.git "$samurai_revision" "$weight_url" "$weight_sha" "$install_root" "$install_python"
  exit 0
fi
[[ ! -e "$install_root" ]] || { echo "Refusing existing checkout: $install_root" >&2; exit 2; }
[[ -x "$install_python" ]] || { echo "Create a separate Python >=3.10 GPU environment at $install_python first" >&2; exit 2; }
git clone --no-checkout https://github.com/yangchris11/samurai.git "$install_root"
git -C "$install_root" checkout --detach "$samurai_revision"
checkpoint="$install_root/sam2/checkpoints/sam2.1_hiera_large.pt"
mkdir -p "$(dirname "$checkpoint")"
curl --fail --location --retry 3 --output "$checkpoint.partial" "$weight_url"
printf '%s  %s\n' "$weight_sha" "$checkpoint.partial" | sha256sum --check -
mv "$checkpoint.partial" "$checkpoint"
"$install_python" -m pip install -e "$install_root/sam2"
"$install_python" - "$checkpoint" "$weight_sha" "$samurai_revision" <<'PY'
import hashlib,json,sys
from pathlib import Path
p=Path(sys.argv[1]); data={'checkpoint':str(p),'checkpoint_sha256':sys.argv[2],'samurai_commit':sys.argv[3],
 'status':'INSTALLED_NOT_INFERENCE_TESTED','rollback':'Use the original project Python; remove only this new checkout/env after stopping jobs.'}
out=p.parent/'installation.manifest.json';out.write_text(json.dumps(data,indent=2)+'\n')
out.with_suffix('.sha256').write_text(hashlib.sha256(out.read_bytes()).hexdigest()+'  '+out.name+'\n')
print(json.dumps(data,indent=2))
PY
