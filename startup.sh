#!/bin/bash
# Set up a fresh GPU instance (CUDA 12.x base image, root) for Wan2.1-1.3B VideoPhy-2 inversion.
# Run from the repo root:  bash startup.sh
# Env switches: SKIP_APT=1 (no apt), SKIP_WEIGHTS=1 (no Wan download), SKIP_GPU=1 (no CUDA check),
#               DATA=<dir> (video/index root, default $REPO/data/videophy2).
set -euo pipefail
REPO=$(cd "$(dirname "$0")" && pwd)
DATA=${DATA:-$REPO/data/videophy2}
VDP_URL=https://github.com/ParsaEsmati/videodiffusionphysics.git
VDP_COMMIT=3acbcb78b14436ed2654da8eb9f575c112adb71f   # MIT, used unmodified
WAN_REPO=Wan-AI/Wan2.1-T2V-1.3B-Diffusers
WAN_REVISION=0fad780a534b6463e45facd96134c9f345acfa5b
log() { echo "[startup $(date +%T)] $*"; }

if [ "${SKIP_APT:-0}" != 1 ]; then
  log "apt packages"
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  apt-get install -y -qq git curl ca-certificates ffmpeg libgl1 libglib2.0-0 tmux > /dev/null
fi

if ! command -v uv > /dev/null; then
  log "install uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH=$HOME/.local/bin:$PATH
fi

log "uv env (locked)"
cd "$REPO"
uv sync --frozen --python 3.10

log "upstream videodiffusionphysics @ $VDP_COMMIT"
if [ ! -d "$REPO/videodiffusionphysics/.git" ]; then
  git clone -q "$VDP_URL" "$REPO/videodiffusionphysics"
fi
git -C "$REPO/videodiffusionphysics" checkout -q "$VDP_COMMIT"
test "$(git -C "$REPO/videodiffusionphysics" rev-parse HEAD)" = "$VDP_COMMIT"

log "import check"
uv run --frozen python -c "
import sys; sys.path.insert(0, '$REPO/videodiffusionphysics')
import inference, torch, diffusers, transformers, cv2
print('imports ok: torch', torch.__version__, 'diffusers', diffusers.__version__, 'transformers', transformers.__version__)"

if [ "${SKIP_WEIGHTS:-0}" != 1 ]; then
  log "Wan weights $WAN_REPO@$WAN_REVISION"
  uv run --frozen python -c "
from huggingface_hub import snapshot_download
print(snapshot_download('$WAN_REPO', revision='$WAN_REVISION'))"
fi

log "VideoPhy-2 index -> $DATA"
mkdir -p "$DATA"
uv run --frozen python scripts/videophy2_data.py index --root "$DATA"

if [ "${SKIP_GPU:-0}" != 1 ]; then
  log "GPU check"
  uv run --frozen python -c "import torch; n = torch.cuda.device_count(); print('cuda devices', n, [torch.cuda.get_device_name(i) for i in range(n)]); assert n > 0"
fi
log "startup done"
