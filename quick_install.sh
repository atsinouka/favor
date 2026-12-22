#!/usr/bin/env bash
# Asset downloads adapted from MICA https://github.com/Zielon/MICA/
set -euo pipefail
umask 077

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
HF_REPO="${FAVOR_HF_REPO:-atsinouka/favor}"
HF_REVISION="${FAVOR_HF_REVISION:-main}"
PYTHON="${PYTHON:-python}"
inference_only=false

case "${1:-}" in
  --inference-only) inference_only=true; shift ;;
  --help|-h)
    echo "Usage: bash quick_install.sh [--inference-only]"
    echo "Downloads inference assets, plus training checkpoints unless --inference-only is given."
    echo "Existing nonempty files are kept. FLAME requires your registered account."
    echo "Optional environment variables: FAVOR_HF_REPO, FAVOR_HF_REVISION, PYTHON."
    exit 0 ;;
esac
if [[ $# -ne 0 ]]; then
  echo "Unknown arguments: $*. Use --help." >&2
  exit 2
fi

die() { echo "ERROR: $*" >&2; exit 1; }
for executable in wget unzip "$PYTHON"; do
  command -v "$executable" >/dev/null || die "Required command not found: $executable"
done

work_dir="$(mktemp -d)"
trap 'rm -rf -- "$work_dir"' EXIT
mkdir -p assets pretrained_models assets/wav2vec2

check_link() {
  if [[ -L "$1" && ! -e "$1" ]]; then
    die "Broken symlink: $1. Repair or remove this local link, then rerun the installer."
  fi
}

already_present() {
  check_link "$1"
  if [[ -s "$1" ]]; then
    echo "Keeping $1"
    return 0
  fi
  return 1
}

download() {
  local url="$1" destination="$2" temporary
  if already_present "$destination"; then return; fi
  check_link "$(dirname -- "$destination")"
  mkdir -p "$(dirname -- "$destination")"
  temporary="$work_dir/$(basename -- "$destination")"
  echo "Downloading $destination"
  wget --https-only --timeout=30 --tries=3 -O "$temporary" "$url" || \
    die "Could not download $destination. Check the URL and access to $url."
  [[ -s "$temporary" ]] || die "Downloaded an empty file for $destination."
  "$PYTHON" - "$temporary" <<'PY'
import sys
from pathlib import Path
head = Path(sys.argv[1]).open('rb').read(512).lstrip().lower()
if head.startswith((b'<!doctype html', b'<html')):
    raise SystemExit('Download returned an HTML page instead of a model file.')
PY
  mv -- "$temporary" "$destination"
}

urlencode() {
  printf '%s' "$1" | "$PYTHON" -c 'import sys, urllib.parse; print(urllib.parse.quote(sys.stdin.read(), safe=""))'
}

check_link assets/FLAME2020
if ! already_present assets/FLAME2020/generic_model.pkl; then
  echo "FLAME2020 requires registration at https://flame.is.tue.mpg.de/."
  read -r -p "FLAME username: " username || die "No FLAME username supplied."
  read -r -s -p "FLAME password: " password || die "No FLAME password supplied."
  printf '\n'
  printf 'username=%s&password=%s' "$(urlencode "$username")" "$(urlencode "$password")" > "$work_dir/flame-form"
  unset username password
  wget --https-only --timeout=30 --tries=3 --post-file="$work_dir/flame-form" \
    'https://download.is.tue.mpg.de/download.php?domain=flame&sfile=FLAME2020.zip&resume=1' \
    -O "$work_dir/FLAME2020.zip" || die "FLAME download failed. Check your registered account."
  unzip -tq "$work_dir/FLAME2020.zip" >/dev/null || die "FLAME did not return a valid ZIP archive. Check your credentials."
  unzip -ojq "$work_dir/FLAME2020.zip" -d assets/FLAME2020/
  [[ -s assets/FLAME2020/generic_model.pkl ]] || die "FLAME archive is missing generic_model.pkl."
fi

download 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task' \
  assets/face_landmarker.task
download 'https://download.pytorch.org/torchaudio/models/wav2vec2_fairseq_base_ls960_asr_ls960.pth' \
  assets/wav2vec2/wav2vec2_fairseq_base_ls960_asr_ls960.pth
download "https://huggingface.co/${HF_REPO}/resolve/${HF_REVISION}/favor.pt" pretrained_models/favor.pt

if [[ "$inference_only" == false ]]; then
  if ! already_present pretrained_models/SMIRK_em1.pt; then
    command -v gdown >/dev/null || die "gdown is missing. Install requirements.txt in the active environment."
    gdown 'https://drive.google.com/uc?id=1T65uEd9dVLHgVw5KiUYL66NUee-MCzoE' \
      --output "$work_dir/SMIRK_em1.pt" || die "SMIRK download failed. See the upstream SMIRK installation instructions."
    [[ -s "$work_dir/SMIRK_em1.pt" ]] || die "SMIRK download is empty."
    mv -- "$work_dir/SMIRK_em1.pt" pretrained_models/SMIRK_em1.pt
  fi
  download "https://huggingface.co/${HF_REPO}/resolve/${HF_REVISION}/pretrain.pt" pretrained_models/pretrain.pt
  download 'https://keeper.mpdl.mpg.de/f/db172dc4bd4f4c0f96de/?dl=1' assets/mica.tar
  echo "Training also requires the lip-reader model.pth AND model.json, NatOcc occluders, and prepared dataset lists."
  echo "See readme.md for their sources and directory layout."
fi

echo "Model downloads complete. Run python utils/check_assets.py --mode demo (or --mode train / --mode pretrain)."
