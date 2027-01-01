#!/usr/bin/env bash
# bash setup.sh PROJECT     makes PROJECT/studio, installs its tools, and fetches the painter's models (15 GB) in the background.
# Safe to run again: it only does what is missing, and says how far the models are. Linux or macOS; needs 20 GB of disk and
# huggingface.co *.hf.co *.pytorch.org pypi.org files.pythonhosted.org. NO_PAINTER=1 leaves the models out (the sample film and everything but new paintings still work).
set -euo pipefail
SKILL="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; P="${1:?usage: bash setup.sh PROJECT}"; C="$HOME/.cache/anime-painter"; V="${ANIME_VENV:-$C/venv}"; PY="$V/bin/python"
say() { printf '%s  %s\n' "$(date +%T)" "$*"; }
font() { local f; for f in /usr/share/sounds/sf[23]/*.sf[23] /usr/share/soundfonts/*.sf[23] "$C"/*.sf[23]; do [ -e "$f" ] && return 0; done; return 1; }
P="${P%/}"; [ "$(basename "$P")" != studio ] || P="$(dirname "$P")"  # the studio itself was named
mkdir -p "$C" "$P"; P="$(cd "$P" && pwd)"
if [ ! -e "$P/studio" ]; then cp -r "$SKILL/assets/studio" "$P/studio"; rm -rf "$P/studio/__pycache__" "$P/studio/work"; chmod -R u+w "$P/studio"; chmod +x "$P/studio/py"; say "studio copied to $P/studio"; fi

need=(); command -v ffmpeg >/dev/null || need+=(ffmpeg); command -v fluidsynth >/dev/null || need+=(fluidsynth); font || need+=(musescore-general-soundfont)
if [ ${#need[@]} -gt 0 ]; then
  say "installing ${need[*]}"; SUDO=""; [ "$(id -u)" = 0 ] || SUDO="sudo -n"
  if command -v apt-get >/dev/null; then ($SUDO apt-get install -y --no-install-recommends "${need[@]}" || { $SUDO apt-get update && $SUDO apt-get install -y --no-install-recommends "${need[@]}"; }) >"$C/apt.log" 2>&1 || say "apt failed, see $C/apt.log"
  elif command -v brew >/dev/null; then brew install ffmpeg fluid-synth >"$C/apt.log" 2>&1 || say "brew failed, see $C/apt.log"; fi
  font || curl -fsSL -o "$C/MuseScore_General.sf3" https://ftp.osuosl.org/pub/musescore/soundfont/MuseScore_General/MuseScore_General.sf3 || say "no soundfont: put any .sf2 or .sf3 into $C"
fi
if command -v apt-get >/dev/null && ! fc-list 2>/dev/null | grep -qi wenkai; then  # a brush hand for Chinese lettering. Without it only title() in Chinese fails
  SUDO=""; [ "$(id -u)" = 0 ] || SUDO="sudo -n"; $SUDO apt-get install -y --no-install-recommends fontconfig fonts-lxgw-wenkai >>"$C/apt.log" 2>&1 || say "no fonts-lxgw-wenkai here: for Chinese lettering give title() a font file"
fi

if ! "$PY" -c "import cv2, numba, scipy, skimage, soundfile, diffusers, transformers, gguf, torch" 2>/dev/null; then
  say "python packages"; if command -v uv >/dev/null; then uv venv -q --allow-existing --python ">=3.11,<3.14" "$V"; pip() { uv pip install -q --python "$PY" "$@"; }; else python3 -m venv "$V"; pip() { "$PY" -m pip install -q "$@"; }; fi
  if [ "$(uname)" = Linux ] && ! command -v nvidia-smi >/dev/null; then pip torch torchvision --index-url https://download.pytorch.org/whl/cpu; else pip torch torchvision; fi
  pip -r "$P/studio/requirements.txt" || { say "the tested versions do not fit this Python, taking the newest"; pip $(sed 's/==.*//' "$P/studio/requirements.txt"); }
fi

fetch() {                                              # the picture model, its reader of words, and their small settings files
  "$V/bin/hf" download unsloth/Z-Image-Turbo-GGUF z-image-turbo-Q8_0.gguf --local-dir "$C/zimage-q8" && "$V/bin/hf" download Comfy-Org/z_image_turbo split_files/vae/ae.safetensors --local-dir "$C/zimage" &&
  "$V/bin/hf" download black-forest-labs/FLUX.2-klein-4B --include "text_encoder/*" --include "tokenizer/*" --local-dir "$C/qwen3-4b" &&
  "$V/bin/hf" download Tongyi-MAI/Z-Image-Turbo --include "*.json" && touch "$C/painter.ok"
}
if [ -z "${NO_PAINTER:-}" ] && [ ! -e "$C/painter.ok" ]; then
  if [ -e "$C/models.pid" ] && kill -0 "$(cat "$C/models.pid")" 2>/dev/null; then say "models: $(du -shcL "$C/zimage-q8" "$C/zimage/split_files/vae" "$C/qwen3-4b" 2>/dev/null | awk 'END {print $1}') so far, of 15G"
  else free=$(df -Pk "$C" | awk 'NR==2 {print int($4 / 1e6)}'); [ "$free" -ge 18 ] || say "only $free GB free, the models need 15 and some room to work"
    export -f fetch; export V C; nohup bash -c fetch >"$C/models.log" 2>&1 & echo $! >"$C/models.pid"; sleep 4; if kill -0 "$(cat "$C/models.pid")" 2>/dev/null; then say "models: fetching in the background, log in $C/models.log"; elif [ ! -e "$C/painter.ok" ]; then say "models: STOPPED, no new paintings without them (too many anonymous downloads from this address? set HF_TOKEN and run this again): $(tail -c 300 "$C/models.log")"; fi; fi
fi

cd "$P/studio"; [ -e work/look/sheet_snail.png ] || { say "first drawing, this compiles the renderer"; "$PY" film.py sheet snail; }
[ ! -e "$C/painter.ok" ] || say "models: here"
say "ready: cd $P/studio && ./py film.py list"
