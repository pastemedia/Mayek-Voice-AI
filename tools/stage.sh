#!/bin/bash
set -eu
sha256sum -c tools/recognizer.sha256 tools/models.sha256
modules=${MODULES:-node_modules}
dest=build/web
mkdir -p "$dest"
# Refuse stale files in the output instead of accidentally shipping them.
mapfile -t models < <(awk '{print $2}' tools/recognizer.sha256 tools/models.sha256)
files=(ui/*.js ui/index.html ui/style.css ui/mayek.ttf licenses/*.txt "${models[@]}"
  "$modules"/onnxruntime-web/dist/{ort.wasm.min.js,ort-wasm-simd-threaded.mjs,ort-wasm-simd-threaded.wasm}
  "$modules/lamejs/lame.min.js")
python - "$dest" "${files[@]}" <<'PY'
from pathlib import Path
import sys
dest=Path(sys.argv[1])
expected={Path(f).name for f in sys.argv[2:]} | {'fft.js'}
unexpected=[p.name for p in dest.iterdir() if p.is_symlink() or not p.is_file() or p.name not in expected]
if unexpected:
    raise SystemExit(f'Use a clean staging directory. Unexpected entries in {dest} {unexpected}')
PY
cp "${files[@]}" "$dest/"
sed '/module.exports = FFT/d' "$modules/fft.js/lib/fft.js" > "$dest/fft.js"
