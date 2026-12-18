#!/bin/bash
set -eu
sha256sum -c tools/recognizer.sha256
modules=${MODULES:-node_modules}
dest=build/web
mkdir -p "$dest"
cp ui/* assets/* "$dest/"
cp "$modules"/onnxruntime-web/dist/{ort.wasm.min.js,ort-wasm-simd-threaded.mjs,ort-wasm-simd-threaded.wasm} "$dest/"
cp "$modules/lamejs/lame.min.js" "$dest/"
sed '/module.exports = FFT/d' "$modules/fft.js/lib/fft.js" > "$dest/fft.js"
cp licenses/* "$dest/"
