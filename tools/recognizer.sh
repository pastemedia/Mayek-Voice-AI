#!/bin/bash
set -euo pipefail
mkdir -p assets build
base=https://huggingface.co/OpenVoiceOS-Model-Exports/ai4bharat-indicconformer-mni-onnx/resolve/1089298724b5e09c6df4680519ee4da5d15285a4
curl -fL --retry 3 "$base/model.int8.onnx" -o build/model.int8.onnx
python -m pip install --no-deps --target build/preprocessor onnx-asr==0.13.0
cp build/preprocessor/onnx_asr/preprocessors/data/nemo80_conv.onnx assets/features.onnx
echo "c3fc671652ebef2345611cffa0023cd534d36875e4c68a68709f41f8c3b6b52f  build/model.int8.onnx" | sha256sum -c -
python tools/portable_asr.py
sha256sum -c tools/recognizer.sha256
