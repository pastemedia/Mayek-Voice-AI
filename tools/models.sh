#!/bin/bash
# Run from mayek-voice with a fresh Python 3.12 virtualenv.
set -euo pipefail
mkdir -p build/upstream assets
cd build/upstream
curl -fL --retry 3 https://github.com/AI4Bharat/Indic-TTS/releases/download/v1-checkpoints-release/mni.zip -o mni.zip
for name in checkpoint.pth config.json;do
 curl -fL --retry 3 "https://huggingface.co/myshell-ai/OpenVoiceV2/resolve/main/converter/$name" -o "$name"
done
sha256sum -c ../../tools/input.sha256
unzip -oq mni.zip
if [ ! -d OpenVoice ];then git clone https://github.com/myshell-ai/OpenVoice.git;fi
git -C OpenVoice checkout --detach 74a1d147b17a8c3092dd5430504bd83ef6c7eb23
export PYTHONPATH="$PWD/OpenVoice"
cd ../..
python tools/export.py clone build/upstream
python tools/export.py acoustic build/upstream/mni
python tools/export.py vocoder build/upstream/mni
mkdir -p build/tuning
cp assets/encode.onnx build/tuning/base.onnx
python tools/apply_voice.py build/tuning/base.onnx
