# Mayek Voice AI 0.4.0 training and speed report

## Training decision

The 0.4.0 encoder updates FastPitch’s final duration and pitch predictions for the female base voice. A shared set of 514 parameter adjustments was trained on the same 500 local IndicTTS Manipuri recordings used for 0.3. The recognition network, decoder and HiFi-GAN vocoder stayed frozen. This is an offline build-time fine-tune. The app bundles the resulting encoder and never uploads audio.

The training code extracts a voiced span and a pitch contour from each recording. It fits regularized residual weights to hidden features from the pretrained encoder. Duration supervision uses the total span. Pitch supervision compares six smoothed windows per utterance, with 2,943 usable windows in the training set. Coarse time alignment and per-speaker normalization are approximations.

Two sets of recordings were excluded from fitting. The first guided selection of the voice to update. The second checked the result. Both contain the same speakers as training and may overlap the original pretrained model’s corpus.

| Mean absolute duration error before Studio controls | Female base → candidate | Male base → candidate |
|---|---:|---:|
| Selection, 50 clips per speaker | 301 → 273 ms | 281 → 293 ms |
| Check, 100 clips per speaker | 326 → 295 ms | 278 → 306 ms |

The female pitch estimation proxy improved slightly on the second set, from 13.48 to 13.41 Hz. The male proxy moved from 6.13 to 6.15 Hz. Both male candidate updates were disabled. These are calibrated model prediction errors, not direct measurements of generated audio.

After the actual Studio duration controls at normal speed, the mean absolute difference between predicted length and reference speech span fell from **310 to 293 ms** on the 100 female clips. On the 100 male clips it stayed at **289 ms**. All 200 shipped encoder outputs matched the selected projection updates in an independent numerical check.

The pitch slider now shifts the normalized predictor output in the same direction for both voices. One encoder pass accepts a token-level pitch curve. The prior implementation ran a second encoder pass for punctuated lines. Sentence endings use small hand-set offsets. The training sentences were statements. No listener panel has rated naturalness, and this update does not establish any increase in transcription accuracy.

## Performance

One sequential Linux Chromium run per build used the same two Bengali-script inputs and default female voice. The updated run used shared-memory isolation. Measurements include the Studio generation action, playback preparation and the audio hash check. The baseline and candidate were run at different times on a shared CPU. These measurements are illustrative.

| Operation | 0.3.1 | 0.4.0 |
|---|---:|---:|
| First sentence with model load | 20.83 s | 10.09 s |
| Different sentence with loaded models | 14.16 s | 4.99 s |
| Immediate repeat of second sentence | 10.96 s | 0.23 s |

The last row is a memory cache hit. The new and repeated waveforms for that sentence matched byte for byte within the new build. A fresh 1.72-second utterance still took about 5 seconds. The app limits cached built-in audio to 8 MiB and 96 entries and excludes cloned output. The cache remains in the speech worker until eviction or termination. It does not persist across application restarts.

## Reproduce locally

Follow README.md to export the original encoder and apply the checked-in projection updates. Use the specified upstream checkpoint and exporter. The update script checks the original encoder digest before modifying the graph. Do not apply it to an already tuned encoder. To reproduce the fit, install scipy, numpy, soundfile, pyarrow, onnx and onnxruntime. Use a clean build/tuning directory with the original encoder saved as base.onnx and local copies of SPRINGLab/IndicTTS_Manipuri shards 0 and 2.

```sh
python tools/voice_features.py "$SHARD0" "$SHARD2"
python tools/voice_features.py "$SHARD0" "$SHARD2" --audit
python tools/tune_voice.py
python tools/tune_voice.py --audit
python tools/apply_voice.py build/tuning/base.onnx
python tests/voice-heads.py
node tests/voice-timing.js
node tests/voice-cache.js
```

Training features are local build files. Different numerical libraries can alter the fitted weights. Review results and regenerate the model digest in tools/models.sha256 for intentional changes. To measure the app, stage the web assets, run `python tests/isolated.py 8797` and then `node tests/speed.js 8797`. Baseline tests used Python’s plain loopback server.

Chromium passed narration, MP3/WAV export, synthetic profile conversion, recording import, simulated live dictation and transcript editing. A fresh Linux Electron profile transcribed and generated audio. Automated attachment to an existing profile stalled twice. A direct Electron launch with that profile reached the ready state and populated the voices. The full existing-profile automation remains unverified. Validate physical Android and Windows installations, low-memory behavior, microphone access and listener preferences before deployment. The preview remains for private evaluation pending rights clearance.
