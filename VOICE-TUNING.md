# Mayek Voice AI 0.4.0 training and speed report

## Training decision

The updated encoder fits separate per-speaker FastPitch duration and pitch projection heads for **both** the female and male base voices (1,028 parameter adjustments total: 257 weights/bias per head × 2 heads × 2 speakers). It was trained on **16,021** local IndicTTS Manipuri recordings across all three shards (8,011 female, 8,010 male) plus **1,808** clean, high-confidence narration phrases (1,234 female, 574 male) extracted from `Manipuri Mahabharat Audio` Volumes 20, 23, 32, 33, and 34 and `MIGI YUM THUGAIBI Manipuri Wari Macha` via `tools/drive_features.py` (local IndicConformer ASR + SNR/alignment filtering), strictly excluding any transcript or audio hash appearing in the held-out selection or audit sets. The recognition network, decoder and HiFi-GAN vocoder stayed frozen. This is an offline build-time fine-tune. The app bundles the resulting encoder and never uploads audio.

The training code extracts a voiced span and a pitch contour from each recording. It fits regularized Huber-reweighted residual weights to hidden features from the pretrained encoder, selecting regularization strength and extra-audio weighting on the held-out selection set per speaker and head. Duration supervision uses the total span. Pitch supervision compares six smoothed windows per utterance. Coarse time alignment and per-speaker normalization are approximations.

Two sets of recordings were excluded from fitting (identical to the 0.4.0 split). The first guided regularization and weighting selection. The second audited the final result. Both contain the same speakers as training and may overlap the original pretrained model’s corpus.

| Mean absolute duration error before Studio controls | Female base → tuned | Male base → tuned |
|---|---:|---:|
| Selection, 50 clips per speaker | 301.1 → 224.8 ms | 280.6 → 234.6 ms |
| Audit, 100 clips per speaker | 325.7 → 251.1 ms | 278.3 → 237.4 ms |

On the held-out 200-clip audit set, the female pitch estimation proxy improved from **13.06 to 11.18 Hz** (−14.4%) and the male pitch proxy improved from **6.63 to 5.73 Hz** (−13.6%). Both female and male projection heads are enabled in `assets/encode.onnx`. These are calibrated model prediction errors, not direct measurements of generated audio.

After the actual Studio duration controls at normal speed, the mean absolute difference between predicted length and reference speech span fell from **310.3 to 258.5 ms** on the 100 female audit clips and from **288.8 to 266.8 ms** on the 100 male audit clips. All 200 shipped encoder outputs matched the per-speaker projection updates in an independent numerical check (`tests/voice-heads.py`).

The pitch slider shifts the normalized predictor output in the same direction for both voices. One encoder pass accepts a token-level pitch curve including sentence-ending intonation, internal comma continuation lifts, and subtle declarative declination. No listener panel has rated naturalness yet, and this update does not establish any increase in transcription accuracy.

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
