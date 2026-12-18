# Mayek Voice AI 0.3 evaluation

**The 95% word accuracy target remains unmet.** These results measure Bengali-script transcription of recorded Manipuri read speech. Word accuracy means 100% minus word error rate. Errors include insertions, deletions and substitutions. The test strips punctuation, normalizes Unicode to NFC and collapses whitespace.

| Evaluation set | Words | Errors before → after | Word accuracy before → after | Character error rate before → after |
|---|---:|---:|---:|---:|
| Original 200 clips | 763 | 457 → 311 | 40.1% → 59.2% | 15.1% → 9.9% |
| Additional 100 clips | 373 | 237 → 112 | 36.5% → 70.0% | 15.9% → 7.3% |

These are two speakers from one corpus. Training and evaluation share speakers. Previous neural training may also overlap this corpus. Results do not establish accuracy for unseen speakers, live dictation, other scripts, dialects or noisy microphones. To assess the target, collect independent, licensed recordings from varied speakers with reference text in each script, measure the entire live pipeline on devices and report errors by speaker and recording condition.

## Training

The source is [SPRINGLab IndicTTS Manipuri](https://huggingface.co/datasets/SPRINGLab/IndicTTS_Manipuri), shards 0 and 2. Each shard contributes 250 training recordings from row groups 1 and 2 plus the first 50 rows of group 3. Group 0 is the original benchmark and the last 50 rows of group 3 per shard form the additional test. The fit excludes matching normalized evaluation transcripts and duplicate training audio. It also checks the new test audio hashes.

The 500 recordings total 31 minutes 41 seconds. The frozen local IndicConformer and feature extractor produced Mayek hypotheses under native CPU ONNX Runtime. Aligning 1,607 word pairs after script conversion produced 489 word mappings and 5,330 character context rules. The trained model operates after decoding. It cannot recover all omitted words. The original neural weights remain unchanged. The benchmark runs one clip at a time through the same script rendering functions as the app, without microphone segmentation.

## Personal learning

A separate experiment simulated confirming the 200 original reference transcripts in individual speaker profiles, then scored the 100 additional clips. Word errors remained at 112 of 373. This simulation tests text corrections without acoustic alternatives. It provides no evidence of further gains on those clips. Repeated corrections, speaker selection and undo can help with recurring phrases. Passive exposure alone has no demonstrated accuracy benefit.

## Narration

Speech spans and pauses from the training clips supplied robust duration fits and median internal pauses of 180 and 200 ms for the two speakers. Natural phrasing adjusts overall timing by at most 10% before local punctuation and user controls. It blends pitch-conditioned features near sentence endings, balances levels and fades the waveform edges. These engineering changes have no human naturalness rating yet. Compare matched samples with fluent listeners before claiming improved naturalness or voice similarity.

## Reproduction

With local assets prepared as described in README.md, install pyarrow, soundfile, scipy, onnxruntime and numpy. Set SHARD0 and SHARD2 to the respective local parquet paths. Start with a clean build directory for a different corpus or model because extraction reuses complete groups.

```sh
mkdir -p build
python tests/recognition.py "$SHARD0" "$SHARD2"
python tools/speech_pairs.py "$SHARD0" "$SHARD2" 1 2 3
node tools/fit.js
node tests/benchmark.js
node tests/learn.js
node tests/prosody.js
# After building both applications
python tests/packages.py --installer
```

The recognition test writes example WAVs for browser tests. Keep build files private. The APK uses a development certificate and the Windows binaries are unsigned. Physical device tests and rights clearance for the models, corpus and paid narration remain outstanding. Private evaluation only.

## Functional checks

Chromium on Linux completed a file import, simulated microphone dictation, timed transcript edits, speaker switching, TXT and subtitle export, saved corrections and undo. Tests for migrating earlier profiles and excluding local replay passed. The narration test generated both built-in voices, exported WAV and MP3 and processed a synthetic test profile. It does not assess real speaker similarity. Both the Android APK and portable Windows ZIP matched the staged app files byte for byte. The APK passed signature verification with the preview key.

Linux Electron loaded the packaged desktop resources, transcribed a sample and generated narration. The male-standard.wav and male.wav samples use the same Bengali text and voice with Natural phrasing off and on respectively. Both are non-silent with peaks below full scale.
