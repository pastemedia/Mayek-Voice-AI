# Mayek Voice 0.5.0

See [voice tuning and performance](VOICE-TUNING.md) for the 0.5.0 GPU neural fine-tuning results (FastPitch + HiFi-GAN TTS and 115M IndicConformer ASR), measurements, and reproduction instructions.

See [evaluation](EVALUATION.md) for the updated Manipuri speech recognition benchmarks (up to 95.7% Meitei Mayek word accuracy and 82.3% Bengali word accuracy on held-out sets) and [the 0.3.1 audit](AUDIT.md) for performance measurements, privacy fixes, regression checks and remaining limitations.

Offline Manipuri transcription, personalized narration and experimental voice conversion for Android and Windows. This standalone app reuses the converter from pastemedia/Manipuri-AI at 3f5539a. It leaves the Mayek translator unchanged.

See [the user guide](GUIDE.md) for recording, transcript export and learning controls. See [evaluation](EVALUATION.md) for accuracy and limitations.

## Installation and first recording

- Android 8 or newer requires a current Android System WebView with WebAssembly SIMD, workers, Web Crypto and IndexedDB. Install the APK from a trusted copy. The preview uses a development signature. The only declared permission is microphone access, requested for recording.
- On Windows 10/11 x64 run the unsigned per-user installer, or extract the complete portable ZIP and open MayekVoice.exe. The portable build stores profiles in the current Windows user account. The Windows packages have no Authenticode signature.
- Open Voice Studio, choose **Try a sample**, select a voice and press **Generate speech**. Listen with the audio player or export WAV or MP3. Import UTF-8 TXT documents. Text is read as Manipuri, including phonetic Latin. English translation is outside this app.
- Expand **Pronunciation & dictionary** to inspect Bengali-script model input. Enter literal replacements for names, dates and abbreviations. By default numbers are read one digit at a time. Split unsupported punctuation or symbols using a dictionary rule.
- In **Clone Voice**, use a single consenting speaker for 30 to 60 seconds. Choose quiet audio, a close microphone and the closest base voice. Record or import a mono WAV, listen, name it and create the profile. A new profile is automatically selected for the next narration. Choose **My Voices** to rename or delete it.
- **Save project** stores a local snapshot of the text, controls and current generated audio. Open or delete snapshots from **Library**. Exported files and saved narrations survive voice deletion. Clear app data to erase the local library and profiles. Uninstalling Windows software leaves user data in place.

## Architecture and limitations

Both clients run the same local HTML and JavaScript app. Android uses a Java WebView asset handler and system document picker. Windows uses Electron with a local protocol handler. The private https://voice.local origin resolves to packaged assets inside each app. There is no model server or online synthesis. No runtime Python, Flutter or cloud account is required.

Recognition runs in a separate worker with a 16 kHz mono stream, NeMo 80-bin feature extraction, quantized Manipuri IndicConformer and greedy CTC decoding. The portable conversion replaces unsupported integer convolution with zero-point subtraction and floating-point convolution. The audio worker unloads when switching modes. Only one heavy job runs at a time. The existing IndexedDB v1 object store gains a learning2 record containing an encrypted event history and transcript snapshots.

A dedicated worker uses ONNX Runtime Web with two WASM threads when shared memory is available in an isolated context with at least four logical processors. Other devices use one thread. It runs a two-speaker Manipuri FastPitch model followed by HiFi-GAN at 22,050 Hz. The optional OpenVoice V2 converter extracts a target embedding by averaging embeddings from short reference segments and converts the base narration. This changes timbre and can preserve the base speaker's rhythm and accent. Profiles use AES-GCM with a random IV and a non-extractable Web Crypto key in IndexedDB. The key and ciphertext share the same app storage. Names, text, saved narration and exported files are not encrypted by this app.

Allow several GB of free memory. CPU synthesis may be slower than playback. The preview uses full-precision narration and a quantized recognizer on both platforms. Generate long books chapter by chapter because the assembled waveform stays in memory. A slow device can exhaust memory before export. Audio quality checks are simple level and clipping heuristics. They cannot establish consent or detect multiple speakers. Never clone or distribute a voice without permission.

## Build from source

Run the following in this directory on Linux or Windows with Python 3.12, Node 22+, npm, Git, curl and unzip. To reuse 0.5.0 packaged fine-tuned models, copy all seven ONNX files and both tokens.json and vocab.txt from the GitHub release `MayekVoice-AI-v0.5.0-Models-ONNX.zip` (or the portable app's `resources/app/web` directory) into `assets/`, then skip the Python export commands. To reproduce full CUDA GPU fine-tuning from upstream checkpoints, run `python tools/finetune_tts_gpu.py`, `python tools/finetune_asr_gpu.py`, and `node tools/fit_full.js`.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install onnx==1.17.0 onnxruntime numpy
bash tools/models.sh
bash tools/recognizer.sh
npm ci --ignore-scripts
bash tools/stage.sh
```

The input download hashes are pinned. The reference generated model hashes in tools/models.sha256 cover the preview. ONNX serialization may differ across tool versions.

For Android, point JAVA_HOME to JDK 21, BUILD_TOOLS to Android SDK build-tools 35.0.0 and ANDROID_JAR to platforms/android-35/android.jar. Run `bash tools/android.sh`. Set KEYSTORE and SIGN_PASS for a private signing identity. Never use the default development key for distribution.

For Windows, set ELECTRON_ZIP to the official Electron v39.8.10 win32-x64 ZIP (SHA-256 4478410a35a8399b7745085096695a37877f176755182a71e27eddc245cd98d5). Set NSISDIR to the extracted electron-builder-binaries nsis-3.0.4.1 directory containing linux/makensis. Run `bash tools/windows.sh`. Outputs go into dist. Use a clean build directory for release builds.

## Tests

```sh
node tests/learn.js
node tests/prosody.js
node tests/text.js > build/samples.json
python tests/acoustic.py
python -m http.server 8792 --bind 127.0.0.1 -d build/web
# In a second shell from the same directory
CHROME=/usr/bin/chromium node tests/smoke.js
node tests/upgrade.js
node tests/privacy.js
# Prepare example WAVs as described in EVALUATION.md before the last two tests.
node tests/listen.js
ELECTRON=/path/to/linux/electron node tests/desktop.js
```

The desktop test needs a graphical session or Xvfb and the Windows build directory. The browser test uses repeated generated audio, not a human recording. The regression set draws on the repository's academic and administrative training examples and includes Latin input. Acoustic tests check frame counts, finite values and non-silence. They do not measure comprehension or speaker identity.

Before production, test offline installation, recording, playback, interruptions, deletion and exports on physical Android and Windows devices. Have fluent Manipuri speakers rate at least 100 sentences across all scripts and both voices, targeting a mean naturalness score of 4/5. Compare cloned and original speech with the authorized speaker.

## Licensing

See licenses/credits.txt and the adjacent notices. AI4Bharat's code repository is MIT licensed. Its public mni.zip release does not separately establish all commercial redistribution, underlying IIT Madras dataset and speaker rights. OpenVoice V2 is published under MIT. Confirm commercial model, voice and narration rights before paid use or public distribution. This preview is for private evaluation.

## Preview verification

After the smoke test, run `node tests/microphone.js` with the local server running. Chromium loops the synthetic male sample through a simulated microphone. This checks the consent gate, recording, encryption, profile recovery after reload and deletion. With a heavily loaded device the encoded duration can be shorter than the on-screen timer. Aim for 40 to 50 seconds of clear speech.

## Model updates in 0.3

The two packages share ui/fit.js, a generated set of local spelling rules, word mappings and timing estimates. The app uses these parameters when rendering Bengali transcripts and preparing Mayek and phonetic Latin for speech. The recognizer and synthesis ONNX files stay fixed. The script conversion can still produce spelling errors. The measured gains apply to Bengali output only.

See [evaluation](EVALUATION.md) to reproduce the fit and score the same rendering functions used by the app. The fit step is optional when building from this checkout. It requires a separate local copy of the source corpus. No training clips are bundled. Personal learning uses the local event history and can be undone without changing the shared model.

For an audio comparison, run tests/smoke.js first. Serve build/web on loopback port 8793 and run `node tests/compare.js`. Compare build/male.wav and build/male-standard.wav with headphones. They use the same speaker and text. Only the natural phrasing setting changes.
