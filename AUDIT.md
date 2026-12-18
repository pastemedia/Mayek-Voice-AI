# Mayek Voice AI 0.3.1 audit

This maintenance preview uses the source from [Mayek Voice AI v0.3.0-preview](https://github.com/pastemedia/Mayek-Voice-AI/tree/v0.3.0-preview). The review covers recording privacy, local storage, audio processing, desktop permissions and release packaging. It is a targeted code review with regression tests.

## Findings and fixes

| Area | Finding | Change |
|---|---|---|
| Microphone | A pending permission prompt could start capture after leaving Clone Voice. Start failures could leave the stream open. | Invalidate the pending request on cancellation, navigation, hiding the app or revoking consent. Stop tracks after late grants and failures. |
| Imported recordings | The whole file could queue for recognition. Learning also read the entire file twice. | Pause at four waiting phrases, resume on consumption and unblock on cancel. Reuse the input buffer for the local replay check and decoding. |
| Audio processing | Every 20 ms frame was copied, and the recognition worker loaded narration and MP3 scripts. | Use typed array views, avoid redundant input copies and load narration and MP3 dependencies only when needed. |
| Library | Separate writes could leave inaccessible audio or a broken project. Concurrent saves could lose a library entry. | Queue project writes and commit audio and metadata in one IndexedDB transaction. |
| Recovery | Failed worker construction or a failed message transfer could lock the controls. | Restore controls, release the worker and report the error. |
| Android | Interrupted exports could retain a temporary file or make later exports unavailable. | Clean up on failure or activity destruction. Transfer ownership of a confirmed file to the copy thread. |
| Windows | Permission checks were broader than audio capture. The desktop shell lacked an explicit request filter for other network origins. | Limit microphone permission to a single audio request from the app and reject HTTP, HTTPS and WebSocket requests outside the packaged origin. |
| Build | Stale files could be included in app assets. Only recognition files were checked at staging. | Check both model manifests, reject unexpected staging entries and compare the exact packaged web file set with staging. |

## Measurements

- A simulated 30-minute continuous 16 kHz mono recording with a stalled recognizer produced 257 waiting clips totalling 114,752,000 bytes under the earlier queue policy. The new producer stopped at four clips totalling 1,792,000 bytes. This measures queued PCM only. The decoded source buffer, active phrase, decoder and neural model memory are additional costs.
- For a 90-second stereo test, the optimized pipeline produced all 71 reference phrases with identical start and end times and byte-identical PCM. The cancellation test released a blocked producer.
- The phrase detector processed 180 seconds of synthetic alternating audio in a median of 23.4 ms of Node process CPU time versus 72.6 ms for the prior implementation in one run. A second run under different machine load measured 63.8 ms versus 123.0 ms. Each run used seven timed trials following warm-up. This microbenchmark excludes neural inference, decoding and I/O. Device speedups have not been measured.
- The recognition worker skips 325,491 bytes of uncompressed JavaScript for narration and MP3 export. The packaged files remain available offline.
- The saved recognition outputs still scored 59.2% and 70.0% word accuracy on the two Bengali-script sets. See [evaluation](EVALUATION.md) for scope and limitations. No model retraining or new naturalness study was performed.

## Verification

Run from the project root with the build dependencies described in README.md.

```sh
node tests/import.js
node tests/import-memory.js
node tests/desktop-policy.js
node tests/learn.js
node tests/prosody.js
node tests/text.js
# Supply the old file from the 0.3.0 source for the CPU comparison
node tests/segmentation-perf.js /path/to/v0.3.0/ui/learning.js
# With build/web served on loopback port 8792
node tests/resilience.js
node tests/privacy.js
node tests/upgrade.js
node tests/listen.js
node tests/smoke.js
node tests/microphone.js
# After packaging
python tests/packages.py --installer
```

Chromium checks covered delayed microphone permission, recorder failure, worker failure, transaction rollback, concurrent project saves, migration, learning controls, simulated live dictation, audio import, transcript editing, exports and synthetic voice conversion. Linux Electron transcribed a recorded phrase and produced a 76,610-sample waveform from the packaged resources. Permission handler tests use simulated requests. The APK passed v2 and v3 signature verification. APK and portable ZIP assets matched staging. A test WAV left in staging stopped the build as intended.

## Outstanding risks

- Test install, update, permission prompts, interruption, playback and exports on physical Android and Windows devices. A synthetic microphone cannot establish identity or consent.
- Decoding still materializes the entire input before checking duration. Compressed files can exceed available device memory. Long narration also retains the assembled waveform. Split long files on low-memory devices.
- Voice and learning records rely on a key stored alongside ciphertext in the same browser profile. Device or account compromise can expose them. Saved project text, audio and exported files require separate device protection.
- Confirm model and voice redistribution rights before publishing binaries. The APK uses the development key and the Windows builds are unsigned. Commercial rights and production signing remain unresolved.
