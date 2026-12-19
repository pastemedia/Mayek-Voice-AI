# Mayek Voice AI 0.5.0 · Offline Manipuri Voice Studio & ASR

## Install or update

On Android, install **MayekVoice-AI-v0.5.0-Android.apk** over the previous preview. Keep the old app installed to preserve its local storage. This build requires a current Android System WebView supporting WASM SIMD and AudioWorklet. The only declared Android permission is microphone access.

On Windows 10/11 x64, run **MayekVoice-AI-v0.5.0-Windows-Setup.exe** or extract **MayekVoice-AI-v0.5.0-Portable.zip** into its own folder and open **MayekVoice.exe**. Keep the portable folder intact. The build is unsigned. Use the same Windows user account as before to access existing profiles. Both applications include the GPU fine-tuned recognition and narration models. No separate online service is used.

## Dictate or transcribe

1. Select a speaker at the top. Choose **Learning settings → Add speaker** for a separate personal vocabulary. Existing cloned voices also appear as speakers.
2. In **Listen**, press **Start dictation**, allow microphone access and speak Manipuri. Pause to finish a phrase. Press **Stop dictation** and allow queued speech to finish. Leaving the app stops microphone capture. **Cancel** discards pending work and skips automatic learning.
3. In **Transcribe**, use **Choose audio** for recordings. WAV PCM is the most portable format. MP3, M4A and other codecs depend on your device. Use files no larger than 256 MiB and 30 minutes. For limited memory, split recordings into shorter parts first. Decoding holds audio in memory.
4. The app reports progress and inserts lines as recognition completes. Slow devices can fall behind. Live capture ends at 30 minutes or when the queue reaches 45 phrases. Very quiet speech may be missed. Continuous speech is split at approximately seven seconds and may lose words at boundaries.
5. Choose Meitei Mayek, Bengali script or phonetic Latin. Edit each timed line. The original Mayek text remains visible. The other scripts are approximate conversions. Edits in each alternate script stay in that view. Where no alternate edit exists, Mayek edits are converted when switching views.
6. Use **Save transcript** for a local snapshot, **Copy** for the clipboard, **Export TXT** for plain text or **Export SRT** for subtitles. Times mark detected segments and may need adjustment. **Send to Studio** transfers the selected text to narration. Save important edits before switching tasks or closing.

## Teach the app

- For automatic adaptation, check the human-speech authorization box **before** starting each recording or import. Use one authorized speaker in a quiet room. Leave it off for meetings, background audio or generated speech.
- **Confirm reviewed text** teaches all reviewed lines for the current speaker. It stores exact corrections in the selected script. Two consistent reviews can teach short corrections, including splitting or joining words. Conflicting evidence blocks a general replacement. Confirmed word pairs and words heard at least three times can break close ties. Confirm only after reviewing the entire transcript.
- **MayekLearn → Preferred pronunciation** creates a personal reading for Studio. It takes precedence over a matching global entry. The older Studio dictionary remains shared across speakers.
- To refine a clone, select that cloned speaker and enable the second permission checkbox before starting. Clear, consistent samples that match the original profile influence the next narration in that voice. The changes affect timbre, speed, pitch and pauses. They are deliberately limited, and quality is not guaranteed. Automatic adaptation runs at the end of a session.
- Use **Pause learning** to prevent new learning while retaining existing personalization. **Undo** removes one event. **Restore original voice** removes voice adaptations while keeping language history. **Reset learning** clears that speaker’s learning. Delete saved transcripts separately in Library. Deleting a voice does not remove exported audio or stored transcripts.
- Speaker isolation is manual. Signal and speaker-similarity checks can miss overlap, noise or a speaker change. Recent, byte-identical local audio exports are excluded from automatic learning by hash. Re-encoded files, external synthetic voices and microphone replays cannot be reliably identified.

## Privacy and quality

Audio used for recognition is processed locally and discarded after use. Saved transcripts, correction records and speaker adaptations are encrypted with the app's existing non-exportable key. The key is held on the same device. Studio projects, the older global dictionary, basic clone metadata and exported files are outside this encryption. Uninstalling or clearing app storage may destroy access to data.

Personalization updates local records, not neural network weights. Reviewed word error measures differences from your confirmed wording. It can exceed 100% when recognition inserts many words. Neither this metric nor a count of listening time establishes naturalness. Check all names, dates and important statements manually. Commercial redistribution and paid narration rights have not been fully verified.

## Changes in 0.3

Choose Bengali script to use the new spelling model. It can change names or introduce errors. Compare uncertain phrases against the original Mayek and choose an alternative when offered. Use **Confirm reviewed text** to remember your choices. Saved transcripts retain their previous text. Automatic learning only uses sessions you authorize. The app keeps personal vocabulary and voice adjustments on the current device. It does not synchronize profiles or retrain the neural networks.

**Natural phrasing** starts enabled for new sessions in Studio. It adjusts sentence length, pauses and pitch near punctuation. Use the same text and voice with the option off to compare. Projects from older versions open with it off. Use the dictionary or personal readings to fix pronunciation.

Treat the output as a draft. On two held-out sets of scripted speech the Bengali rendering scored 59.2% and 70.0% word accuracy. Accuracy for other speakers and noisy environments is unknown. See EVALUATION.md before using the app.

## Changes in 0.5.0

- **Full GPU neural fine-tuning of TTS**: Both **FastPitch** (encoder, duration/pitch predictors, decoder, postnet) and **HiFi-GAN** (generator + pretrained MPD/MSD discriminators) were fine-tuned end-to-end on CUDA GPU across all ~16,020 leak-free `IndicTTS_Manipuri` recordings, cutting Mel error by up to 17.2% and duration error by up to 38.0%.
- **Full GPU neural fine-tuning of Voice-to-Text**: The 115M-parameter **IndicConformer Manipuri** ASR model was fine-tuned with SpecAugment and speed/noise augmentation and exported with per-channel INT8 quantization (`assets/recognizer.onnx`), improving held-out Meitei Mayek word accuracy from 40.5% to **95.7%** (val) / **88.6%** (audit) and held-out Bengali word accuracy to **76.3%** (200-clip audit) and **82.3%** (100-clip recent).

## Changes in 0.4.0

The female voice uses updated timing and pitch prediction. Both voices have a corrected pitch control. Listen to saved projects before exporting a new version because regenerating can change their sound. Generated audio already stored in Library stays unchanged.

Reusing a sentence with the same built-in voice, speed, pitch and phrasing can be much faster. Adjusting volume and pauses reuses the waveform too. The temporary cache holds up to 8 MiB in memory and clears when the speech worker closes. It skips cloned voices. Fresh narration can still take longer than playback. Hardware and WebView support determine whether two processing threads are available.
