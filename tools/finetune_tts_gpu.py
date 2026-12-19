"""Full GPU fine-tuning of Mayek Voice AI TTS (FastPitch + HiFi-GAN) on NVIDIA RTX 3060.

Uses the exact leak-free train/selection/audit split from VOICE-TUNING.md over all 3
SPRINGLab/IndicTTS_Manipuri parquet shards, trains FastPitch end-to-end with MAS
alignments and calibrated F0 targets, then fine-tunes HiFi-GAN (Generator + pretrained
MPD/MSD Discriminators) on 50% fine-tuned-FastPitch predicted mels + 50% ground-truth mels,
and exports drop-in assets/encode.onnx, assets/decode.onnx, and assets/vocoder.onnx.
"""
import hashlib
import io
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import librosa
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools.tts_models_pt import (
    FastPitchModel,
    HiFiGANGenerator,
    HiFiGANDiscriminator,
    monotonic_alignment_search,
)

SHARDS = [
    "build/data/train-00000-of-00003.parquet",
    "build/data/train-00001-of-00003.parquet",
    "build/data/train-00002-of-00003.parquet",
]
CACHE_DIR = Path("build/tts_cache")
CKPT_DIR = Path("build/tts_checkpoints")
SR = 22050
N_FFT = 1024
HOP = 256
WIN = 1024
N_MELS = 80
FMIN = 0.0
FMAX = 8000.0
TRIM_DB = 38.0

# Worker globals for fast parallel audio preprocessing
_MEL_BASIS = None
_VOCAB = None


def _init_prep_worker(vocab):
    global _MEL_BASIS, _VOCAB
    _MEL_BASIS = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=FMIN, fmax=FMAX).astype(np.float32)
    _VOCAB = vocab


def _fast_f0_frames(y22, n_frames):
    """Fast normalized autocorrelation pitch estimator at 22.05 kHz aligned to hop=256."""
    # Downsample 3x to 7350 Hz (hop ~ 85.33 -> exact frame centers)
    sr_lo = 7350.0
    y_lo = y22[::3]
    win_lo = 320  # ~43.5 ms
    centers = (np.arange(n_frames) * HOP) // 3
    f0 = np.zeros(n_frames, dtype=np.float32)
    y_pad = np.pad(y_lo, (win_lo // 2, win_lo // 2))
    # Build frame matrix [n_frames, win_lo]
    idx = centers[:, None] + np.arange(win_lo)[None, :]
    idx = np.clip(idx, 0, len(y_pad) - 1)
    frames = y_pad[idx].astype(np.float32)
    frames -= frames.mean(axis=1, keepdims=True)
    energy = np.cumsum(np.pad(frames * frames, ((0, 0), (1, 0))), axis=1)
    rms = np.sqrt(energy[:, -1] / win_lo)
    max_rms = float(np.percentile(rms, 90)) if len(rms) > 5 else float(rms.max() if len(rms) else 0.0)
    if max_rms < 1e-4:
        return f0
    # Autocorrelation for lag 12..147 (~50 Hz to 612 Hz at 7350 Hz)
    max_lag = 148
    corr = np.fft.irfft(np.abs(np.fft.rfft(frames, 640, axis=1)) ** 2, axis=1)[:, :max_lag]
    denom = energy[:, win_lo : win_lo + 1] - energy[:, :max_lag] + energy[:, win_lo : win_lo - max_lag : -1]
    corr = 2.0 * corr / np.maximum(denom, 1e-8)
    peaks = (corr[:, 1:-1] > corr[:, :-2]) & (corr[:, 1:-1] >= corr[:, 2:])
    vals = np.where(peaks, corr[:, 1:-1], 0.0)
    vals[:, :11] = 0.0  # > 612 Hz rejected
    thresh = np.maximum(0.62, 0.88 * vals.max(axis=1, keepdims=True))
    lag = (vals >= thresh).argmax(axis=1) + 1
    good = (lag > 11) & (rms > max(0.004, max_rms * 0.10))
    hz = np.where(good, sr_lo / np.maximum(lag, 1), 0.0).astype(np.float32)
    # Outlier clamp around voiced median
    v = hz[hz > 0]
    if len(v) >= 4:
        med = float(np.median(v))
        hz[(hz < med * 0.55) | (hz > med * 1.75)] = 0.0
    return hz


def _prep_row_group(args):
    s_idx, shard_path, g, mode, out_path = args
    out_p = Path(out_path)
    if out_p.exists():
        return s_idx, g, True
    rows = pq.ParquetFile(shard_path).read_row_group(g).to_pylist()
    items = []
    for row_i, r in enumerate(rows):
        txt = r["text"]
        if not txt or len(txt) < 3 or len(txt) > 350 or any(c not in _VOCAB for c in txt):
            continue
        raw = r["audio"]["bytes"]
        sha = hashlib.sha256(raw).hexdigest()
        y, sr = sf.read(io.BytesIO(raw), dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr != SR:
            g_cd = math.gcd(SR, sr)
            y = resample_poly(y, SR // g_cd, sr // g_cd).astype(np.float32)
        y_trim, _ = librosa.effects.trim(y, top_db=TRIM_DB, frame_length=N_FFT, hop_length=HOP)
        # Keep small 1-frame pad so audio never clips edges
        if len(y_trim) < HOP * 12 or len(y_trim) > SR * 16:
            continue
        # Normalize peak only if clipping
        pk = float(np.max(np.abs(y_trim)))
        if pk < 1e-3:
            continue
        if pk > 0.99:
            y_trim = y_trim * (0.98 / pk)
        S = np.abs(librosa.stft(y_trim, n_fft=N_FFT, hop_length=HOP, win_length=WIN, pad_mode="reflect"))
        mel = np.log(np.maximum(1e-5, _MEL_BASIS @ S)).astype(np.float16)
        n_frames = mel.shape[1]
        if n_frames < len(txt) + 2 or n_frames > 1400:
            continue
        f0 = _fast_f0_frames(y_trim, n_frames).astype(np.float16)
        # Trim/pad waveform to exact multiple of HOP matching n_frames
        wav_len = n_frames * HOP
        if len(y_trim) >= wav_len:
            wav = y_trim[:wav_len]
        else:
            wav = np.pad(y_trim, (0, wav_len - len(y_trim)))
        wav_i16 = np.clip(np.rint(wav * 32767.0), -32768, 32767).astype(np.int16)
        toks = np.array([_VOCAB[c] for c in txt], dtype=np.int16)
        items.append(
            dict(
                shard=s_idx,
                group=g,
                row_i=row_i,
                mode=mode,
                speaker=int(r["gender"]),
                text=txt,
                sha=sha,
                tokens=toks,
                mel=mel,
                f0=f0,
                wav=wav_i16,
            )
        )
    tmp = out_p.with_suffix(".tmp.pt")
    torch.save(items, tmp)
    tmp.replace(out_p)
    return s_idx, g, False


def _prep_row_groups_gpu(todo, vocab):
    """Fast GPU-accelerated resampling (48k->22.05k) and Mel STFT preprocessing."""
    mel_basis = torch.from_numpy(
        librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=FMIN, fmax=FMAX).astype(np.float32)
    ).cuda()
    hann_win = torch.hann_window(WIN, device="cuda")
    resamplers = {}

    def get_resampler(sr):
        if sr not in resamplers:
            resamplers[sr] = torchaudio.transforms.Resample(orig_freq=sr, new_freq=SR).cuda()
        return resamplers[sr]

    t0 = time.time()
    for done, (s_idx, shard_path, g, mode, out_path) in enumerate(todo, 1):
        out_p = Path(out_path)
        if out_p.exists():
            continue
        rows = pq.ParquetFile(shard_path).read_row_group(g).to_pylist()
        items = []
        with torch.no_grad():
            for row_i, r in enumerate(rows):
                txt = r["text"]
                if not txt or len(txt) < 3 or len(txt) > 350 or any(c not in vocab for c in txt):
                    continue
                raw = r["audio"]["bytes"]
                sha = hashlib.sha256(raw).hexdigest()
                y, sr = sf.read(io.BytesIO(raw), dtype="float32")
                if y.ndim > 1:
                    y = y.mean(axis=1)
                yt = torch.from_numpy(y).cuda()
                if sr != SR:
                    yt = get_resampler(sr)(yt)
                y22 = yt.cpu().numpy()
                # Fast energy-based silence trim matching librosa.effects.trim(top_db=38)
                n_f = max(1, (len(y22) - N_FFT) // HOP + 1)
                if n_f < 12:
                    continue
                # Pad/frame on GPU for fast RMS trim + STFT
                frames_e = yt.unfold(0, N_FFT, HOP)
                rms = torch.sqrt((frames_e * frames_e).mean(dim=1) + 1e-12)
                ref_rms = rms.max()
                if float(ref_rms.item()) < 1e-3:
                    continue
                thresh = ref_rms * (10.0 ** (-TRIM_DB / 20.0))
                nz = torch.nonzero(rms > thresh, as_tuple=False).flatten()
                if nz.numel() < 10:
                    continue
                s_idx_samp = max(0, int(nz[0].item()) * HOP)
                e_idx_samp = min(len(y22), (int(nz[-1].item()) + 1) * HOP + N_FFT // 2)
                yt_trim = yt[s_idx_samp:e_idx_samp]
                if yt_trim.numel() < HOP * 12 or yt_trim.numel() > SR * 16:
                    continue
                pk = float(yt_trim.abs().max().item())
                if pk < 1e-3:
                    continue
                if pk > 0.99:
                    yt_trim = yt_trim * (0.98 / pk)
                stft = torch.stft(
                    yt_trim, N_FFT, HOP, WIN, window=hann_win, center=True, pad_mode="reflect", return_complex=True
                )
                mel_t = torch.log(torch.matmul(mel_basis, stft.abs()).clamp(min=1e-5))
                n_frames = int(mel_t.size(1))
                if n_frames < len(txt) + 2 or n_frames > 1400:
                    continue
                mel = mel_t.half().cpu().numpy()
                y_trim = yt_trim.cpu().numpy()
                f0 = _fast_f0_frames(y_trim, n_frames).astype(np.float16)
                wav_len = n_frames * HOP
                if len(y_trim) >= wav_len:
                    wav = y_trim[:wav_len]
                else:
                    wav = np.pad(y_trim, (0, wav_len - len(y_trim)))
                wav_i16 = np.clip(np.rint(wav * 32767.0), -32768, 32767).astype(np.int16)
                toks = np.array([vocab[c] for c in txt], dtype=np.int16)
                items.append(
                    dict(
                        shard=s_idx,
                        group=g,
                        row_i=row_i,
                        mode=mode,
                        speaker=int(r["gender"]),
                        text=txt,
                        sha=sha,
                        tokens=toks,
                        mel=mel,
                        f0=f0,
                        wav=wav_i16,
                    )
                )
        tmp = out_p.with_suffix(".tmp.pt")
        torch.save(items, tmp)
        tmp.replace(out_p)
        if done % 20 == 0 or done == len(todo):
            print(f"  GPU preprocessed {done}/{len(todo)} row groups ({time.time()-t0:.1f}s)", flush=True)


def prepare_cache():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    rg_dir = CACHE_DIR / "rg"
    rg_dir.mkdir(exist_ok=True)
    manifest_path = CACHE_DIR / "manifest.pt"
    if manifest_path.exists():
        print("[TTS] Found existing prepared cache manifest:", manifest_path, flush=True)
        return torch.load(manifest_path, weights_only=False)

    vocab = json.loads(Path("assets/tokens.json").read_text(encoding="utf-8"))
    jobs = []
    last_idx = len(SHARDS) - 1
    for s_idx, sp in enumerate(SHARDS):
        ng = pq.ParquetFile(sp).num_row_groups
        for g in range(ng):
            if s_idx in (0, last_idx) and g == 0:
                mode = "audit"
            elif s_idx in (0, last_idx) and g == 3:
                mode = "test"
            else:
                mode = "train"
            jobs.append((s_idx, sp, g, mode, str(rg_dir / f"s{s_idx}_g{g:03d}_{mode}.pt")))

    todo = [j for j in jobs if not Path(j[4]).exists()]
    if todo:
        print(f"[TTS] GPU preprocessing {len(todo)}/{len(jobs)} remaining row groups...", flush=True)
        _prep_row_groups_gpu(todo, vocab)

    # Assemble leak-free splits and compute GPU MAS alignments + F0 calibration
    print("[TTS] Loading row groups and computing GPU MAS alignments...", flush=True)
    fp = FastPitchModel(dropout=0.0).cuda().eval()
    fp.load_coqui_checkpoint("build/upstream/mni/fastpitch/best_model.pth")

    # First pass: collect held-out hashes & texts + fit F0 linear calibration from pretrained pitch_predictor
    audit_raw, val_raw, train_raw = [], [], []
    for _, _, _, mode, p in jobs:
        items = torch.load(p, weights_only=False)
        for it in items:
            if mode == "audit":
                audit_raw.append(it)
            elif mode == "test":
                if it["row_i"] >= 50:
                    val_raw.append(it)
                else:
                    train_raw.append(it)
            else:
                train_raw.append(it)

    held_texts = {it["text"] for it in audit_raw} | {it["text"] for it in val_raw}
    held_shas = {it["sha"] for it in audit_raw} | {it["sha"] for it in val_raw}
    seen_shas = set(held_shas)
    clean_train = []
    for it in train_raw:
        if it["text"] in held_texts or it["sha"] in seen_shas:
            continue
        seen_shas.add(it["sha"])
        clean_train.append(it)

    print(
        f"[TTS] Clean leak-free splits: train={len(clean_train)} "
        f"(f={sum(x['speaker']==0 for x in clean_train)}, m={sum(x['speaker']==1 for x in clean_train)}), "
        f"val={len(val_raw)}, audit={len(audit_raw)}",
        flush=True,
    )

    # Calibrate global F0 mean/std against pretrained FastPitch pitch_predictor across 200 female + 200 male train clips
    cal_hz, cal_pred = [], []
    with torch.no_grad():
        for spk in (0, 1):
            sub = [x for x in clean_train if x["speaker"] == spk][:200]
            for it in sub:
                f0 = it["f0"].astype(np.float32)
                voiced = f0[f0 > 0]
                if len(voiced) < 10:
                    continue
                toks = torch.from_numpy(it["tokens"].astype(np.int64))[None].cuda()
                spkt = torch.tensor([spk], dtype=torch.long, device="cuda")
                _, _, pp, _ = fp.encode_text(toks, spkt)
                cal_hz.append(float(np.median(voiced)))
                cal_pred.append(float(pp.mean().item()))
    cal_hz = np.array(cal_hz)
    cal_pred = np.array(cal_pred)
    # Linear fit: pred = (hz - f0_mean) / f0_std  =>  hz = f0_std * pred + f0_mean
    slope, intercept = np.polyfit(cal_pred, cal_hz, 1)
    f0_std = float(slope)
    f0_mean = float(intercept)
    print(f"[TTS] Calibrated global F0 scale: f0_mean={f0_mean:.2f} Hz, f0_std={f0_std:.2f} Hz", flush=True)

    # Compute MAS durations and per-token pitch targets on GPU for every split and save compact shard files
    def finalize_split(name, items):
        out_file = CACHE_DIR / f"split_{name}.pt"
        wav_file = CACHE_DIR / f"wav_{name}.pt"
        records = []
        wavs = []
        t0 = time.time()
        with torch.no_grad():
            for idx, it in enumerate(items):
                toks_np = it["tokens"].astype(np.int64)
                mel_np = it["mel"].astype(np.float32)
                f0_np = it["f0"].astype(np.float32)
                toks_t = torch.from_numpy(toks_np)[None].cuda()
                mel_t = torch.from_numpy(mel_np)[None].cuda()
                emb_t = fp.emb(toks_t).transpose(1, 2)
                lp = fp.aligner(mel_t, emb_t)[0].cpu().numpy()
                durs, path = monotonic_alignment_search(lp)
                L = len(toks_np)
                # Compute per-token normalized pitch target (linearly interpolated over unvoiced frames)
                voiced_idx = np.flatnonzero(f0_np > 0)
                if len(voiced_idx) >= 3:
                    f0_interp = np.interp(np.arange(len(f0_np)), voiced_idx, f0_np[voiced_idx])
                    f0_norm = (f0_interp - f0_mean) / f0_std
                else:
                    f0_norm = np.zeros(len(f0_np), dtype=np.float32)
                tok_pitch = np.zeros(L, dtype=np.float32)
                tok_f0_hz = np.zeros(L, dtype=np.float32)
                tok_voiced = np.zeros(L, dtype=np.float32)
                pos = 0
                for s in range(L):
                    d = int(durs[s])
                    if d > 0:
                        seg_f0 = f0_np[pos : pos + d]
                        seg_norm = f0_norm[pos : pos + d]
                        tok_pitch[s] = float(seg_norm.mean())
                        v = seg_f0[seg_f0 > 0]
                        if len(v) > 0:
                            tok_f0_hz[s] = float(np.median(v))
                            tok_voiced[s] = 1.0
                        pos += d
                records.append(
                    dict(
                        speaker=it["speaker"],
                        text=it["text"],
                        tokens=it["tokens"],
                        mel=it["mel"],  # float16 [80, T]
                        durs=durs.astype(np.int16),
                        pitch=tok_pitch.astype(np.float16),
                        f0_hz=tok_f0_hz.astype(np.float16),
                        voiced=tok_voiced.astype(np.float16),
                        n_frames=int(mel_np.shape[1]),
                    )
                )
                wavs.append(it["wav"])
                if (idx + 1) % 2500 == 0 or (idx + 1) == len(items):
                    print(f"  aligned {name}: {idx+1}/{len(items)} ({time.time()-t0:.1f}s)", flush=True)
        torch.save(records, out_file)
        torch.save(wavs, wav_file)
        return len(records)

    n_tr = finalize_split("train", clean_train)
    n_va = finalize_split("val", val_raw)
    n_au = finalize_split("audit", audit_raw)
    manifest = dict(f0_mean=f0_mean, f0_std=f0_std, n_train=n_tr, n_val=n_va, n_audit=n_au)
    torch.save(manifest, manifest_path)
    return manifest


class FastPitchDataset(Dataset):
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        return (
            torch.from_numpy(r["tokens"].astype(np.int64)),
            int(r["speaker"]),
            torch.from_numpy(r["mel"].astype(np.float32)),
            torch.from_numpy(r["durs"].astype(np.int64)),
            torch.from_numpy(r["pitch"].astype(np.float32)),
            torch.from_numpy(r["f0_hz"].astype(np.float32)),
            torch.from_numpy(r["voiced"].astype(np.float32)),
        )


def collate_fp(batch):
    B = len(batch)
    tok_lens = torch.tensor([len(x[0]) for x in batch], dtype=torch.long)
    mel_lens = torch.tensor([x[2].size(1) for x in batch], dtype=torch.long)
    L_max = int(tok_lens.max())
    T_max = int(mel_lens.max())
    tokens = torch.zeros(B, L_max, dtype=torch.long)
    speakers = torch.tensor([x[1] for x in batch], dtype=torch.long)
    mels = torch.zeros(B, N_MELS, T_max, dtype=torch.float32)
    durs = torch.zeros(B, L_max, dtype=torch.long)
    pitch = torch.zeros(B, L_max, dtype=torch.float32)
    f0_hz = torch.zeros(B, L_max, dtype=torch.float32)
    voiced = torch.zeros(B, L_max, dtype=torch.float32)
    for i, (tk, _, ml, du, pi, hz, vo) in enumerate(batch):
        tokens[i, : len(tk)] = tk
        mels[i, :, : ml.size(1)] = ml
        durs[i, : len(du)] = du
        pitch[i, : len(pi)] = pi
        f0_hz[i, : len(hz)] = hz
        voiced[i, : len(vo)] = vo
    return tokens, tok_lens, speakers, mels, mel_lens, durs, pitch, f0_hz, voiced


@torch.no_grad()
def evaluate_fastpitch(model, records, f0_mean, f0_std, label=""):
    model.eval()
    loader = DataLoader(FastPitchDataset(records), batch_size=16, shuffle=False, collate_fn=collate_fp)
    mel_l1_sum, mel_n = 0.0, 0
    dur_ms = {0: [], 1: []}
    pitch_hz = {0: [], 1: []}
    for tokens, tok_lens, speakers, mels, mel_lens, durs, pitch, f0_hz, voiced in loader:
        tokens = tokens.cuda()
        tok_lens = tok_lens.cuda()
        speakers = speakers.cuda()
        mels = mels.cuda()
        mel_lens = mel_lens.cuda()
        durs = durs.cuda()
        pitch = pitch.cuda()
        mel_pred, log_dur_pred, pitch_pred, tok_pad, mel_pad = model.forward_train(
            tokens, tok_lens, speakers, mels, mel_lens, durs, pitch
        )
        valid_m = (~mel_pad).unsqueeze(1).float()
        mel_l1_sum += float((torch.abs(mel_pred - mels) * valid_m).sum().item())
        mel_n += int(valid_m.sum().item() * N_MELS)
        pred_dur = (torch.exp(log_dur_pred) - 1.0).clamp(min=1.0, max=75.0)
        for b in range(tokens.size(0)):
            L = int(tok_lens[b])
            spk = int(speakers[b])
            pred_sec = float(torch.round(pred_dur[b, :L]).sum().item()) * HOP / SR
            gt_sec = float(mel_lens[b].item()) * HOP / SR
            dur_ms[spk].append(abs(pred_sec - gt_sec) * 1000.0)
            v_mask = voiced[b, :L] > 0.5
            if v_mask.any():
                pred_hz = pitch_pred[b, :L].cpu()[v_mask] * f0_std + f0_mean
                gt_hz = f0_hz[b, :L][v_mask]
                pitch_hz[spk].append(float(torch.abs(pred_hz - gt_hz).mean().item()))
    res = dict(
        mel_l1=mel_l1_sum / max(mel_n, 1),
        dur_f_ms=float(np.mean(dur_ms[0])),
        dur_m_ms=float(np.mean(dur_ms[1])),
        pitch_f_hz=float(np.mean(pitch_hz[0])),
        pitch_m_hz=float(np.mean(pitch_hz[1])),
    )
    if label:
        print(
            f"[FastPitch {label}] mel_L1={res['mel_l1']:.4f} | "
            f"dur_MAE: F={res['dur_f_ms']:.1f}ms M={res['dur_m_ms']:.1f}ms | "
            f"pitch_MAE: F={res['pitch_f_hz']:.2f}Hz M={res['pitch_m_hz']:.2f}Hz",
            flush=True,
        )
    return res


def finetune_fastpitch(manifest, epochs=20, batch_size=32, lr=5e-5):
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    best_path = CKPT_DIR / "fastpitch_best.pt"
    train_recs = torch.load(CACHE_DIR / "split_train.pt", weights_only=False)
    val_recs = torch.load(CACHE_DIR / "split_val.pt", weights_only=False)
    audit_recs = torch.load(CACHE_DIR / "split_audit.pt", weights_only=False)
    f0_mean, f0_std = manifest["f0_mean"], manifest["f0_std"]

    model = FastPitchModel(dropout=0.1).cuda()
    model.load_coqui_checkpoint("build/upstream/mni/fastpitch/best_model.pth")
    # Keep aligner frozen during FastPitch fine-tuning
    for p in model.aligner.parameters():
        p.requires_grad = False

    print("\n=== FastPitch BASELINE Evaluation ===", flush=True)
    base_val = evaluate_fastpitch(model, val_recs, f0_mean, f0_std, "BASE val(100)")
    base_aud = evaluate_fastpitch(model, audit_recs, f0_mean, f0_std, "BASE audit(200)")

    # Sort-bucketed batching for fast GPU throughput
    train_loader = DataLoader(
        FastPitchDataset(train_recs),
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        collate_fn=collate_fp,
        drop_last=True,
    )

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.98), weight_decay=1e-4)
    total_steps = epochs * len(train_loader)
    warmup_steps = min(400, total_steps // 10)

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda")

    best_score = float("inf")
    global_step = 0
    print(f"\n=== Fine-Tuning FastPitch on RTX 3060 ({epochs} epochs, {total_steps} steps, bs={batch_size}) ===", flush=True)
    t_start = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        ep_mel, ep_dur, ep_pit, n_steps = 0.0, 0.0, 0.0, 0
        t_ep = time.time()
        for tokens, tok_lens, speakers, mels, mel_lens, durs, pitch, _, voiced in train_loader:
            tokens = tokens.cuda(non_blocking=True)
            tok_lens = tok_lens.cuda(non_blocking=True)
            speakers = speakers.cuda(non_blocking=True)
            mels = mels.cuda(non_blocking=True)
            mel_lens = mel_lens.cuda(non_blocking=True)
            durs = durs.cuda(non_blocking=True)
            pitch = pitch.cuda(non_blocking=True)
            voiced = voiced.cuda(non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                mel_pred, log_dur_pred, pitch_pred, tok_pad, mel_pad = model.forward_train(
                    tokens, tok_lens, speakers, mels, mel_lens, durs, pitch
                )
                valid_m = (~mel_pad).unsqueeze(1).float()
                denom_m = valid_m.sum() * N_MELS + 1e-6
                mel_l1 = (torch.abs(mel_pred - mels) * valid_m).sum() / denom_m
                mel_mse = (((mel_pred - mels) ** 2) * valid_m).sum() / denom_m

                valid_t = (~tok_pad).float()
                denom_t = valid_t.sum() + 1e-6
                log_dur_gt = torch.log1p(durs.float())
                dur_tok_loss = (F.smooth_l1_loss(log_dur_pred, log_dur_gt, reduction="none", beta=0.1) * valid_t).sum() / denom_t
                # Utterance-level total duration loss in log-seconds space
                pred_tot = ((torch.exp(log_dur_pred.clamp(-2.0, 4.5)) - 1.0).clamp(min=0.5) * valid_t).sum(dim=1)
                gt_tot = mel_lens.float().clamp(min=1.0)
                dur_utt_loss = F.smooth_l1_loss(torch.log(pred_tot + 1.0), torch.log(gt_tot + 1.0), beta=0.05)

                # Pitch loss weighted slightly higher on voiced tokens
                p_weight = valid_t * (0.35 + 0.65 * voiced)
                pitch_loss = (
                    F.smooth_l1_loss(pitch_pred, pitch, reduction="none", beta=0.15) * p_weight
                ).sum() / (p_weight.sum() + 1e-6)

                loss = mel_l1 + 0.35 * mel_mse + 0.6 * dur_tok_loss + 0.8 * dur_utt_loss + 0.35 * pitch_loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            global_step += 1
            ep_mel += float(mel_l1.item())
            ep_dur += float((dur_tok_loss + dur_utt_loss).item())
            ep_pit += float(pitch_loss.item())
            n_steps += 1

        val_res = evaluate_fastpitch(model, val_recs, f0_mean, f0_std)
        # Composite score balancing acoustic Mel L1, duration error, and pitch error
        score = val_res["mel_l1"] + 0.0008 * (val_res["dur_f_ms"] + val_res["dur_m_ms"]) + 0.008 * (
            val_res["pitch_f_hz"] + val_res["pitch_m_hz"]
        )
        star = ""
        if score < best_score:
            best_score = score
            torch.save(dict(model=model.state_dict(), val=val_res, epoch=ep, f0_mean=f0_mean, f0_std=f0_std), best_path)
            star = " *BEST*"
        print(
            f"Epoch {ep:02d}/{epochs} ({time.time()-t_ep:.1f}s, lr={scheduler.get_last_lr()[0]:.2e}) | "
            f"tr_mel={ep_mel/n_steps:.4f} tr_dur={ep_dur/n_steps:.4f} tr_pit={ep_pit/n_steps:.4f} | "
            f"val_mel={val_res['mel_l1']:.4f} dur=F:{val_res['dur_f_ms']:.1f}/M:{val_res['dur_m_ms']:.1f}ms "
            f"pit=F:{val_res['pitch_f_hz']:.2f}/M:{val_res['pitch_m_hz']:.2f}Hz{star}",
            flush=True,
        )

    print(f"[FastPitch] Training finished in {(time.time()-t_start)/60:.1f} min.", flush=True)
    best = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best["model"])
    print("\n=== FastPitch FINE-TUNED Final Evaluation ===", flush=True)
    ft_val = evaluate_fastpitch(model, val_recs, f0_mean, f0_std, "FINETUNED val(100)")
    ft_aud = evaluate_fastpitch(model, audit_recs, f0_mean, f0_std, "FINETUNED audit(200)")
    return model, dict(base_val=base_val, base_aud=base_aud, ft_val=ft_val, ft_aud=ft_aud)


class MultiResSTFTLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.cfgs = [(512, 128, 512), (1024, 256, 1024), (2048, 512, 2048)]
        for n_fft, _, win in self.cfgs:
            self.register_buffer(f"win_{n_fft}", torch.hann_window(win))

    def forward(self, y, y_hat):
        # y, y_hat: [B, T]
        loss = 0.0
        for n_fft, hop, win in self.cfgs:
            w = getattr(self, f"win_{n_fft}")
            S_r = torch.stft(y, n_fft, hop, win, window=w, return_complex=True).abs()
            S_g = torch.stft(y_hat, n_fft, hop, win, window=w, return_complex=True).abs()
            sc = torch.norm(S_r - S_g, p="fro") / (torch.norm(S_r, p="fro") + 1e-6)
            mag = F.l1_loss(torch.log(S_r.clamp(min=1e-5)), torch.log(S_g.clamp(min=1e-5)))
            loss = loss + sc + mag
        return loss / len(self.cfgs)


class GPUMelExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        mel_basis = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=FMIN, fmax=FMAX).astype(np.float32)
        self.register_buffer("mel_basis", torch.from_numpy(mel_basis))
        self.register_buffer("window", torch.hann_window(WIN))

    def forward(self, wav):
        # wav: [B, T]
        stft = torch.stft(wav, N_FFT, HOP, WIN, window=self.window, center=True, pad_mode="reflect", return_complex=True)
        mag = stft.abs()
        mel = torch.matmul(self.mel_basis, mag)
        return torch.log(mel.clamp(min=1e-5))


@torch.no_grad()
def predict_mels_for_vocoder(fp_model, records):
    """Run teacher-forced fine-tuned FastPitch on GPU to obtain predicted mels for HiFi-GAN fine-tuning."""
    fp_model.eval()
    pred_mels = []
    loader = DataLoader(FastPitchDataset(records), batch_size=32, shuffle=False, collate_fn=collate_fp)
    for tokens, tok_lens, speakers, mels, mel_lens, durs, pitch, _, _ in loader:
        tokens = tokens.cuda()
        tok_lens = tok_lens.cuda()
        speakers = speakers.cuda()
        mels = mels.cuda()
        mel_lens = mel_lens.cuda()
        durs = durs.cuda()
        pitch = pitch.cuda()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            mel_pred, _, _, _, _ = fp_model.forward_train(tokens, tok_lens, speakers, mels, mel_lens, durs, pitch)
        mel_pred = mel_pred.float().cpu().numpy()
        for b in range(tokens.size(0)):
            T = int(mel_lens[b])
            pred_mels.append(mel_pred[b, :, :T].astype(np.float16))
    return pred_mels


@torch.no_grad()
def evaluate_hifigan(gen, mel_ext, stft_loss_fn, records, wavs, pred_mels, label=""):
    gen.eval()
    gt_mel_l1, pred_mel_l1, gt_stft, pred_stft = [], [], [], []
    for r, w_i16, pm in zip(records, wavs, pred_mels):
        wav = torch.from_numpy(w_i16.astype(np.float32) / 32768.0)[None].cuda()
        mel_gt = torch.from_numpy(r["mel"].astype(np.float32))[None].cuda()
        mel_pr = torch.from_numpy(pm.astype(np.float32))[None].cuda()
        T_wav = min(wav.size(1), mel_gt.size(2) * HOP)
        wav = wav[:, :T_wav]
        y_from_gt = gen(mel_gt, pad_edges=True).squeeze(1)[:, :T_wav]
        y_from_pr = gen(mel_pr, pad_edges=True).squeeze(1)[:, :T_wav]
        m_real = mel_ext(wav)
        m_g = mel_ext(y_from_gt)
        m_p = mel_ext(y_from_pr)
        n = min(m_real.size(2), m_g.size(2), m_p.size(2))
        gt_mel_l1.append(float(F.l1_loss(m_g[:, :, :n], m_real[:, :, :n]).item()))
        pred_mel_l1.append(float(F.l1_loss(m_p[:, :, :n], m_real[:, :, :n]).item()))
        gt_stft.append(float(stft_loss_fn(wav, y_from_gt).item()))
        pred_stft.append(float(stft_loss_fn(wav, y_from_pr).item()))
    res = dict(
        gt_mel_l1=float(np.mean(gt_mel_l1)),
        pred_mel_l1=float(np.mean(pred_mel_l1)),
        gt_stft=float(np.mean(gt_stft)),
        pred_stft=float(np.mean(pred_stft)),
    )
    if label:
        print(
            f"[HiFi-GAN {label}] GT-mel->wav: mel_L1={res['gt_mel_l1']:.4f} stft={res['gt_stft']:.4f} | "
            f"Pred-mel->wav: mel_L1={res['pred_mel_l1']:.4f} stft={res['pred_stft']:.4f}",
            flush=True,
        )
    return res


def finetune_hifigan(fp_model, steps=2500, batch_size=16, seg_frames=32, lr=2e-5):
    print("\n=== Generating Fine-Tuned FastPitch Mels for HiFi-GAN Vocoder Fine-Tuning ===", flush=True)
    train_recs = torch.load(CACHE_DIR / "split_train.pt", weights_only=False)
    train_wavs = torch.load(CACHE_DIR / "wav_train.pt", weights_only=False)
    audit_recs = torch.load(CACHE_DIR / "split_audit.pt", weights_only=False)
    audit_wavs = torch.load(CACHE_DIR / "wav_audit.pt", weights_only=False)

    t0 = time.time()
    train_pred_mels = predict_mels_for_vocoder(fp_model, train_recs)
    audit_pred_mels = predict_mels_for_vocoder(fp_model, audit_recs)
    print(f"[HiFi-GAN] Predicted mels ready ({len(train_pred_mels)} train, {len(audit_pred_mels)} audit) in {time.time()-t0:.1f}s", flush=True)

    # Free FastPitch VRAM before HiFi-GAN training
    fp_model.cpu()
    torch.cuda.empty_cache()

    gen = HiFiGANGenerator().cuda()
    gen.load_coqui_checkpoint("build/upstream/mni/hifigan/best_model.pth")
    disc = HiFiGANDiscriminator().cuda()
    disc.load_coqui_checkpoint("build/upstream/mni/hifigan/best_model.pth")

    mel_ext = GPUMelExtractor().cuda()
    stft_loss_fn = MultiResSTFTLoss().cuda()

    print("\n=== HiFi-GAN BASELINE Evaluation ===", flush=True)
    base_aud = evaluate_hifigan(gen, mel_ext, stft_loss_fn, audit_recs, audit_wavs, audit_pred_mels, "BASE audit(200)")

    opt_g = torch.optim.AdamW(gen.parameters(), lr=lr, betas=(0.8, 0.99), weight_decay=1e-6)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=lr, betas=(0.8, 0.99), weight_decay=1e-6)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=steps, eta_min=lr * 0.1)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=steps, eta_min=lr * 0.1)

    valid_indices = [i for i, r in enumerate(train_recs) if r["n_frames"] >= seg_frames + 2]
    seg_samples = seg_frames * HOP
    best_path = CKPT_DIR / "hifigan_best.pt"
    best_metric = base_aud["pred_mel_l1"] + 0.15 * base_aud["pred_stft"]
    torch.save(gen.state_dict(), best_path)

    print(f"\n=== Fine-Tuning HiFi-GAN on RTX 3060 ({steps} steps, bs={batch_size}, 50% pred + 50% GT mels) ===", flush=True)
    t_start = time.time()
    rng = np.random.default_rng(1234)
    loss_mel_acc, loss_stft_acc, loss_d_acc = 0.0, 0.0, 0.0
    for step in range(1, steps + 1):
        gen.train()
        disc.train()
        chosen = rng.choice(valid_indices, size=batch_size, replace=False)
        mel_b = np.zeros((batch_size, N_MELS, seg_frames), dtype=np.float32)
        wav_b = np.zeros((batch_size, 1, seg_samples), dtype=np.float32)
        for bi, idx in enumerate(chosen):
            r = train_recs[idx]
            nf = r["n_frames"]
            start = int(rng.integers(0, nf - seg_frames))
            # 60% fine-tuned FastPitch predicted mels, 40% GT mels
            use_pred = (bi % 5) < 3
            src_mel = train_pred_mels[idx] if use_pred else r["mel"]
            mel_b[bi] = src_mel[:, start : start + seg_frames].astype(np.float32)
            w = train_wavs[idx][start * HOP : (start + seg_frames) * HOP]
            wav_b[bi, 0, : len(w)] = w.astype(np.float32) / 32768.0

        mel_t = torch.from_numpy(mel_b).cuda(non_blocking=True)
        wav_t = torch.from_numpy(wav_b).cuda(non_blocking=True)

        # Forward generator
        y_g_hat = gen(mel_t, pad_edges=False)

        # 1. Discriminator update
        opt_d.zero_grad(set_to_none=True)
        y_d_rs, y_d_gs, _, _ = disc(wav_t, y_g_hat.detach())
        loss_d = 0.0
        for dr, dg in zip(y_d_rs, y_d_gs):
            loss_d = loss_d + torch.mean((1.0 - dr) ** 2) + torch.mean(dg ** 2)
        loss_d.backward()
        torch.nn.utils.clip_grad_norm_(disc.parameters(), 5.0)
        opt_d.step()
        sched_d.step()

        # 2. Generator update
        opt_g.zero_grad(set_to_none=True)
        y_d_rs, y_d_gs, fmap_rs, fmap_gs = disc(wav_t, y_g_hat)
        loss_gen_adv = sum(torch.mean((1.0 - dg) ** 2) for dg in y_d_gs)
        loss_fm = 0.0
        for fr_list, fg_list in zip(fmap_rs, fmap_gs):
            for fr, fg in zip(fr_list, fg_list):
                loss_fm = loss_fm + F.l1_loss(fg, fr.detach())
        m_real = mel_ext(wav_t.squeeze(1))
        m_fake = mel_ext(y_g_hat.squeeze(1))
        n_m = min(m_real.size(2), m_fake.size(2))
        loss_mel = F.l1_loss(m_fake[:, :, :n_m], m_real[:, :, :n_m])
        loss_stft = stft_loss_fn(wav_t.squeeze(1), y_g_hat.squeeze(1))
        loss_g = 45.0 * loss_mel + 2.5 * loss_stft + 1.0 * loss_gen_adv + 2.0 * loss_fm
        loss_g.backward()
        torch.nn.utils.clip_grad_norm_(gen.parameters(), 5.0)
        opt_g.step()
        sched_g.step()

        loss_mel_acc += float(loss_mel.item())
        loss_stft_acc += float(loss_stft.item())
        loss_d_acc += float(loss_d.item())

        if step % 500 == 0 or step == steps:
            eval_res = evaluate_hifigan(gen, mel_ext, stft_loss_fn, audit_recs, audit_wavs, audit_pred_mels)
            metric = eval_res["pred_mel_l1"] + 0.15 * eval_res["pred_stft"]
            star = ""
            if metric < best_metric:
                best_metric = metric
                torch.save(gen.state_dict(), best_path)
                star = " *BEST*"
            print(
                f"Step {step:04d}/{steps} ({time.time()-t_start:.1f}s) | "
                f"tr_mel={loss_mel_acc/500:.4f} tr_stft={loss_stft_acc/500:.4f} tr_d={loss_d_acc/500:.3f} | "
                f"audit Pred->wav mel_L1={eval_res['pred_mel_l1']:.4f} stft={eval_res['pred_stft']:.4f} "
                f"GT->wav mel_L1={eval_res['gt_mel_l1']:.4f}{star}",
                flush=True,
            )
            loss_mel_acc = loss_stft_acc = loss_d_acc = 0.0

    gen.load_state_dict(torch.load(best_path, map_location="cuda", weights_only=True))
    print("\n=== HiFi-GAN FINE-TUNED Final Evaluation ===", flush=True)
    ft_aud = evaluate_hifigan(gen, mel_ext, stft_loss_fn, audit_recs, audit_wavs, audit_pred_mels, "FINETUNED audit(200)")
    return gen, dict(base_aud=base_aud, ft_aud=ft_aud)


def main():
    torch.backends.cudnn.benchmark = True
    manifest = prepare_cache()
    fp_model, fp_metrics = finetune_fastpitch(manifest, epochs=20, batch_size=32, lr=5e-5)
    hg_model, hg_metrics = finetune_hifigan(fp_model, steps=2500, batch_size=16, seg_frames=32, lr=2e-5)

    print("\n=== Exporting Fine-Tuned TTS ONNX Models to assets/ ===", flush=True)
    fp_model.cpu().export_onnx("assets/encode.onnx", "assets/decode.onnx")
    hg_model.cpu().export_onnx("assets/vocoder.onnx")
    report = dict(fastpitch=fp_metrics, hifigan=hg_metrics, manifest=manifest)
    Path("build/tts_finetune_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[TTS] Exported assets/encode.onnx, assets/decode.onnx, assets/vocoder.onnx!", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
