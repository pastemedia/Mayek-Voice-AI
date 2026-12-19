"""Full GPU fine-tuning of 115M IndicConformer Manipuri ASR on NVIDIA RTX 3060.

Uses the exact leak-free train/selection/audit split from EVALUATION.md over all 3
SPRINGLab/IndicTTS_Manipuri parquet shards, trains IndicConformer-CTC with speed/noise
augmentation + SpecAugment + BF16 AMP + gradient checkpointing, exports FP32 ONNX,
quantizes to INT8, and lowers ConvInteger via tools/portable_asr.py -> assets/recognizer.onnx.
"""
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import onnx
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools.conformer_pt import IndicConformerCTC
from tools.nemo_features_pt import NeMoFeaturesGPU

SHARDS = [
    "build/data/train-00000-of-00003.parquet",
    "build/data/train-00001-of-00003.parquet",
    "build/data/train-00002-of-00003.parquet",
]
CACHE_DIR = Path("build/asr_cache")
CKPT_DIR = Path("build/asr_checkpoints")
SR = 16000
BLANK_ID = 256
NODE_EXE = r"C:\Program Files\nodejs\node.exe"


class SentencePieceVocab:
    """Exact encoder/decoder backed by assets/vocab.txt (256 pieces + blank=256)."""

    def __init__(self, vocab_path="assets/vocab.txt"):
        lines = Path(vocab_path).read_text(encoding="utf-8").strip().splitlines()
        self.id_to_piece = [l.split()[0] for l in lines]
        self.piece_to_id = {p: i for i, p in enumerate(self.id_to_piece) if i not in (0, BLANK_ID)}
        self.max_len = max(len(p) for p in self.piece_to_id)

    def encode(self, text):
        # Standard SentencePiece normalization: prefix with ▁ and replace spaces with ▁
        norm = "▁" + re.sub(r"\s+", "▁", text.strip())
        if norm == "▁":
            return []
        n = len(norm)
        # DP minimizing (token_count, sum_of_ids) -> prefers frequent subwords cleanly
        INF = (10**9, 10**9)
        dp = [INF] * (n + 1)
        back = [None] * (n + 1)
        dp[0] = (0, 0)
        for i in range(n):
            if dp[i] == INF:
                continue
            c0, s0 = dp[i]
            lim = min(n, i + self.max_len)
            for j in range(i + 1, lim + 1):
                sub = norm[i:j]
                tid = self.piece_to_id.get(sub)
                if tid is not None:
                    cand = (c0 + 1, s0 + tid)
                    if cand < dp[j]:
                        dp[j] = cand
                        back[j] = (i, tid)
        if dp[n] == INF:
            return []
        ids = []
        cur = n
        while cur > 0:
            prev, tid = back[cur]
            ids.append(tid)
            cur = prev
        ids.reverse()
        return ids

    def decode(self, ids):
        return "".join(self.id_to_piece[i] for i in ids if i not in (0, BLANK_ID)).replace("▁", " ").strip()

    def ctc_greedy(self, logprobs, length):
        # logprobs: [T, 257] numpy
        seq = logprobs[:length].argmax(axis=-1)
        ids = [int(k) for j, k in enumerate(seq) if k not in (0, BLANK_ID) and (j == 0 or seq[j - 1] != k)]
        return self.decode(ids)


def edit_distance(a, b):
    m, n = len(a), len(b)
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        cur = [i] + [0] * n
        ai = a[i - 1]
        for j in range(1, n + 1):
            cost = 0 if ai == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[n]


def bengali_to_mayek_batch(lines):
    script = r"""
const fs = require('node:fs'), vm = require('node:vm');
const {bengaliToMayek} = vm.runInNewContext(fs.readFileSync('ui/script.js','utf8') + ';({bengaliToMayek})');
const input = JSON.parse(fs.readFileSync(0,'utf8'));
const out = input.map(s => bengaliToMayek(s).replace(/[^\uABC0-\uABFF\s]/g, '').replace(/\s+/g,' ').trim());
process.stdout.write(JSON.stringify(out));
"""
    res = subprocess.run(
        [NODE_EXE, "-e", script],
        input=json.dumps(lines, ensure_ascii=False),
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=True,
    )
    return json.loads(res.stdout)


def norm_bengali(s):
    import unicodedata

    s = unicodedata.normalize("NFC", s)
    s = "".join(c if (c.isalnum() or c.isspace() or unicodedata.category(c).startswith(("L", "M", "N"))) else " " for c in s)
    return re.sub(r"\s+", " ", s).strip()


def _prep_asr_rg(args):
    s_idx, shard_path, g, mode, out_path = args
    out_p = Path(out_path)
    if out_p.exists():
        return s_idx, g, True
    rows = pq.ParquetFile(shard_path).read_row_group(g).to_pylist()
    items = []
    for row_i, r in enumerate(rows):
        txt = r["text"]
        if not txt or len(txt.strip()) < 2:
            continue
        raw = r["audio"]["bytes"]
        sha = hashlib.sha256(raw).hexdigest()
        y, sr = sf.read(io.BytesIO(raw), dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr != SR:
            g_cd = math.gcd(SR, sr)
            y = resample_poly(y, SR // g_cd, sr // g_cd).astype(np.float32)
        if len(y) < 3200 or len(y) > SR * 18:
            continue
        wav_i16 = np.clip(np.rint(y * 32767.0), -32768, 32767).astype(np.int16)
        items.append(
            dict(
                shard=s_idx,
                group=g,
                row_i=row_i,
                mode=mode,
                speaker=int(r["gender"]),
                ref_bn=txt,
                sha=sha,
                wav=wav_i16,
            )
        )
    tmp = out_p.with_suffix(".tmp.pt")
    torch.save(items, tmp)
    tmp.replace(out_p)
    return s_idx, g, False


def prepare_asr_cache():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    rg_dir = CACHE_DIR / "rg"
    rg_dir.mkdir(exist_ok=True)
    manifest_p = CACHE_DIR / "manifest.pt"
    if manifest_p.exists():
        print("[ASR] Found existing cache manifest:", manifest_p, flush=True)
        return torch.load(manifest_p, weights_only=False)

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
        print(f"[ASR] GPU resampling {len(todo)}/{len(jobs)} row groups to 16 kHz...", flush=True)
        t0 = time.time()
        resamplers = {}
        for done, (s_idx, shard_path, g, mode, out_path) in enumerate(todo, 1):
            out_p = Path(out_path)
            if out_p.exists():
                continue
            rows = pq.ParquetFile(shard_path).read_row_group(g).to_pylist()
            items = []
            with torch.no_grad():
                for row_i, r in enumerate(rows):
                    txt = r["text"]
                    if not txt or len(txt.strip()) < 2:
                        continue
                    raw = r["audio"]["bytes"]
                    sha = hashlib.sha256(raw).hexdigest()
                    y, sr = sf.read(io.BytesIO(raw), dtype="float32")
                    if y.ndim > 1:
                        y = y.mean(axis=1)
                    if sr != SR:
                        if sr not in resamplers:
                            resamplers[sr] = torchaudio.transforms.Resample(orig_freq=sr, new_freq=SR).cuda()
                        y = resamplers[sr](torch.from_numpy(y).cuda()).cpu().numpy()
                    if len(y) < 3200 or len(y) > SR * 18:
                        continue
                    wav_i16 = np.clip(np.rint(y * 32767.0), -32768, 32767).astype(np.int16)
                    items.append(
                        dict(
                            shard=s_idx,
                            group=g,
                            row_i=row_i,
                            mode=mode,
                            speaker=int(r["gender"]),
                            ref_bn=txt,
                            sha=sha,
                            wav=wav_i16,
                        )
                    )
            tmp = out_p.with_suffix(".tmp.pt")
            torch.save(items, tmp)
            tmp.replace(out_p)
            if done % 25 == 0 or done == len(todo):
                print(f"  GPU prepared {done}/{len(todo)} row groups ({time.time()-t0:.1f}s)", flush=True)

    audit_raw, val_raw, train_raw = [], [], []
    for _, _, _, mode, p in jobs:
        for it in torch.load(p, weights_only=False):
            if mode == "audit":
                audit_raw.append(it)
            elif mode == "test":
                if it["row_i"] >= 50:
                    val_raw.append(it)
                else:
                    train_raw.append(it)
            else:
                train_raw.append(it)

    held_norm = {norm_bengali(x["ref_bn"]) for x in audit_raw} | {norm_bengali(x["ref_bn"]) for x in val_raw}
    held_shas = {x["sha"] for x in audit_raw} | {x["sha"] for x in val_raw}
    seen_shas = set(held_shas)
    clean_train = []
    for it in train_raw:
        if norm_bengali(it["ref_bn"]) in held_norm or it["sha"] in seen_shas:
            continue
        seen_shas.add(it["sha"])
        clean_train.append(it)

    vocab = SentencePieceVocab("assets/vocab.txt")

    def finalize(name, items):
        mni_texts = bengali_to_mayek_batch([x["ref_bn"] for x in items])
        out = []
        for it, mni in zip(items, mni_texts):
            if not mni:
                continue
            toks = vocab.encode(mni)
            if not toks:
                continue
            # Ensure CTC feasible: output frames ((N//160 + 1 + 3)//4) > len(toks)
            out_frames = ((len(it["wav"]) // 160 + 1) + 3) // 4
            if out_frames <= len(toks) + 1:
                continue
            out.append(
                dict(
                    speaker=it["speaker"],
                    ref_bn=it["ref_bn"],
                    ref_mni=mni,
                    tokens=np.array(toks, dtype=np.int16),
                    wav=it["wav"],
                )
            )
        torch.save(out, CACHE_DIR / f"split_{name}.pt")
        return len(out)

    n_tr = finalize("train", clean_train)
    n_va = finalize("val", val_raw)
    n_au = finalize("audit", audit_raw)
    print(f"[ASR] Clean leak-free splits ready: train={n_tr}, val={n_va}, audit={n_au}", flush=True)
    manifest = dict(n_train=n_tr, n_val=n_va, n_audit=n_au)
    torch.save(manifest, manifest_p)
    return manifest


class ASRDataset(Dataset):
    def __init__(self, records, augment=False):
        self.records = records
        self.augment = augment

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        wav = r["wav"].astype(np.float32) / 32768.0
        if self.augment:
            # Speed perturbation 0.92x - 1.08x (50% prob)
            if np.random.rand() < 0.5:
                rate = float(np.random.uniform(0.92, 1.08))
                new_len = max(1600, int(round(len(wav) / rate)))
                if new_len < SR * 18:
                    xp = np.linspace(0.0, 1.0, len(wav), dtype=np.float32)
                    xnew = np.linspace(0.0, 1.0, new_len, dtype=np.float32)
                    wav = np.interp(xnew, xp, wav).astype(np.float32)
            # Random gain 0.65x - 1.35x
            wav = wav * float(np.random.uniform(0.65, 1.35))
            # Subtle background noise (40% prob, SNR ~22-36 dB)
            if np.random.rand() < 0.4:
                rms = float(np.sqrt(np.mean(wav * wav) + 1e-8))
                snr_db = float(np.random.uniform(22.0, 36.0))
                noise_std = rms / (10.0 ** (snr_db / 20.0))
                wav = wav + np.random.randn(len(wav)).astype(np.float32) * noise_std
            wav = np.clip(wav, -1.0, 1.0)
        toks = torch.from_numpy(r["tokens"].astype(np.int64))
        return torch.from_numpy(wav), toks


def collate_asr(batch):
    B = len(batch)
    wav_lens = torch.tensor([len(x[0]) for x in batch], dtype=torch.long)
    tok_lens = torch.tensor([len(x[1]) for x in batch], dtype=torch.long)
    max_w = int(wav_lens.max())
    wavs = torch.zeros(B, max_w, dtype=torch.float32)
    targets = torch.cat([x[1] for x in batch], dim=0)
    for i, (w, _) in enumerate(batch):
        wavs[i, : len(w)] = w
    return wavs, wav_lens, targets, tok_lens


def spec_augment(feats, feat_lens, freq_masks=2, max_f=12, time_masks=2, max_t_ratio=0.12):
    # feats: [B, 80, T]
    B, Fdim, T = feats.shape
    out = feats.clone()
    for b in range(B):
        tb = int(feat_lens[b])
        for _ in range(freq_masks):
            f = int(torch.randint(0, max_f + 1, (1,)).item())
            if f > 0:
                f0 = int(torch.randint(0, Fdim - f + 1, (1,)).item())
                out[b, f0 : f0 + f, :tb] = 0.0
        max_t = max(1, min(30, int(tb * max_t_ratio)))
        for _ in range(time_masks):
            t = int(torch.randint(0, max_t + 1, (1,)).item())
            if t > 0 and tb > t:
                t0 = int(torch.randint(0, tb - t + 1, (1,)).item())
                out[b, :, t0 : t0 + t] = 0.0
    return out


@torch.no_grad()
def evaluate_asr(model, feat_ext, vocab, records, label=""):
    model.eval()
    loader = DataLoader(ASRDataset(records, augment=False), batch_size=16, shuffle=False, collate_fn=collate_asr)
    hyps = []
    for wavs, wav_lens, _, _ in loader:
        wavs = wavs.cuda()
        wav_lens = wav_lens.cuda()
        feats, feat_lens = feat_ext(wavs, wav_lens)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logp = model(feats, feat_lens)
        logp_np = logp.float().cpu().numpy()
        out_lens = ((feat_lens.cpu().numpy() + 3) // 4).astype(int)
        for b in range(len(out_lens)):
            hyps.append(vocab.ctc_greedy(logp_np[b], out_lens[b]))

    w_err, w_tot, c_err, c_tot = 0, 0, 0, 0
    for r, h in zip(records, hyps):
        ref_m = r["ref_mni"]
        w_err += edit_distance(ref_m.split(), h.split())
        w_tot += len(ref_m.split())
        c_err += edit_distance(list(ref_m), list(h))
        c_tot += len(ref_m)
    res = dict(
        mni_wer=100.0 * w_err / max(w_tot, 1),
        mni_cer=100.0 * c_err / max(c_tot, 1),
        w_err=w_err,
        w_tot=w_tot,
        c_err=c_err,
        c_tot=c_tot,
    )
    if label:
        print(
            f"[ASR {label}] Mayek WER={res['mni_wer']:.2f}% ({w_err}/{w_tot}) | "
            f"Mayek CER={res['mni_cer']:.2f}% ({c_err}/{c_tot})",
            flush=True,
        )
    return res, hyps


def export_and_quantize_asr(model):
    from onnxruntime.quantization import quantize_dynamic, QuantType

    fp32_dir = Path("build/asr_finetuned_fp32")
    fp32_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = fp32_dir / "model.onnx"
    int8_path = Path("build/model.int8.onnx")

    model = model.cpu().eval()
    model.gradient_checkpointing = False
    dummy_x = torch.randn(1, 80, 160, dtype=torch.float32)
    dummy_l = torch.tensor([160], dtype=torch.int64)
    print("[ASR] Exporting fine-tuned FP32 ONNX...", flush=True)
    torch.onnx.export(
        model,
        (dummy_x, dummy_l),
        str(fp32_path),
        input_names=["audio_signal", "length"],
        output_names=["logprobs"],
        opset_version=17,
        dynamic_axes={
            "audio_signal": {0: "batch_size", 2: "time"},
            "length": {0: "batch_size"},
            "logprobs": {0: "batch_size", 1: "out_time"},
        },
        dynamo=False,
    )
    print("[ASR] Quantizing fine-tuned ONNX to per-channel INT8 (keeping pre_encode & ctc_decoder FP32)...", flush=True)
    m_fp32 = onnx.load(str(fp32_path))
    exclude = [n.name for n in m_fp32.graph.node if any(k in n.name for k in ["ctc_decoder", "pre_encode"])]
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
        per_channel=True,
        reduce_range=False,
        nodes_to_exclude=exclude,
        op_types_to_quantize=["MatMul", "Conv"],
    )
    print("[ASR] Lowering ConvInteger via tools/portable_asr.py -> assets/recognizer.onnx...", flush=True)
    subprocess.run([sys.executable, "tools/portable_asr.py"], check=True)
    sz_mb = Path("assets/recognizer.onnx").stat().st_size / (1024 * 1024)
    print(f"[ASR] Ready! assets/recognizer.onnx size = {sz_mb:.1f} MB", flush=True)


def main():
    torch.backends.cudnn.benchmark = True
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = prepare_asr_cache()

    train_recs = torch.load(CACHE_DIR / "split_train.pt", weights_only=False)
    val_recs = torch.load(CACHE_DIR / "split_val.pt", weights_only=False)
    audit_recs = torch.load(CACHE_DIR / "split_audit.pt", weights_only=False)

    vocab = SentencePieceVocab("assets/vocab.txt")
    feat_ext = NeMoFeaturesGPU("assets/features.onnx").cuda().eval()
    model = IndicConformerCTC.from_onnx("build/asr_fp32/model.onnx", dropout=0.1).cuda()
    model.gradient_checkpointing = True

    print("\n=== IndicConformer ASR BASELINE Evaluation ===", flush=True)
    base_val, _ = evaluate_asr(model, feat_ext, vocab, val_recs, "BASE val(100)")
    base_aud, _ = evaluate_asr(model, feat_ext, vocab, audit_recs, "BASE audit(200)")

    epochs = 8
    batch_size = 12
    accum_steps = 3  # effective batch size 36
    lr = 4e-5
    train_loader = DataLoader(
        ASRDataset(train_recs, augment=True),
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        collate_fn=collate_asr,
        drop_last=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=1e-3)
    steps_per_epoch = len(train_loader) // accum_steps
    total_steps = epochs * steps_per_epoch
    warmup_steps = min(300, total_steps // 10)

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ctc_loss_fn = nn.CTCLoss(blank=BLANK_ID, zero_infinity=True)
    best_path = CKPT_DIR / "conformer_best.pt"
    best_wer = float("inf")

    print(
        f"\n=== Fine-Tuning 115M IndicConformer on RTX 3060 "
        f"({epochs} epochs, {total_steps} opt steps, eff_bs={batch_size*accum_steps}) ===",
        flush=True,
    )
    t_start = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        ep_loss, n_micro, opt_step = 0.0, 0, 0
        t_ep = time.time()
        for step_i, (wavs, wav_lens, targets, tok_lens) in enumerate(train_loader, 1):
            wavs = wavs.cuda(non_blocking=True)
            wav_lens = wav_lens.cuda(non_blocking=True)
            targets = targets.cuda(non_blocking=True)
            tok_lens = tok_lens.cuda(non_blocking=True)

            feats, feat_lens = feat_ext(wavs, wav_lens)
            feats = spec_augment(feats, feat_lens)
            out_lens = (feat_lens + 3) // 4

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logp = model(feats, feat_lens)  # [B, T, 257]
            # CTC loss in FP32 for numerical stability
            loss = ctc_loss_fn(logp.float().transpose(0, 1), targets, out_lens, tok_lens)
            if not torch.isfinite(loss):
                continue
            (loss / accum_steps).backward()
            ep_loss += float(loss.item())
            n_micro += 1

            if step_i % accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

        val_res, _ = evaluate_asr(model, feat_ext, vocab, val_recs)
        aud_res, _ = evaluate_asr(model, feat_ext, vocab, audit_recs)
        star = ""
        if val_res["mni_wer"] < best_wer:
            best_wer = val_res["mni_wer"]
            torch.save(dict(model=model.state_dict(), val=val_res, audit=aud_res, epoch=ep), best_path)
            star = " *BEST*"
        print(
            f"Epoch {ep:02d}/{epochs} ({time.time()-t_ep:.1f}s, lr={scheduler.get_last_lr()[0]:.2e}) | "
            f"ctc_loss={ep_loss/max(n_micro,1):.4f} | "
            f"val(100) WER={val_res['mni_wer']:.2f}% CER={val_res['mni_cer']:.2f}% | "
            f"audit(200) WER={aud_res['mni_wer']:.2f}% CER={aud_res['mni_cer']:.2f}%{star}",
            flush=True,
        )

    print(f"[ASR] Training finished in {(time.time()-t_start)/60:.1f} min.", flush=True)
    best = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best["model"])
    print("\n=== IndicConformer ASR FINE-TUNED Final Evaluation ===", flush=True)
    ft_val, _ = evaluate_asr(model, feat_ext, vocab, val_recs, "FINETUNED val(100)")
    ft_aud, _ = evaluate_asr(model, feat_ext, vocab, audit_recs, "FINETUNED audit(200)")

    export_and_quantize_asr(model)

    report = dict(base_val=base_val, base_aud=base_aud, ft_val=ft_val, ft_aud=ft_aud, manifest=manifest, best_epoch=best["epoch"])
    Path("build/asr_finetune_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
