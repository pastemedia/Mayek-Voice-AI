"""Exact PyTorch GPU implementation of assets/features.onnx (NeMo 80-bin mel features)."""
import numpy as np
import onnx
from onnx import numpy_helper as NH
import torch
import torch.nn as nn
import torch.nn.functional as F


class NeMoFeaturesGPU(nn.Module):
    def __init__(self, onnx_path="assets/features.onnx"):
        super().__init__()
        m = onnx.load(str(onnx_path))
        inits = {i.name: NH.to_array(i) for i in m.graph.initializer}
        self.preemph = float(inits["preemph_7_cast"])
        self.n_fft = int(inits["n_fft"])
        self.hop_length = int(inits["hop_length_cast"])
        self.log_zero_guard = float(inits["log_zero_guard_value_cast"])
        self.register_buffer("window", torch.from_numpy(inits["window"].astype(np.float32)))  # [512]
        self.register_buffer("filters", torch.from_numpy(inits["filters_cast"].astype(np.float32)))  # [257, 80]

    @torch.no_grad()
    def forward(self, waveforms, waveforms_lens):
        # waveforms: [B, N] float32, waveforms_lens: [B] int64
        B, N = waveforms.shape
        device = waveforms.device
        # Preemphasis: x[0] unchanged, x[t] = x[t] - preemph * x[t-1], zero past waveforms_lens
        x = torch.cat([waveforms[:, :1], waveforms[:, 1:] - self.preemph * waveforms[:, :-1]], dim=1)
        t_idx = torch.arange(N, device=device).unsqueeze(0)
        x = x.masked_fill(t_idx >= waveforms_lens.unsqueeze(1), 0.0)

        # Zero-pad 256 on each side (matches Pad n6 constant=0 in assets/features.onnx)
        stft = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window,
            center=True,
            pad_mode="constant",
            return_complex=True,
        )
        power = stft.real.pow(2) + stft.imag.pow(2)  # [B, 257, T]
        mel = torch.matmul(power.transpose(1, 2), self.filters).transpose(1, 2)  # [B, 80, T]
        log_mel = torch.log(mel + self.log_zero_guard)

        feat_lens = torch.div(waveforms_lens, self.hop_length, rounding_mode="floor")
        T = log_mel.size(2)
        mask = torch.arange(T, device=device).unsqueeze(0) < feat_lens.unsqueeze(1)  # [B, T]
        mask_f = mask.unsqueeze(1).float()  # [B, 1, T]
        log_mel = log_mel * mask_f

        denom = feat_lens.float().view(B, 1, 1).clamp(min=1.0)
        mean = log_mel.sum(dim=2, keepdim=True) / denom
        diff = (log_mel - mean) * mask_f
        var = (diff * diff).sum(dim=2, keepdim=True) / (denom - 1.0).clamp(min=1.0)
        std = torch.sqrt(var) + 1e-5
        feats = ((log_mel - mean) / std) * mask_f
        return feats, feat_lens


if __name__ == "__main__":
    import onnxruntime as ort

    sess = ort.InferenceSession("assets/features.onnx", providers=["CPUExecutionProvider"])
    mod = NeMoFeaturesGPU("assets/features.onnx").cuda().eval()
    rng = np.random.default_rng(7)
    wav = rng.standard_normal((2, 32000)).astype(np.float32) * 0.1
    lens = np.array([32000, 21345], dtype=np.int64)
    wav[1, 21345:] = 0.0
    ort_f, ort_l = sess.run(None, {"waveforms": wav, "waveforms_lens": lens})
    pt_f, pt_l = mod(torch.from_numpy(wav).cuda(), torch.from_numpy(lens).cuda())
    pt_f = pt_f.cpu().numpy()
    pt_l = pt_l.cpu().numpy()
    print("Lens match:", np.array_equal(ort_l, pt_l), ort_l, pt_l)
    d0 = np.max(np.abs(ort_f[0, :, : ort_l[0]] - pt_f[0, :, : ort_l[0]]))
    d1 = np.max(np.abs(ort_f[1, :, : ort_l[1]] - pt_f[1, :, : ort_l[1]]))
    print(f"Max abs diff: sample0={d0:.6f}, sample1={d1:.6f}")
    assert np.array_equal(ort_l, pt_l) and d0 < 1e-4 and d1 < 1e-4
    print("EXACT NEMO FEATURES PARITY VERIFIED!")
