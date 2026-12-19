"""Exact PyTorch FastPitch (with Aligner + MAS) and HiFi-GAN (Generator + MPD/MSD Discriminators)."""
import math
import numpy as np
from numba import njit
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import weight_norm, spectral_norm, remove_weight_norm


class FFTransformerBlock(nn.Module):
    """Exact match to Coqui TTS FFTransformerBlock used in AI4Bharat Indic-TTS FastPitch."""

    def __init__(self, d_model=512, d_ff=1024, kernel_size=3, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.self_attn = nn.MultiheadAttention(d_model, num_heads=1, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size=kernel_size, padding=kernel_size // 2)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size=kernel_size, padding=kernel_size // 2)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, key_padding_mask=None):
        # x: [B, T, 512]; key_padding_mask: [B, T] bool (True = padded)
        # Note: tools/export.py uses `x + z + z` matching Coqui TTS's trained checkpoint residual.
        q, k, v = F.linear(x, self.self_attn.in_proj_weight, self.self_attn.in_proj_bias).chunk(3, dim=-1)
        scores = torch.matmul(q / math.sqrt(self.d_model), k.transpose(1, 2))
        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask.unsqueeze(1), -1e4)
        attn = torch.softmax(scores, dim=-1)
        if key_padding_mask is not None:
            attn = attn.masked_fill(key_padding_mask.unsqueeze(1), 0.0)
        attn = self.dropout(attn)
        z = torch.matmul(attn, v)
        z = F.linear(z, self.self_attn.out_proj.weight, self.self_attn.out_proj.bias)
        z = self.dropout(z)
        x = self.norm1(x + z + z)
        y = self.conv2(self.dropout(F.relu(self.conv1(x.transpose(1, 2)))))
        y = self.dropout(y).transpose(1, 2)
        x = self.norm2(x + y)
        if key_padding_mask is not None:
            x = x.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)
        return x


class PredictorLayerNorm(nn.Module):
    """Exact match to Coqui TTS LayerNorm with gamma/beta shape [1, C, 1] and eps=1e-4."""

    def __init__(self, channels=256, eps=1e-4):
        super().__init__()
        self.channels = channels
        self.gamma = nn.Parameter(torch.ones(1, channels, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1))
        self.eps = eps

    def forward(self, x):
        # x: [B, C, T]
        x = F.layer_norm(x.transpose(1, 2), (self.channels,), self.gamma.flatten(), self.beta.flatten(), self.eps)
        return x.transpose(1, 2)


class TemporalPredictor(nn.Module):
    def __init__(self, in_ch=512, hidden_ch=256, kernel_size=3, dropout=0.1):
        super().__init__()
        self.conv_1 = nn.Conv1d(in_ch, hidden_ch, kernel_size=kernel_size, padding=kernel_size // 2)
        self.norm_1 = PredictorLayerNorm(hidden_ch)
        self.conv_2 = nn.Conv1d(hidden_ch, hidden_ch, kernel_size=kernel_size, padding=kernel_size // 2)
        self.norm_2 = PredictorLayerNorm(hidden_ch)
        self.proj = nn.Conv1d(hidden_ch, 1, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # x: [B, C, T], mask: [B, 1, T] float (1 = valid, 0 = pad)
        if mask is not None:
            x = x * mask
        x = self.dropout(self.norm_1(F.relu(self.conv_1(x))))
        if mask is not None:
            x = x * mask
        x = self.dropout(self.norm_2(F.relu(self.conv_2(x))))
        if mask is not None:
            x = x * mask
        out = self.proj(x)
        if mask is not None:
            out = out * mask
        return out


class AlignmentNetwork(nn.Module):
    """Exact match to Coqui TTS AlignmentNetwork in AI4Bharat FastPitch."""

    def __init__(self):
        super().__init__()
        self.key_layer = nn.Sequential(
            nn.Conv1d(512, 1024, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(1024, 80, kernel_size=1),
        )
        self.query_layer = nn.Sequential(
            nn.Conv1d(80, 160, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(160, 80, kernel_size=1),
            nn.ReLU(),
            nn.Conv1d(80, 80, kernel_size=1),
        )

    def forward(self, queries, keys, mask=None):
        # queries (mel): [B, 80, T_mel], keys (text emb): [B, 512, T_txt], mask: [B, T_txt, 1] bool (True=valid)
        k = self.key_layer(keys)  # [B, 80, T_txt]
        q = self.query_layer(queries)  # [B, 80, T_mel]
        # Squared L2 distance: [B, T_mel, T_txt]
        dist = ((q.transpose(1, 2).unsqueeze(2) - k.transpose(1, 2).unsqueeze(1)) ** 2).sum(dim=-1)
        attn_logprob = -0.0005 * dist  # [B, T_mel, T_txt]
        if mask is not None:
            attn_logprob = attn_logprob.masked_fill(~mask.transpose(1, 2), -1e9)
        return attn_logprob


@njit(cache=True)
def monotonic_alignment_search(log_prob):
    """Numba-JIT Viterbi monotonic alignment search for a [T_mel, T_txt] log_prob array."""
    T, S = log_prob.shape
    Q = np.full((T, S), -1e18, dtype=np.float64)
    Q[0, 0] = log_prob[0, 0]
    for t in range(1, T):
        hi = S if S < t + 1 else t + 1
        lo = S - (T - t)
        if lo < 0:
            lo = 0
        for s in range(lo, hi):
            prev = Q[t - 1, s]
            if s > 0 and Q[t - 1, s - 1] > prev:
                prev = Q[t - 1, s - 1]
            Q[t, s] = prev + log_prob[t, s]
    path = np.zeros(T, dtype=np.int32)
    s = S - 1
    for t in range(T - 1, -1, -1):
        path[t] = s
        if t > 0 and s > 0 and Q[t - 1, s - 1] > Q[t - 1, s]:
            s -= 1
    durations = np.zeros(S, dtype=np.int32)
    for t in range(T):
        durations[path[t]] += 1
    return durations, path


class FastPitchModel(nn.Module):
    def __init__(self, num_chars=114, num_speakers=2, d_model=512, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.emb = nn.Embedding(num_chars, d_model)
        self.emb_g = nn.Embedding(num_speakers, d_model)
        self.encoder_layers = nn.ModuleList([FFTransformerBlock(d_model, 1024, 3, dropout) for _ in range(6)])
        self.duration_predictor = TemporalPredictor(d_model, 256, 3, dropout)
        self.pitch_predictor = TemporalPredictor(d_model, 256, 3, dropout)
        self.pitch_emb = nn.Conv1d(1, d_model, kernel_size=3, padding=1)
        self.register_buffer("pos_pe", torch.zeros(1, d_model, 5000))
        self.decoder_layers = nn.ModuleList([FFTransformerBlock(d_model, 1024, 3, dropout) for _ in range(6)])
        self.postnet = nn.Conv1d(d_model, 80, kernel_size=1)
        self.aligner = AlignmentNetwork()

    def encode_text(self, tokens, speaker, tok_pad_mask=None):
        # tokens: [B, L], speaker: [B], tok_pad_mask: [B, L] bool (True = pad)
        x = self.emb(tokens)
        if tok_pad_mask is not None:
            x = x.masked_fill(tok_pad_mask.unsqueeze(-1), 0.0)
        for layer in self.encoder_layers:
            x = layer(x, key_padding_mask=tok_pad_mask)
        x = x.transpose(1, 2)  # [B, 512, L]
        x = x + self.emb_g(speaker).unsqueeze(-1)
        valid_mask = None if tok_pad_mask is None else (~tok_pad_mask).float().unsqueeze(1)
        log_dur = self.duration_predictor(x, valid_mask)  # [B, 1, L]
        pitch_pred = self.pitch_predictor(x, valid_mask)  # [B, 1, L]
        return x, log_dur, pitch_pred, valid_mask

    def decode_frames(self, frames, mel_pad_mask=None):
        # frames: [B, T_mel, 512], mel_pad_mask: [B, T_mel] bool (True = pad)
        T = frames.size(1)
        x = frames * math.sqrt(self.d_model) + self.pos_pe[:, :, :T].transpose(1, 2)
        if mel_pad_mask is not None:
            x = x.masked_fill(mel_pad_mask.unsqueeze(-1), 0.0)
        for layer in self.decoder_layers:
            x = layer(x, key_padding_mask=mel_pad_mask)
        mel = self.postnet(x.transpose(1, 2))  # [B, 80, T_mel]
        if mel_pad_mask is not None:
            mel = mel.masked_fill(mel_pad_mask.unsqueeze(1), 0.0)
        return mel

    @staticmethod
    def length_regulate(x, durations, max_len=None):
        # x: [B, L, D], durations: [B, L] int
        B, L, D = x.shape
        out_list = []
        lengths = []
        for b in range(B):
            d = durations[b].clamp(min=0)
            rep = torch.repeat_interleave(x[b], d, dim=0)
            lengths.append(rep.size(0))
            out_list.append(rep)
        T = max_len if max_len is not None else max(lengths)
        out = x.new_zeros(B, T, D)
        for b, rep in enumerate(out_list):
            n = min(rep.size(0), T)
            out[b, :n] = rep[:n]
        return out, torch.tensor(lengths, device=x.device, dtype=torch.long)

    def forward_train(self, tokens, tok_lens, speaker, mel_gt, mel_lens, dur_gt, pitch_gt):
        B, L = tokens.shape
        T = mel_gt.size(2)
        tok_pad = torch.arange(L, device=tokens.device).unsqueeze(0) >= tok_lens.unsqueeze(1)
        mel_pad = torch.arange(T, device=tokens.device).unsqueeze(0) >= mel_lens.unsqueeze(1)
        x, log_dur_pred, pitch_pred, valid_mask = self.encode_text(tokens, speaker, tok_pad)
        # Use teacher-forced pitch + durations during training (with small pitch pred mix for exposure bias reduction)
        use_pitch = pitch_gt.unsqueeze(1) * valid_mask
        x_cond = (x + self.pitch_emb(use_pitch) * valid_mask).transpose(1, 2)  # [B, L, 512]
        frames, _ = self.length_regulate(x_cond, dur_gt, max_len=T)
        mel_pred = self.decode_frames(frames, mel_pad)
        return mel_pred, log_dur_pred.squeeze(1), pitch_pred.squeeze(1), tok_pad, mel_pad

    def load_coqui_checkpoint(self, ckpt_path):
        data = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        w = data["model"]
        with torch.no_grad():
            self.emb.weight.copy_(w["emb.weight"])
            self.emb_g.weight.copy_(w["emb_g.weight"])
            self.pos_pe.copy_(w["pos_encoder.pe"])
            for i, layer in enumerate(self.encoder_layers):
                p = f"encoder.encoder.fft_layers.{i}."
                layer.self_attn.in_proj_weight.copy_(w[p + "self_attn.in_proj_weight"])
                layer.self_attn.in_proj_bias.copy_(w[p + "self_attn.in_proj_bias"])
                layer.self_attn.out_proj.weight.copy_(w[p + "self_attn.out_proj.weight"])
                layer.self_attn.out_proj.bias.copy_(w[p + "self_attn.out_proj.bias"])
                layer.norm1.weight.copy_(w[p + "norm1.weight"])
                layer.norm1.bias.copy_(w[p + "norm1.bias"])
                layer.conv1.weight.copy_(w[p + "conv1.weight"])
                layer.conv1.bias.copy_(w[p + "conv1.bias"])
                layer.conv2.weight.copy_(w[p + "conv2.weight"])
                layer.conv2.bias.copy_(w[p + "conv2.bias"])
                layer.norm2.weight.copy_(w[p + "norm2.weight"])
                layer.norm2.bias.copy_(w[p + "norm2.bias"])
            for name, mod in [("duration_predictor", self.duration_predictor), ("pitch_predictor", self.pitch_predictor)]:
                mod.conv_1.weight.copy_(w[f"{name}.conv_1.weight"])
                mod.conv_1.bias.copy_(w[f"{name}.conv_1.bias"])
                mod.norm_1.gamma.copy_(w[f"{name}.norm_1.gamma"])
                mod.norm_1.beta.copy_(w[f"{name}.norm_1.beta"])
                mod.conv_2.weight.copy_(w[f"{name}.conv_2.weight"])
                mod.conv_2.bias.copy_(w[f"{name}.conv_2.bias"])
                mod.norm_2.gamma.copy_(w[f"{name}.norm_2.gamma"])
                mod.norm_2.beta.copy_(w[f"{name}.norm_2.beta"])
                mod.proj.weight.copy_(w[f"{name}.proj.weight"])
                mod.proj.bias.copy_(w[f"{name}.proj.bias"])
            self.pitch_emb.weight.copy_(w["pitch_emb.weight"])
            self.pitch_emb.bias.copy_(w["pitch_emb.bias"])
            for i, layer in enumerate(self.decoder_layers):
                p = f"decoder.decoder.transformer_block.fft_layers.{i}."
                layer.self_attn.in_proj_weight.copy_(w[p + "self_attn.in_proj_weight"])
                layer.self_attn.in_proj_bias.copy_(w[p + "self_attn.in_proj_bias"])
                layer.self_attn.out_proj.weight.copy_(w[p + "self_attn.out_proj.weight"])
                layer.self_attn.out_proj.bias.copy_(w[p + "self_attn.out_proj.bias"])
                layer.norm1.weight.copy_(w[p + "norm1.weight"])
                layer.norm1.bias.copy_(w[p + "norm1.bias"])
                layer.conv1.weight.copy_(w[p + "conv1.weight"])
                layer.conv1.bias.copy_(w[p + "conv1.bias"])
                layer.conv2.weight.copy_(w[p + "conv2.weight"])
                layer.conv2.bias.copy_(w[p + "conv2.bias"])
                layer.norm2.weight.copy_(w[p + "norm2.weight"])
                layer.norm2.bias.copy_(w[p + "norm2.bias"])
            self.postnet.weight.copy_(w["decoder.decoder.postnet.weight"])
            self.postnet.bias.copy_(w["decoder.decoder.postnet.bias"])
            self.aligner.key_layer[0].weight.copy_(w["aligner.key_layer.0.weight"])
            self.aligner.key_layer[0].bias.copy_(w["aligner.key_layer.0.bias"])
            self.aligner.key_layer[2].weight.copy_(w["aligner.key_layer.2.weight"])
            self.aligner.key_layer[2].bias.copy_(w["aligner.key_layer.2.bias"])
            self.aligner.query_layer[0].weight.copy_(w["aligner.query_layer.0.weight"])
            self.aligner.query_layer[0].bias.copy_(w["aligner.query_layer.0.bias"])
            self.aligner.query_layer[2].weight.copy_(w["aligner.query_layer.2.weight"])
            self.aligner.query_layer[2].bias.copy_(w["aligner.query_layer.2.bias"])
            self.aligner.query_layer[4].weight.copy_(w["aligner.query_layer.4.weight"])
            self.aligner.query_layer[4].bias.copy_(w["aligner.query_layer.4.bias"])
        return data

    def export_onnx(self, encode_path, decode_path):
        """Export directly to Mayek Voice AI app format (supports variable-length pitch offset curve)."""
        self.cpu().eval()

        class EncodeWrapper(nn.Module):
            def __init__(self, model):
                super().__init__()
                self.model = model

            def forward(self, tokens, speaker, pitch):
                x, log_dur, pitch_pred, _ = self.model.encode_text(tokens, speaker, None)
                dur = torch.exp(log_dur) - 1.0
                # Mayek Voice AI v0.4.0 contract: pitch is [1] or [L] centered at 1.0; add (pitch - 1.0)
                pitch_adj = pitch_pred + (pitch - 1.0)
                feats = (x + self.model.pitch_emb(pitch_adj)).transpose(1, 2)
                return feats, dur

        class DecodeWrapper(nn.Module):
            def __init__(self, model):
                super().__init__()
                self.model = model

            def forward(self, frames):
                return self.model.decode_frames(frames, None)

        enc_in = (
            torch.tensor([[4, 5, 6, 7]], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
            torch.ones(4, dtype=torch.float32),
        )
        with torch.no_grad():
            torch.onnx.export(
                EncodeWrapper(self).eval(),
                enc_in,
                str(encode_path),
                input_names=["tokens", "speaker", "pitch"],
                output_names=["features", "duration"],
                opset_version=17,
                dynamic_axes={
                    "tokens": {1: "n_tokens"},
                    "pitch": {0: "pitch_steps"},
                    "features": {1: "n_features"},
                    "duration": {2: "n_duration"},
                },
                dynamo=False,
            )
            torch.onnx.export(
                DecodeWrapper(self).eval(),
                (torch.randn(1, 100, 512),),
                str(decode_path),
                input_names=["frames"],
                output_names=["mel"],
                opset_version=17,
                dynamic_axes={"frames": {1: "n_frames"}, "mel": {2: "n_mel"}},
                dynamo=False,
            )


class ResBlock1(nn.Module):
    def __init__(self, channels, kernel_size=3, dilations=(1, 3, 5)):
        super().__init__()
        self.convs1 = nn.ModuleList(
            [
                weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=d, padding=(kernel_size * d - d) // 2))
                for d in dilations
            ]
        )
        self.convs2 = nn.ModuleList(
            [
                weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=1, padding=(kernel_size - 1) // 2))
                for _ in dilations
            ]
        )

    def forward(self, x):
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = F.leaky_relu(x, 0.1)
            xt = c1(xt)
            xt = F.leaky_relu(xt, 0.1)
            xt = c2(xt)
            x = x + xt
        return x

    def remove_weight_norm(self):
        for l in self.convs1:
            remove_weight_norm(l)
        for l in self.convs2:
            remove_weight_norm(l)


class HiFiGANGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_pre = weight_norm(nn.Conv1d(80, 512, 7, 1, padding=3))
        upsample_rates = [8, 8, 2, 2]
        upsample_kernels = [16, 16, 4, 4]
        resblock_kernels = [3, 7, 11]
        self.ups = nn.ModuleList()
        ch = 512
        for u, k in zip(upsample_rates, upsample_kernels):
            self.ups.append(weight_norm(nn.ConvTranspose1d(ch, ch // 2, k, u, padding=(k - u) // 2)))
            ch //= 2
        self.resblocks = nn.ModuleList()
        ch = 512
        for _ in upsample_rates:
            ch //= 2
            for k in resblock_kernels:
                self.resblocks.append(ResBlock1(ch, k, (1, 3, 5)))
        self.conv_post = weight_norm(nn.Conv1d(ch, 1, 7, 1, padding=3))

    def forward(self, mel, pad_edges=False):
        if pad_edges:
            mel = F.pad(mel, (5, 5), mode="replicate")
        x = self.conv_pre(mel)
        for i, up in enumerate(self.ups):
            x = F.leaky_relu(x, 0.1)
            x = up(x)
            xs = 0
            for j in range(3):
                xs = xs + self.resblocks[i * 3 + j](x)
            x = xs / 3.0
        x = F.leaky_relu(x)  # default 0.01 matches tools/export.py!
        x = torch.tanh(self.conv_post(x))
        if pad_edges:
            x = x[:, :, 1280:-1280]
        return x

    def load_coqui_checkpoint(self, ckpt_path):
        data = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        w = {k.removeprefix("model_g."): v for k, v in data["model"].items() if k.startswith("model_g.")}
        self.load_state_dict(w, strict=True)
        return data

    def export_onnx(self, vocoder_path):
        g = HiFiGANGenerator().cpu().eval()
        g.load_state_dict({k: v.detach().cpu() for k, v in self.state_dict().items()})
        remove_weight_norm(g.conv_pre)
        for u in g.ups:
            remove_weight_norm(u)
        for r in g.resblocks:
            r.remove_weight_norm()
        remove_weight_norm(g.conv_post)

        class ExportWrap(nn.Module):
            def __init__(self, gen):
                super().__init__()
                self.gen = gen

            def forward(self, mel):
                return self.gen(mel, pad_edges=True)

        with torch.no_grad():
            torch.onnx.export(
                ExportWrap(g).eval(),
                (torch.randn(1, 80, 100),),
                str(vocoder_path),
                input_names=["mel"],
                output_names=["audio"],
                opset_version=17,
                dynamic_axes={"mel": {2: "n_mel"}, "audio": {2: "n_audio"}},
                dynamo=False,
            )


class PeriodDiscriminator(nn.Module):
    def __init__(self, period):
        super().__init__()
        self.period = period
        self.convs = nn.ModuleList(
            [
                weight_norm(nn.Conv2d(1, 32, (5, 1), (3, 1), padding=(2, 0))),
                weight_norm(nn.Conv2d(32, 128, (5, 1), (3, 1), padding=(2, 0))),
                weight_norm(nn.Conv2d(128, 512, (5, 1), (3, 1), padding=(2, 0))),
                weight_norm(nn.Conv2d(512, 1024, (5, 1), (3, 1), padding=(2, 0))),
                weight_norm(nn.Conv2d(1024, 1024, (5, 1), 1, padding=(2, 0))),
            ]
        )
        self.conv_post = weight_norm(nn.Conv2d(1024, 1, (3, 1), 1, padding=(1, 0)))

    def forward(self, x):
        fmap = []
        B, C, T = x.shape
        if T % self.period != 0:
            n_pad = self.period - (T % self.period)
            x = F.pad(x, (0, n_pad), "reflect")
            T = T + n_pad
        x = x.view(B, C, T // self.period, self.period)
        for l in self.convs:
            x = F.leaky_relu(l(x), 0.1)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        return torch.flatten(x, 1, -1), fmap


class ScaleDiscriminator(nn.Module):
    def __init__(self, use_spectral_norm=False):
        super().__init__()
        norm_f = spectral_norm if use_spectral_norm else weight_norm
        self.convs = nn.ModuleList(
            [
                norm_f(nn.Conv1d(1, 128, 15, 1, padding=7)),
                norm_f(nn.Conv1d(128, 128, 41, 2, groups=4, padding=20)),
                norm_f(nn.Conv1d(128, 256, 41, 2, groups=16, padding=20)),
                norm_f(nn.Conv1d(256, 512, 41, 4, groups=16, padding=20)),
                norm_f(nn.Conv1d(512, 1024, 41, 4, groups=16, padding=20)),
                norm_f(nn.Conv1d(1024, 1024, 41, 1, groups=16, padding=20)),
                norm_f(nn.Conv1d(1024, 1024, 5, 1, padding=2)),
            ]
        )
        self.conv_post = norm_f(nn.Conv1d(1024, 1, 3, 1, padding=1))

    def forward(self, x):
        fmap = []
        for l in self.convs:
            x = F.leaky_relu(l(x), 0.1)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        return torch.flatten(x, 1, -1), fmap


class HiFiGANDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.mpd = nn.Module()
        self.mpd.discriminators = nn.ModuleList([PeriodDiscriminator(p) for p in [2, 3, 5, 7, 11]])
        self.msd = nn.Module()
        self.msd.discriminators = nn.ModuleList(
            [ScaleDiscriminator(use_spectral_norm=True), ScaleDiscriminator(False), ScaleDiscriminator(False)]
        )
        self.meanpools = nn.ModuleList([nn.AvgPool1d(4, 2, padding=2), nn.AvgPool1d(4, 2, padding=2)])

    def forward(self, y, y_hat):
        y_d_rs, y_d_gs, fmap_rs, fmap_gs = [], [], [], []
        for d in self.mpd.discriminators:
            r, fr = d(y)
            g, fg = d(y_hat)
            y_d_rs.append(r)
            y_d_gs.append(g)
            fmap_rs.append(fr)
            fmap_gs.append(fg)
        cur_y, cur_yh = y, y_hat
        for i, d in enumerate(self.msd.discriminators):
            if i > 0:
                cur_y = self.meanpools[i - 1](cur_y)
                cur_yh = self.meanpools[i - 1](cur_yh)
            r, fr = d(cur_y)
            g, fg = d(cur_yh)
            y_d_rs.append(r)
            y_d_gs.append(g)
            fmap_rs.append(fr)
            fmap_gs.append(fg)
        return y_d_rs, y_d_gs, fmap_rs, fmap_gs

    def load_coqui_checkpoint(self, ckpt_path):
        data = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        w = {k.removeprefix("model_d."): v for k, v in data["model"].items() if k.startswith("model_d.")}
        self.load_state_dict(w, strict=True)


if __name__ == "__main__":
    import io, json
    from pathlib import Path
    import onnxruntime as ort
    import pyarrow.parquet as pq
    import soundfile as sf
    import librosa
    from scipy.signal import resample_poly

    fp = FastPitchModel(dropout=0.0).eval()
    fp.load_coqui_checkpoint("build/upstream/mni/fastpitch/best_model.pth")
    vocab = json.loads(Path("assets/tokens.json").read_text(encoding="utf-8"))
    row = pq.ParquetFile("build/data/train-00000-of-00003.parquet").read_row_group(0).to_pylist()[0]
    text = row["text"]
    ids = np.array([[vocab[c] for c in text]], dtype=np.int32)
    spk = np.array([row["gender"]], dtype=np.int32)

    enc_ort = ort.InferenceSession("build/tuning/base.onnx", providers=["CPUExecutionProvider"])
    dec_ort = ort.InferenceSession("build/tuning/base_decode.onnx", providers=["CPUExecutionProvider"])
    voc_ort = ort.InferenceSession("build/tuning/base_vocoder.onnx", providers=["CPUExecutionProvider"])

    x_ort, d_ort = enc_ort.run(None, {"tokens": ids, "speaker": spk, "pitch": np.ones(1, np.float32)})
    with torch.no_grad():
        x_enc, log_dur, pitch_p, _ = fp.encode_text(torch.from_numpy(ids), torch.from_numpy(spk))
        d_pt = (torch.exp(log_dur) - 1.0).numpy()
        x_pt = (x_enc + fp.pitch_emb(pitch_p)).transpose(1, 2).numpy()
    print("FastPitch Encode max diff:", np.max(np.abs(x_ort - x_pt)), np.max(np.abs(d_ort - d_pt)))

    frames = np.repeat(x_ort, np.clip(np.rint(d_ort).astype(int), 1, 75).flatten(), axis=1)
    mel_ort = dec_ort.run(None, {"frames": frames})[0]
    with torch.no_grad():
        mel_pt = fp.decode_frames(torch.from_numpy(frames)).numpy()
    print("FastPitch Decode max diff:", np.max(np.abs(mel_ort - mel_pt)))
    print("Pred mel stats (min/mean/max/std):", mel_pt.min().round(3), mel_pt.mean().round(3), mel_pt.max().round(3), mel_pt.std().round(3))

    hg = HiFiGANGenerator().eval()
    hg.load_coqui_checkpoint("build/upstream/mni/hifigan/best_model.pth")
    hd = HiFiGANDiscriminator().eval()
    hd.load_coqui_checkpoint("build/upstream/mni/hifigan/best_model.pth")
    aud_ort = voc_ort.run(None, {"mel": mel_ort})[0]
    with torch.no_grad():
        aud_pt = hg(torch.from_numpy(mel_pt), pad_edges=True).numpy()
    print("HiFi-GAN Vocoder max diff:", np.max(np.abs(aud_ort - aud_pt)))

    # Check aligner + MAS on GT mel
    y, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
    y22 = resample_poly(y, 22050, sr).astype(np.float32)
    y22_trim, _ = librosa.effects.trim(y22, top_db=60.0, frame_length=1024, hop_length=256)
    S = np.abs(librosa.stft(y22_trim, n_fft=1024, hop_length=256, win_length=1024, pad_mode="reflect"))
    mel_basis = librosa.filters.mel(sr=22050, n_fft=1024, n_mels=80, fmin=0.0, fmax=8000.0)
    mel_gt = np.log(np.maximum(1e-5, mel_basis @ S)).astype(np.float32)
    print("GT mel stats   (min/mean/max/std):", mel_gt.min().round(3), mel_gt.mean().round(3), mel_gt.max().round(3), mel_gt.std().round(3))
    with torch.no_grad():
        emb_t = fp.emb(torch.from_numpy(ids)).transpose(1, 2)
        lp = fp.aligner(torch.from_numpy(mel_gt)[None], emb_t)[0].numpy()
        durs, _ = monotonic_alignment_search(lp)
    print("MAS durations sum vs mel_gt frames:", durs.sum(), mel_gt.shape[1], "durs:", durs.tolist())
    print("Pred durations sum:", np.rint(np.clip(d_pt.ravel(), 1, 75)).sum(), "pred durs:", np.rint(d_pt.ravel()).astype(int).tolist())
    print("Pitch pred stats (min/mean/max/std):", pitch_p.min().item(), pitch_p.mean().item(), pitch_p.max().item(), pitch_p.std().item())
