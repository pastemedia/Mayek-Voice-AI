"""Exact PyTorch reconstruction of NeMo IndicConformer-CTC loaded from FP32 ONNX."""
import math
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper as NH
import torch
import torch.nn as nn
import torch.nn.functional as F


class RelPositionalEncoding(nn.Module):
    def __init__(self, d_model=512, max_len=5000):
        super().__init__()
        self.d_model = d_model
        self.xscale = math.sqrt(d_model)
        self.max_len = max_len
        self.register_buffer("pe", torch.zeros(1, 2 * max_len - 1, d_model))

    def forward(self, x):
        # x: [B, T, D]
        T = x.size(1)
        x = x * self.xscale
        pos_emb = self.pe[:, self.max_len - T : self.max_len + T - 1]
        return x, pos_emb


class RelPositionMultiHeadAttention(nn.Module):
    def __init__(self, d_model=512, n_head=8, dropout=0.1):
        super().__init__()
        self.n_head = n_head
        self.d_k = d_model // n_head
        self.s_d_k = math.sqrt(self.d_k)
        self.linear_q = nn.Linear(d_model, d_model)
        self.linear_k = nn.Linear(d_model, d_model)
        self.linear_v = nn.Linear(d_model, d_model)
        self.linear_pos = nn.Linear(d_model, d_model, bias=False)
        self.linear_out = nn.Linear(d_model, d_model)
        self.pos_bias_u = nn.Parameter(torch.zeros(n_head, self.d_k))
        self.pos_bias_v = nn.Parameter(torch.zeros(n_head, self.d_k))
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def rel_shift(x):
        # x: [B, H, T, 2T-1]
        b, h, qlen, pos_len = x.size()
        x = F.pad(x, (1, 0))
        x = x.reshape(b, h, pos_len + 1, qlen)
        x = x[:, :, 1:].reshape(b, h, qlen, pos_len)
        return x[:, :, :, : (pos_len + 1) // 2]

    def forward(self, x, pos_emb, att_mask=None):
        # x: [B, T, D], pos_emb: [1, 2T-1, D], att_mask: [B, 1, T] bool (True = masked/pad)
        B, T, _ = x.size()
        q = self.linear_q(x).view(B, T, self.n_head, self.d_k)
        k = self.linear_k(x).view(B, T, self.n_head, self.d_k).transpose(1, 2)
        v = self.linear_v(x).view(B, T, self.n_head, self.d_k).transpose(1, 2)
        p = self.linear_pos(pos_emb).view(1, pos_emb.size(1), self.n_head, self.d_k).transpose(1, 2)

        q_with_u = (q + self.pos_bias_u).transpose(1, 2)  # [B, H, T, d_k]
        q_with_v = (q + self.pos_bias_v).transpose(1, 2)  # [B, H, T, d_k]

        matrix_ac = torch.matmul(q_with_u, k.transpose(-2, -1))
        matrix_bd = torch.matmul(q_with_v, p.transpose(-2, -1))
        matrix_bd = self.rel_shift(matrix_bd)

        scores = (matrix_ac + matrix_bd) / self.s_d_k
        if att_mask is not None:
            # att_mask: [B, T] True where padded
            mask = att_mask[:, None, None, :]  # [B, 1, 1, T]
            scores = scores.masked_fill(mask, -10000.0)
            attn = torch.softmax(scores, dim=-1)
            attn = attn.masked_fill(mask, 0.0)
        else:
            attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, self.n_head * self.d_k)
        return self.linear_out(out)


class ConformerFeedForward(nn.Module):
    def __init__(self, d_model=512, d_ff=2048, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.linear2(self.dropout(F.silu(self.linear1(x))))


class ConformerConvolution(nn.Module):
    def __init__(self, d_model=512, kernel_size=31, dropout=0.1):
        super().__init__()
        self.pointwise_conv1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.depthwise_conv = nn.Conv1d(
            d_model, d_model, kernel_size=kernel_size, padding=kernel_size // 2, groups=d_model
        )
        self.pointwise_conv2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, pad_mask=None):
        # x: [B, T, D]
        x = x.transpose(1, 2)
        x = self.pointwise_conv1(x)
        x = F.glu(x, dim=1)
        if pad_mask is not None:
            x = x.masked_fill(pad_mask[:, None, :], 0.0)
        x = self.depthwise_conv(x)
        x = F.silu(x)
        x = self.pointwise_conv2(x)
        x = self.dropout(x)
        return x.transpose(1, 2)


class ConformerLayer(nn.Module):
    def __init__(self, d_model=512, d_ff=2048, n_head=8, kernel_size=31, dropout=0.1):
        super().__init__()
        self.norm_feed_forward1 = nn.LayerNorm(d_model)
        self.feed_forward1 = ConformerFeedForward(d_model, d_ff, dropout)
        self.norm_self_att = nn.LayerNorm(d_model)
        self.self_attn = RelPositionMultiHeadAttention(d_model, n_head, dropout)
        self.norm_conv = nn.LayerNorm(d_model)
        self.conv = ConformerConvolution(d_model, kernel_size, dropout)
        self.norm_feed_forward2 = nn.LayerNorm(d_model)
        self.feed_forward2 = ConformerFeedForward(d_model, d_ff, dropout)
        self.norm_out = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, pos_emb, pad_mask=None):
        x = x + 0.5 * self.dropout(self.feed_forward1(self.norm_feed_forward1(x)))
        x = x + self.dropout(self.self_attn(self.norm_self_att(x), pos_emb, att_mask=pad_mask))
        x = x + self.dropout(self.conv(self.norm_conv(x), pad_mask=pad_mask))
        x = x + 0.5 * self.dropout(self.feed_forward2(self.norm_feed_forward2(x)))
        return self.norm_out(x)


class ConvSubsampling(nn.Module):
    def __init__(self, d_model=512, feat_in=80):
        super().__init__()
        self.conv0 = nn.Conv2d(1, d_model, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(d_model, d_model, kernel_size=3, stride=2, padding=1)
        out_freq = (((feat_in + 1) // 2) + 1) // 2  # 80 -> 40 -> 20
        self.out = nn.Linear(d_model * out_freq, d_model)

    def forward(self, x, lengths):
        # x: [B, T, 80]
        x = x.unsqueeze(1)
        x = F.relu(self.conv0(x))
        x = F.relu(self.conv2(x))
        B, C, T, Fdim = x.size()
        x = x.transpose(1, 2).contiguous().view(B, T, C * Fdim)
        x = self.out(x)
        out_lengths = ((lengths + 1) // 2 + 1) // 2
        return x, out_lengths


class IndicConformerCTC(nn.Module):
    def __init__(self, n_layers=17, d_model=512, d_ff=2048, n_head=8, kernel_size=31, vocab_size=257, dropout=0.1):
        super().__init__()
        self.pre_encode = ConvSubsampling(d_model=d_model, feat_in=80)
        self.pos_enc = RelPositionalEncoding(d_model=d_model, max_len=5000)
        self.layers = nn.ModuleList(
            [ConformerLayer(d_model, d_ff, n_head, kernel_size, dropout) for _ in range(n_layers)]
        )
        self.ctc_decoder = nn.Conv1d(d_model, vocab_size, kernel_size=1)
        self.gradient_checkpointing = False

    def forward(self, audio_signal, length):
        # audio_signal: [B, 80, T_in], length: [B]
        x = audio_signal.transpose(1, 2)  # [B, T_in, 80]
        x, out_len = self.pre_encode(x, length)
        x, pos_emb = self.pos_enc(x)
        T = x.size(1)
        pad_mask = torch.arange(T, device=x.device).unsqueeze(0) >= out_len.unsqueeze(1)
        for layer in self.layers:
            if self.gradient_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(layer, x, pos_emb, pad_mask, use_reentrant=False)
            else:
                x = layer(x, pos_emb, pad_mask)
        logits = self.ctc_decoder(x.transpose(1, 2)).transpose(1, 2)  # [B, T, 257]
        return F.log_softmax(logits, dim=-1)

    @classmethod
    def from_onnx(cls, onnx_path, dropout=0.1):
        m = onnx.load(str(onnx_path), load_external_data=True)
        inits = {init.name: NH.to_array(init) for init in m.graph.initializer}
        consts = {}
        for n in m.graph.node:
            if n.op_type == "Constant":
                for a in n.attribute:
                    if a.name == "value":
                        consts[n.output[0]] = NH.to_array(a.t)
        node_by_name = {n.name: n for n in m.graph.node}

        def get_matmul_w(node_name):
            n = node_by_name[node_name]
            return torch.from_numpy(inits[n.input[1]].T.copy())

        def get_arr(name):
            return torch.from_numpy(inits[name].copy())

        model = cls(dropout=dropout)
        with torch.no_grad():
            model.pre_encode.conv0.weight.copy_(get_arr("encoder.pre_encode.conv.0.weight"))
            model.pre_encode.conv0.bias.copy_(get_arr("encoder.pre_encode.conv.0.bias"))
            model.pre_encode.conv2.weight.copy_(get_arr("encoder.pre_encode.conv.2.weight"))
            model.pre_encode.conv2.bias.copy_(get_arr("encoder.pre_encode.conv.2.bias"))
            model.pre_encode.out.weight.copy_(get_matmul_w("/pre_encode/out/MatMul"))
            model.pre_encode.out.bias.copy_(get_arr("encoder.pre_encode.out.bias"))

            # Positional encoding table from /pos_enc/Slice input[0]
            pe_name = node_by_name["/pos_enc/Slice"].input[0]
            pe_arr = inits.get(pe_name, consts.get(pe_name))
            model.pos_enc.pe.copy_(torch.from_numpy(pe_arr.copy()))

            for i, layer in enumerate(model.layers):
                p = f"encoder.layers.{i}."
                npref = f"/layers.{i}/"
                layer.norm_feed_forward1.weight.copy_(get_arr(p + "norm_feed_forward1.weight"))
                layer.norm_feed_forward1.bias.copy_(get_arr(p + "norm_feed_forward1.bias"))
                layer.feed_forward1.linear1.weight.copy_(get_matmul_w(npref + "feed_forward1/linear1/MatMul"))
                layer.feed_forward1.linear1.bias.copy_(get_arr(p + "feed_forward1.linear1.bias"))
                layer.feed_forward1.linear2.weight.copy_(get_matmul_w(npref + "feed_forward1/linear2/MatMul"))
                layer.feed_forward1.linear2.bias.copy_(get_arr(p + "feed_forward1.linear2.bias"))

                layer.norm_self_att.weight.copy_(get_arr(p + "norm_self_att.weight"))
                layer.norm_self_att.bias.copy_(get_arr(p + "norm_self_att.bias"))
                layer.self_attn.linear_q.weight.copy_(get_matmul_w(npref + "self_attn/linear_q/MatMul"))
                layer.self_attn.linear_q.bias.copy_(get_arr(p + "self_attn.linear_q.bias"))
                layer.self_attn.linear_k.weight.copy_(get_matmul_w(npref + "self_attn/linear_k/MatMul"))
                layer.self_attn.linear_k.bias.copy_(get_arr(p + "self_attn.linear_k.bias"))
                layer.self_attn.linear_v.weight.copy_(get_matmul_w(npref + "self_attn/linear_v/MatMul"))
                layer.self_attn.linear_v.bias.copy_(get_arr(p + "self_attn.linear_v.bias"))
                layer.self_attn.linear_pos.weight.copy_(get_matmul_w(npref + "self_attn/linear_pos/MatMul"))
                layer.self_attn.linear_out.weight.copy_(get_matmul_w(npref + "self_attn/linear_out/MatMul"))
                layer.self_attn.linear_out.bias.copy_(get_arr(p + "self_attn.linear_out.bias"))
                layer.self_attn.pos_bias_u.copy_(get_arr(p + "self_attn.pos_bias_u"))
                layer.self_attn.pos_bias_v.copy_(get_arr(p + "self_attn.pos_bias_v"))

                layer.norm_conv.weight.copy_(get_arr(p + "norm_conv.weight"))
                layer.norm_conv.bias.copy_(get_arr(p + "norm_conv.bias"))
                layer.conv.pointwise_conv1.weight.copy_(get_arr(p + "conv.pointwise_conv1.weight"))
                layer.conv.pointwise_conv1.bias.copy_(get_arr(p + "conv.pointwise_conv1.bias"))
                dw_node = node_by_name[npref + "conv/depthwise_conv/Conv"]
                layer.conv.depthwise_conv.weight.copy_(get_arr(dw_node.input[1]))
                layer.conv.depthwise_conv.bias.copy_(get_arr(dw_node.input[2]))
                layer.conv.pointwise_conv2.weight.copy_(get_arr(p + "conv.pointwise_conv2.weight"))
                layer.conv.pointwise_conv2.bias.copy_(get_arr(p + "conv.pointwise_conv2.bias"))

                layer.norm_feed_forward2.weight.copy_(get_arr(p + "norm_feed_forward2.weight"))
                layer.norm_feed_forward2.bias.copy_(get_arr(p + "norm_feed_forward2.bias"))
                layer.feed_forward2.linear1.weight.copy_(get_matmul_w(npref + "feed_forward2/linear1/MatMul"))
                layer.feed_forward2.linear1.bias.copy_(get_arr(p + "feed_forward2.linear1.bias"))
                layer.feed_forward2.linear2.weight.copy_(get_matmul_w(npref + "feed_forward2/linear2/MatMul"))
                layer.feed_forward2.linear2.bias.copy_(get_arr(p + "feed_forward2.linear2.bias"))

                layer.norm_out.weight.copy_(get_arr(p + "norm_out.weight"))
                layer.norm_out.bias.copy_(get_arr(p + "norm_out.bias"))

            model.ctc_decoder.weight.copy_(get_arr("ctc_decoder.decoder_layers.0.weight"))
            model.ctc_decoder.bias.copy_(get_arr("ctc_decoder.decoder_layers.0.bias"))
        return model


if __name__ == "__main__":
    import onnxruntime as ort

    onnx_path = Path("build/asr_fp32/model.onnx")
    model = IndicConformerCTC.from_onnx(onnx_path, dropout=0.0).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Loaded IndicConformerCTC: {n_params / 1e6:.2f}M parameters")

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(42)
    x = rng.standard_normal((2, 80, 187)).astype(np.float32)
    lens = np.array([187, 131], dtype=np.int64)
    ort_out = sess.run(None, {"audio_signal": x, "length": lens})[0]
    with torch.no_grad():
        pt_out = model(torch.from_numpy(x), torch.from_numpy(lens)).numpy()
    diff0 = np.max(np.abs(ort_out[0, : (187 + 3) // 4] - pt_out[0, : (187 + 3) // 4]))
    diff1 = np.max(np.abs(ort_out[1, : (131 + 3) // 4] - pt_out[1, : (131 + 3) // 4]))
    print(f"Max abs diff (valid frames): sample0={diff0:.6f}, sample1={diff1:.6f}")
    assert diff0 < 1e-4 and diff1 < 1e-4, f"Parity check failed: {diff0}, {diff1}"
    print("EXACT PARITY VERIFIED!")
