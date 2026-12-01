"""vv_fp8.py (EXPERIMENTAL, not adopted): VibeVoice-7B's Qwen2.5 decoder linears in FP8 (e4m3), for a speed and listening trial.

install(model) swaps q/k/v/o and gate/up/down in all 28 layers for FP8Linear and frees the bf16 weights (14 GB -> ~7 GB).
Scaling is per output row for weights and per token for activations (row-wise FP8 in a matmul micro-benchmark at the 7B's
shapes: x1.37-1.39 on one layer's linears, relative error 0.038 on random weights; per-tensor scaling was x1.42-1.45, but
one scale for a whole tensor is fragile against Qwen's outlier tokens). The lm_head, embeddings, diffusion head and
tokenizers stay bf16. There is no uninstall: the bf16 weights are gone, reload the model to undo.
Needs a GPU and PyTorch build with FP8 torch._scaled_mm support (not Ampere).

Measured result (see README, "Experimental: FP8 decoder weights"): 13.2% faster end to end (0.457 -> 0.397 s of render
per second of audio on 44 long multi-speaker segments, first takes only; private test segments, not distributed); no change in
glitch rate shown either way (pair-by-pair 9 worse vs 12 better, sign test p 0.66). Not adopted.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

F8 = torch.float8_e4m3fn
FMAX = torch.finfo(F8).max
NAMES = (("self_attn", "q_proj"), ("self_attn", "k_proj"), ("self_attn", "v_proj"), ("self_attn", "o_proj"),
         ("mlp", "gate_proj"), ("mlp", "up_proj"), ("mlp", "down_proj"))


class FP8Linear(nn.Module):
    def __init__(self, lin):
        super().__init__()
        w = lin.weight.detach().float()
        sb = (w.abs().amax(dim=1, keepdim=True) / FMAX).clamp(min=1e-12)              # [N,1]
        self.register_buffer("wq", (w / sb).to(F8), persistent=False)                    # [N,K] row-major; .t() is the column-major operand
        self.register_buffer("sb", sb.t().contiguous(), persistent=False)                # [1,N]
        self.bias = None if lin.bias is None else nn.Parameter(lin.bias.detach(), requires_grad=False)
        self.in_features, self.out_features = lin.in_features, lin.out_features

    def forward(self, x):
        sh = x.shape
        x2 = x.reshape(-1, sh[-1])
        M = x2.shape[0]
        Mp = (M + 15) // 16 * 16                                                          # _scaled_mm wants rows in multiples of 16
        if Mp != M:
            x2 = F.pad(x2, (0, 0, 0, Mp - M))
        xf = x2.float()
        sa = (xf.abs().amax(dim=1, keepdim=True) / FMAX).clamp(min=1e-12)               # [M,1]
        y = torch._scaled_mm((xf / sa).to(F8), self.wq.t(), scale_a=sa, scale_b=self.sb, out_dtype=torch.bfloat16)[:M]
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*sh[:-1], self.out_features)


def install(model):
    lm = model.model.language_model
    n = 0
    for layer in lm.layers:
        for parent, name in NAMES:
            p = getattr(layer, parent)
            setattr(p, name, FP8Linear(getattr(p, name)))
            n += 1
    torch.cuda.empty_cache()
    print(f"vv_fp8: {n} linears in FP8", flush=True)
    return n
