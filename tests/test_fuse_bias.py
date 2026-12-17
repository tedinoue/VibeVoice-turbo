#!/usr/bin/env python
"""test_fuse_bias.py: vv_fast._dual_forward with fuse_projections on, when the MLP's gate_proj and up_proj carry a bias.

A small Qwen2 language model (random weights, CPU, float32) stands in for the VibeVoice LM: _dual_forward only reads model.model.language_model
and model.lm_head. The same two-sided step is run (1) with the layers as they are (the MLP runs Qwen2MLP.forward, the reference), (2) after
vv_fast.fuse_projections. Cases: gate/up with a non-zero bias (what the fix is for), and without a bias (the real model: the output of
the fused path must not change between trees; --save writes it so two trees can be compared).
Run:  python tests/test_fuse_bias.py [--save OUT.pt]
"""
import argparse, os, sys, types
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
ap = argparse.ArgumentParser(); ap.add_argument("--save"); a = ap.parse_args()
import torch
torch.set_num_threads(1)
from transformers import Qwen2Config, Qwen2Model, DynamicCache
from vibevoice_turbo import vv_fast
print("under test:", vv_fast.__file__, flush=True)
checks = {}
def check(k, ok, d=""): checks[k] = bool(ok); print(f"{'PASS' if ok else 'FAIL'} {k}: {d}", flush=True)

def build(bias, seed=0):
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=100, hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
                      max_position_embeddings=64, attn_implementation="eager")
    lm = Qwen2Model(cfg).eval()
    for L in lm.layers:
        for nm in ("gate_proj", "up_proj"):
            old = getattr(L.mlp, nm); new = torch.nn.Linear(old.in_features, old.out_features, bias=bias)
            new.weight.data.copy_(old.weight.data)
            if bias: new.bias.data.normal_(0, 0.5)   # clearly non-zero
            setattr(L.mlp, nm, new)
    return types.SimpleNamespace(model=types.SimpleNamespace(language_model=lm, get_input_embeddings=lambda: lm.embed_tokens), lm_head=torch.nn.Linear(64, 100, bias=False))

def step(m, seed=1):
    g = torch.Generator().manual_seed(seed)
    pin = {"inputs_embeds": torch.randn(2, 5, 64, generator=g), "past_key_values": DynamicCache()}
    nin = {"inputs_embeds": torch.randn(2, 5, 64, generator=g), "past_key_values": DynamicCache()}
    with torch.no_grad(): po, no = vv_fast._dual_forward(m, pin, nin)
    return po.last_hidden_state, no.last_hidden_state, po.logits

for bias in (True, False):
    m = build(bias); ref = step(m)                                  # unfused: Qwen2MLP.forward
    vv_fast.fuse_projections(m); out = step(m)
    fused = all(getattr(L.mlp, "_vv_gu", None) is not None for L in m.model.language_model.layers)
    has_b = all(L.mlp._vv_gu[1] is not None for L in m.model.language_model.layers)
    d = [float((x - y).abs().max()) for x, y in zip(ref, out)]; sc = float(ref[0].abs().max())
    tag = "bias" if bias else "no bias"
    check(f"C4a fused path is on ({tag}); fused bias present = {bias}", fused and has_b == bias, f"fused {fused}, bias {has_b}")
    if bias: check(f"C4a ({tag}) fused == unfused mlp(y): hidden (pos, neg) and logits max |diff| < 1e-4", max(d) < 1e-4, f"max |diff| {d} (hidden scale {sc:.3f})")
    else: check(f"C4a ({tag}) fused ~ unfused mlp(y): max |diff| < 1e-4", max(d) < 1e-4, f"max |diff| {d}")
    if not bias:
        if a.save: torch.save({"hp": out[0], "hn": out[1], "logits": out[2]}, a.save); print("saved", a.save, flush=True)
bad = [k for k, v in checks.items() if not v]; print(f"\n{len(checks) - len(bad)} PASS, {len(bad)} FAIL of {len(checks)} checks", flush=True)
if bad: print("FAILED: " + "; ".join(bad))
