#!/usr/bin/env python
"""w8_prefill_check.py: the 8-bit weights (vv_fast.w8_weights) on prefill-sized calls (hundreds to thousands of rows), where vv_w8w4 dequantizes
a layer's FP8 weight to bf16 on every call and runs cuBLAS. Loads the 7B and, BEFORE swapping, records the bf16 result; then swaps and compares.
  linears  layers 3 and 17, q/k/v/o/gate/up/down, random bf16 input of 16 and 128 (reference), 17, 32, 33, 64 and 127 (the Triton kernel in
           more than one 16-row tile; split-K up to 32 rows) and 332, 1344 and 2688 rows (dequantize on the call): cosine, relative error and max abs
           diff of FP8 vs bf16, and each call's time (median of 10 calls, 30 for 127 rows or fewer; CUDA events) in both, with the ratio w8/bf16.
           A per-row-count summary (min/mean cosine, max relative error, median time ratio over the 14 linears) is printed and saved.
  prefill  the whole LLM (28 layers, no cache) on the embeddings of random token ids of 332, 1344 and 2688 rows: cosine and max abs diff of the
           last hidden state, wall time of one forward in both, and the peak GiB allocated.
Run:  python tests/w8_prefill_check.py OUT.json [--model PATH]
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser(description=__doc__.splitlines()[0]); ap.add_argument("out"); ap.add_argument("--model", default=os.environ.get("VV_MODEL", "vibevoice/VibeVoice-7B"))
a = ap.parse_args()
import torch, torch.nn.functional as F
from vibevoice.modular.modeling_vibevoice_inference import VibeVoiceForConditionalGenerationInference
from vibevoice_turbo import vv_fast
model = VibeVoiceForConditionalGenerationInference.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"); model.eval()
lm = model.model.language_model; L = lm.layers; ROWS = (332, 1344, 2688); FEW = (16, 17, 32, 33, 64, 127, 128); ROWS_L = FEW + ROWS; torch.manual_seed(0)
def med(f, n=None):
    n = n or (30 if getattr(med, "few", False) else 10)
    f(); ts = []
    for _ in range(n):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); s.record(); f(); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e))
    return sorted(ts)[len(ts) // 2]
def cmp(y, r): 
    y, r = y.float().flatten(), r.float().flatten(); return {"cos": round(float((y * r).sum() / (y.norm() * r.norm())), 6), "max_abs_diff": round(float((y - r).abs().max()), 4), "rel": round(float((y - r).norm() / r.norm()), 5)}
names = [("q", lambda l: l.self_attn.q_proj), ("k", lambda l: l.self_attn.k_proj), ("v", lambda l: l.self_attn.v_proj), ("o", lambda l: l.self_attn.o_proj),
         ("gate", lambda l: l.mlp.gate_proj), ("up", lambda l: l.mlp.up_proj), ("down", lambda l: l.mlp.down_proj)]
R = {"rows": ROWS, "rows_linears": ROWS_L, "linears": {}, "prefill": {}}
X = {m: torch.randn(m, 3584, device="cuda", dtype=torch.bfloat16) for m in ROWS_L}; Xd = {m: torch.randn(m, 18944, device="cuda", dtype=torch.bfloat16) for m in ROWS_L}
ids = {m: torch.randint(0, 150000, (1, m), device="cuda") for m in ROWS}
with torch.no_grad():
    ref_lin = {}; t_bf = {}
    for li in (3, 17):
        for nm, get in names:
            for m in ROWS_L:
                med.few = m <= 128; x = (Xd if nm == "down" else X)[m]; lin = get(L[li]); ref_lin[(li, nm, m)] = lin(x).clone(); t_bf[(li, nm, m)] = med(lambda: lin(x))
    ref_pre = {}; tp_bf = {}
    for m in ROWS:
        emb = lm.embed_tokens(ids[m]); f = lambda: lm(inputs_embeds=emb, use_cache=False).last_hidden_state
        ref_pre[m] = f().clone(); tp_bf[m] = med(f, 3)
    mem_bf = torch.cuda.memory_allocated() / 2**30
    n = vv_fast.w8_weights(model); torch.cuda.empty_cache(); mem_w8 = torch.cuda.memory_allocated() / 2**30
    R["linears_replaced"] = n; R["gib_allocated"] = {"bf16": round(mem_bf, 2), "w8": round(mem_w8, 2)}
    for li in (3, 17):
        for nm, get in names:
            for m in ROWS_L:
                med.few = m <= 128; x = (Xd if nm == "down" else X)[m]; lin = get(L[li]); d = cmp(lin(x), ref_lin[(li, nm, m)])
                d.update(ms_bf16=round(t_bf[(li, nm, m)], 3), ms_w8=round(med(lambda: lin(x)), 3)); d["ratio_w8_over_bf16"] = round(d["ms_w8"] / d["ms_bf16"], 3); R["linears"][f"L{li}.{nm}.{m}"] = d
    med.few = False
    R["summary_by_rows"] = {}
    for m in ROWS_L:
        v = [d for k, d in R["linears"].items() if k.endswith(f".{m}")]; cs = [d["cos"] for d in v]; rt = sorted(d["ratio_w8_over_bf16"] for d in v)
        R["summary_by_rows"][str(m)] = {"n_linears": len(v), "cos_min": min(cs), "cos_mean": round(sum(cs) / len(cs), 6), "rel_max": max(d["rel"] for d in v),
                                        "ms_bf16_median": sorted(d["ms_bf16"] for d in v)[len(v) // 2], "ms_w8_median": sorted(d["ms_w8"] for d in v)[len(v) // 2],
                                        "ratio_median": rt[len(rt) // 2], "ratio_min": rt[0], "ratio_max": rt[-1]}
    for m in ROWS:
        emb = lm.embed_tokens(ids[m]); f = lambda: lm(inputs_embeds=emb, use_cache=False).last_hidden_state
        torch.cuda.reset_peak_memory_stats(); out = f(); d = cmp(out, ref_pre[m]); d.update(ms_bf16=round(tp_bf[m], 1), ms_w8=round(med(f, 3), 1), peak_gib_w8=round(torch.cuda.max_memory_allocated() / 2**30, 2)); R["prefill"][str(m)] = d
json.dump(R, open(a.out, "w"), indent=1)
print(json.dumps({"replaced": n, "gib": R["gib_allocated"], "prefill": R["prefill"]}, indent=1))
for k, v in R["linears"].items():
    if k.startswith("L17"): print(k, v)
print("summary by rows (14 linears each):")
for m, v in R["summary_by_rows"].items(): print(m, v)
