#!/usr/bin/env python
"""test_t4.py: chunk T4, prefill natively: the language model over the whole prompt in one call (vv_native.lm_tokens), and
the negative side's first token, against the model's own forward inside real renders.

  A  parity   three prompts (one voice; two voices and four turns; four voices). In each render the first language-model call
              (the prefill) runs natively into a scratch cache, then in Python (torch bf16, on the GPU), then in a float32
              copy of the language model on the CPU, all from the same input embeddings. Per position: the hidden state's
              relative error against float32, for native and for torch. Keys and values of the first, middle and last
              layer likewise. The token head on the last position: same top token, and the probabilities of the valid tokens.
              Checks: native is no further from float32 than twice torch-bf16 (median and max over positions; the last
              position, which is the one the loop uses; keys and values), and the top token is the same.
  B  driving  the prefill native and everything else Python; then everything native (prefill, LM step, diffusion, networks):
              sampled tokens against the Python take, ms for the prefill call, call counts. Wavs are kept.
Run:  python native/test_t4.py OUT --model ID --voices-dir DIR [--tree ROOT]   (after native/build.sh; guards are off)"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--model", required=True); ap.add_argument("--voices-dir", required=True)
ap.add_argument("--tree", default=ROOT); a = ap.parse_args()
OUT = os.path.abspath(a.out); os.makedirs(OUT, exist_ok=True); sys.path.insert(0, os.path.join(a.tree, "tests")); sys.path.insert(0, a.tree)
from serve_harness import load_serve
ns = load_serve(a.tree, a.model, OUT, a.voices_dir, extra=["--weights", "best"])
import torch
from vibevoice_turbo import vv_fast, vv_native
model = ns["model"]; lm = model.model.language_model; R = {"checks": {}, "A": []}
def check(k, ok, d=""): R["checks"][k] = bool(ok); print(f"{'PASS' if ok else 'FAIL'} {k}: {d}", flush=True)
def rel(x, y): x, y = x.double().flatten().cpu(), y.double().flatten().cpu(); return float((x - y).norm() / y.norm().clamp_min(1e-30))
def rows(x, y): x, y = x.double().cpu(), y.double().cpu(); return ((x - y).norm(dim=-1) / y.norm(dim=-1).clamp_min(1e-30)).tolist()
print("building the float32 copy of the language model on the CPU ...", flush=True); t0 = time.time()
lm32 = type(lm)(lm.config).float().eval(); lm32.load_state_dict({k: v.detach().float().cpu() for k, v in lm.state_dict().items()}); print(f"  {time.time() - t0:.0f} s", flush=True)
_if = lm.rotary_emb.inv_freq; _ex = 1.0 / (lm.config.rope_theta ** (torch.arange(0, _if.numel() * 2, 2, dtype=torch.int64).float() / (_if.numel() * 2)))
print("INFO rotary inv_freq:", _if.dtype, tuple(_if.shape), "max |stored - float32 formula|", float((_if.float().cpu() - _ex).abs().max()), "equals bf16(formula):", bool((_if.float().cpu() == _ex.to(torch.bfloat16).float()).all()),
      "| valid ids", vv_fast.valid_ids(ns["proc"].tokenizer) if "proc" in ns else "?", "| scaling", model.model.speech_scaling_factor.dtype, float(model.model.speech_scaling_factor), "bias", float(model.model.speech_bias_factor),
      "| fix_std", type(model.model.acoustic_tokenizer.fix_std).__name__, float(model.model.acoustic_tokenizer.fix_std), "| steps", model.ddpm_inference_steps, flush=True)
head_w = model.lm_head.w.float().cpu() if hasattr(model.lm_head, "w") else None; head_ids = model.lm_head.ids.tolist() if head_w is not None else None
V1 = ["en-Carter_man.wav"]; V2 = ["en-Alice_woman.wav", "en-Frank_man.wav"]; V4 = ["en-Alice_woman.wav", "en-Carter_man.wav", "en-Maya_woman.wav", "en-Frank_man.wav"]
ONE = ("Speaker 1: The lighthouse on the north point has no keeper now, but the lamp still turns every night. Rain fell on the harbour all morning, "
       "and the boats stayed tied up along the quay.")
TWO = ("Speaker 1: Did the ferry come in this morning?\nSpeaker 2: It did, an hour late, with the mail and two crates of oranges.\n"
       "Speaker 1: Then the road over the hill must be open again.\nSpeaker 2: Open, but nobody has taken a cart across it yet.")
FOUR = ("Speaker 1: The tide turns at six.\nSpeaker 2: Then we leave at five.\nSpeaker 3: I will bring the lamps.\nSpeaker 4: And I will bring the bread.")
TOK = []; _orig = vv_fast.row_multinomial
def counting(p, g): t = _orig(p, g); TOK.append(t.clone() if torch.is_tensor(t) else torch.as_tensor(t)); return t
vv_fast.row_multinomial = counting
def render(tag, text, voices):
    j = ns["confine"](ns["request_jobs"]("/batch", {"jobs": [{"text": text, "speakers": voices, "out": f"t4_{tag}.wav", "seed": 1234, "autocorrect": False}]}))
    TOK.clear(); torch.cuda.synchronize(); t = time.perf_counter(); res = ns["render_batch"](j); torch.cuda.synchronize(); w = time.perf_counter() - t
    toks = [int(x.reshape(-1)[0]) for x in TOK]
    r = {"wall_s": round(w, 2), "steps": len(toks), "audio_s": res[0].get("audio_s"), "error": res[0].get("error")}
    print(tag, r, flush=True); return r, toks
R["warm"], _ = render("warm", "Speaker 1: The boats stayed tied up along the quay all morning.", V1)
vv_native.bind(model); ORIG = lm.forward; SEEN = []; TP = {}
def comparing(*args, **kw):
    x = None if args else vv_native.prefill_args(model, kw)
    if x is None or x[0].shape[0] < 2 or SEEN: return ORIG(*args, **kw)
    emb = x[0]; L = emb.shape[0]; sc = vv_fast.SlabCache()
    torch.cuda.synchronize(); t = time.perf_counter(); hn = vv_native.lm_tokens(model, emb, sc); torch.cuda.synchronize(); tn = time.perf_counter() - t
    t = time.perf_counter(); ref = ORIG(*args, **kw); torch.cuda.synchronize(); tt = time.perf_counter() - t
    ht = ref.last_hidden_state[0]; pc = ref.past_key_values
    with torch.no_grad(): o32 = lm32(inputs_embeds=emb.float().cpu()[None], use_cache=True)
    h32 = o32.last_hidden_state[0]; c32 = o32.past_key_values
    en, et = rows(hn, h32), rows(ht, h32); n = len(en); med = lambda v: sorted(v)[len(v) // 2]
    d = {"tokens": L, "ms_native": round(1000 * tn, 1), "ms_torch": round(1000 * tt, 1), "hidden_native_median": med(en), "hidden_native_max": max(en), "hidden_torch_median": med(et), "hidden_torch_max": max(et),
         "last_native": en[-1], "last_torch": et[-1], "native_vs_torch_median": med(rows(hn, ht)), "counted": sc._n[0], "kv": {}}
    for i in sorted({0, len(sc._bk) // 2, len(sc._bk) - 1}):
        d["kv"][i] = {"k_native": rel(sc._bk[i][0, :, :L], c32.key_cache[i][0]), "k_torch": rel(pc.key_cache[i][0], c32.key_cache[i][0]), "v_native": rel(sc._bv[i][0, :, :L], c32.value_cache[i][0]),
                      "v_torch": rel(pc.value_cache[i][0], c32.value_cache[i][0]), "k_native_vs_torch_max_abs": float((sc._bk[i][0, :, :L].float() - pc.key_cache[i][0].float()).abs().max())}
    if head_w is not None:
        lg = [(h.float().cpu()[-1] @ head_w.T) for h in (hn, ht, h32)]; pr = [torch.softmax(x, -1) for x in lg]
        d["top"] = [head_ids[int(x.argmax())] for x in lg]; d["prob_native_vs_f32"] = float((pr[0] - pr[2]).abs().max()); d["prob_torch_vs_f32"] = float((pr[1] - pr[2]).abs().max())
    SEEN.append(d); return ref
PROMPTS = [("one", ONE, V1), ("two", TWO, V2), ("four", FOUR, V4)]
for tag, text, voices in PROMPTS:
    SEEN.clear(); lm.forward = comparing; r, toks = render(f"py_{tag}", text, voices); del lm.forward; TP[tag] = toks
    d = dict(SEEN[0]) if SEEN else {}; d["prompt"] = tag; d["render"] = r; R["A"].append(d); print("A", json.dumps(d), flush=True)
A = R["A"]
check("A the prefill was compared in every render", all("tokens" in d for d in A), "prompt lengths " + ", ".join(str(d.get("tokens")) for d in A))
if all("tokens" in d for d in A):
    check("A hidden states against float32, all positions", all(d["hidden_native_median"] <= 2 * d["hidden_torch_median"] and d["hidden_native_max"] <= 2 * d["hidden_torch_max"] for d in A),
          "; ".join(f"{d['prompt']} ({d['tokens']} tokens): native median {d['hidden_native_median']:.4f} max {d['hidden_native_max']:.4f}, torch-bf16 {d['hidden_torch_median']:.4f} / {d['hidden_torch_max']:.4f}" for d in A))
    check("A hidden state at the last position", all(d["last_native"] <= max(2 * d["last_torch"], 0.02) for d in A), "; ".join(f"{d['prompt']}: native {d['last_native']:.4f}, torch-bf16 {d['last_torch']:.4f}" for d in A))
    check("A keys and values against float32", all(v["k_native"] <= max(2 * v["k_torch"], 1e-3) and v["v_native"] <= max(2 * v["v_torch"], 1e-3) for d in A for v in d["kv"].values()),
          "; ".join(f"{d['prompt']} layer {i}: k {v['k_native']:.4f} / {v['k_torch']:.4f}, v {v['v_native']:.4f} / {v['v_torch']:.4f}" for d in A for i, v in d["kv"].items()))
    check("A every token counted in the cache", all(d["counted"] == d["tokens"] for d in A), "")
    check("A the head's top token on the last position", all(len(set(d.get("top", [0, 1]))) == 1 for d in A),
          "; ".join(f"{d['prompt']}: {d.get('top')}, probabilities off by {d.get('prob_native_vs_f32', -1):.4f} (native) / {d.get('prob_torch_vs_f32', -1):.4f} (torch-bf16)" for d in A))
    print("TIME prefill call, ms (native / torch): " + "; ".join(f"{d['prompt']} {d['tokens']} tokens {d['ms_native']} / {d['ms_torch']}" for d in A), flush=True)
# ---- B
first = lambda x, y: next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), None if len(x) == len(y) else min(len(x), len(y)))
R["B"] = {}
vv_native.install_prefill(model)
for tag, text, voices in PROMPTS:
    r, toks = render(f"prefill_{tag}", text, voices); R["B"][f"prefill_{tag}"] = {"render": r, "tokens": len(toks), "python_tokens": len(TP[tag]), "first_difference": first(toks, TP[tag])}
R["stats_prefill"] = json.loads(json.dumps(vv_native.STATS))
vv_native.install(model); vv_native.install_diffusion(model); vv_native.install_nets(model)
for tag, text, voices in PROMPTS:
    r, toks = render(f"all_{tag}", text, voices); R["B"][f"all_{tag}"] = {"render": r, "tokens": len(toks), "python_tokens": len(TP[tag]), "first_difference": first(toks, TP[tag])}
R["stats_all"] = json.loads(json.dumps(vv_native.STATS))
vv_native.uninstall(); vv_native.uninstall_diffusion(); vv_native.uninstall_nets(model); vv_native.uninstall_prefill(model)
print("B", json.dumps(R["B"]), flush=True); print("stats", R["stats_prefill"], R["stats_all"], flush=True)
check("B native prefill calls made", R["stats_prefill"].get("prefill_native", 0) >= len(PROMPTS), str({k: v for k, v in R["stats_prefill"].items() if k.startswith("prefill")}))
check("B no error", not any(v["render"]["error"] for v in R["B"].values()), "")
check("B takes follow the Python take at the start", all(v["first_difference"] is None or v["first_difference"] >= 20 for v in R["B"].values()),
      "; ".join(f"{k}: {v['tokens']} tokens (Python {v['python_tokens']}), first difference {v['first_difference']}" for k, v in R["B"].items()))
json.dump(R, open(os.path.join(OUT, "t4_result.json"), "w"), indent=1)
bad = [k for k, v in R["checks"].items() if not v]; print(f"{len(R['checks']) - len(bad)} PASS, {len(bad)} FAIL of {len(R['checks'])}"); sys.exit(1 if bad else 0)
