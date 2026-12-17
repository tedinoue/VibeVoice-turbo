#!/usr/bin/env python
"""test_t5b.py: chunk T5b, the loop's host arithmetic and tables natively (native/turboc/vv_loop.hpp and three small GPU
functions) against what the Python loop computes.

  S1 sampler, synthetic   rows of logits on a small vocabulary with a few finite entries (the token head's shape): transformers'
                          own TemperatureLogitsWarper, TopKLogitsWarper(50) and TopPLogitsWarper, softmax, then the real
                          vv_fast.row_multinomial with one seeded CUDA generator per row; natively: the same seeds through
                          vv_native.Stream and vv_loop.hpp's sample_token. Random logits, bf16-rounded logits (ties happen),
                          and rows built to sit at the top-p threshold. The token must be the same in every row.
  S2 sampler, a render    in a real render every step's logits and sampled token are recorded; a Stream with the job's seed
                          makes the draws the loop makes, in its order (per voice: a scale and the noise; per step: a uniform;
                          per diffusion frame: 64 normals). The native token must equal the loop's at every step.
  C  solver tables        timesteps, sigmas and the five coefficients per step against the Python scheduler, for several step counts.
  E  timestep embedding   against the head's t_embedder as the loop calls it.
  R  position tables      against Qwen2RotaryEmbedding, from the model's own inv_freq and from the formula.
  H  token head           the valid tokens' logits by vvn_linear_bf16 against the model's head.
Run:  python native/test_t5b.py OUT --model ID --voices-dir DIR [--tree ROOT]   (after native/build.sh; guards are off)"""
import argparse, ctypes, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--model", required=True); ap.add_argument("--voices-dir", required=True)
ap.add_argument("--tree", default=ROOT); a = ap.parse_args()
OUT = os.path.abspath(a.out); os.makedirs(OUT, exist_ok=True); sys.path.insert(0, os.path.join(a.tree, "tests")); sys.path.insert(0, a.tree)
from serve_harness import load_serve
ns = load_serve(a.tree, a.model, OUT, a.voices_dir, extra=["--weights", "best"])
import numpy as np, torch
from transformers.generation.logits_process import TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper
from vibevoice_turbo import vv_fast, vv_native
model = ns["model"]; inner = model.model; lm = inner.language_model; head = inner.prediction_head; dev = next(lm.parameters()).device; R = {"checks": {}}
def check(k, ok, d=""): R["checks"][k] = bool(ok); print(f"{'PASS' if ok else 'FAIL'} {k}: {d}", flush=True)
vv_native._lib()
# ---- S1
g0 = torch.Generator().manual_seed(11); V = 48; ROWS = 1500; cases = 0; bad = 0; examples = []
def run(logits_valid, ids, temperature, top_p, seed0, label):
    global cases, bad
    B, n = logits_valid.shape
    full = torch.full((B, V), float("-inf")); full[:, ids] = logits_valid; sc = full.to(dev)
    if temperature != 1.0: sc = TemperatureLogitsWarper(temperature)(None, sc)
    sc = TopKLogitsWarper(50)(None, sc)
    if top_p < 1.0: sc = TopPLogitsWarper(top_p)(None, sc)
    probs = torch.softmax(sc, -1)
    gens = [torch.Generator(device="cuda").manual_seed(seed0 + r) for r in range(B)]
    ref = vv_fast.row_multinomial(probs, gens).tolist()
    u = np.array([float(vv_native.Stream(seed0 + r).rand(1)[0]) for r in range(B)], dtype=np.float32)
    nat = vv_native.sample_tokens(logits_valid.numpy(), u, True, temperature, top_p)
    got = [ids[i] if i >= 0 else -1 for i in nat.tolist()]
    d = [r for r in range(B) if got[r] != ref[r]]; cases += B; bad += len(d)
    for r in d[:3]: examples.append({"case": label, "logits": logits_valid[r].tolist(), "u": float(u[r]), "python": ref[r], "native": got[r], "t": temperature, "top_p": top_p})
seed = 1000
for n in (4, 5):
    ids = sorted(torch.randperm(V, generator=g0)[:n].tolist())
    for t, tp in ((0.8, 0.95), (1.0, 1.0), (0.8, 1.0), (1.0, 0.95), (0.5, 0.9), (1.3, 0.5)):
        x = torch.randn(ROWS, n, generator=g0) * (4.0 * torch.rand(ROWS, 1, generator=g0) + 0.2); run(x, ids, t, tp, seed, "random"); seed += ROWS
        run((x * 3).to(torch.bfloat16).float(), ids, t, tp, seed, "bf16 logits"); seed += ROWS
        run((x * 2).round() / 2, ids, t, tp, seed, "ties (half-integer logits)"); seed += ROWS
        # at the top-p threshold: the smallest token's probability near 1 - top_p
        p = torch.rand(ROWS, n, generator=g0) + 0.05; p[:, 0] = 0.0; p = p / p.sum(-1, keepdim=True) * (1.0 - (1.0 - tp) * (1 + 1e-3 * torch.randn(ROWS, 1, generator=g0))).clamp(0.01, 0.999)
        p[:, 0] = 1.0 - p.sum(-1); p = p.clamp_min(1e-6); run(torch.log(p) * t, ids, t, tp, seed, "at the threshold"); seed += ROWS
check("S1 sampler on synthetic rows", bad == 0, f"{cases - bad} of {cases} rows give the Python token" + ("; first differences: " + json.dumps(examples[:4]) if bad else ""))
R["S1"] = {"cases": cases, "different": bad, "examples": examples[:12]}
# ---- S2
LG = []; TK = []; VO = []
ids_h = model.lm_head.ids.tolist(); _fw = model.lm_head.forward; _rm = vv_fast.row_multinomial; _rs = vv_fast.row_sample
LAST = [None]
def head_rec(h): o = _fw(h); LAST[0] = o[:, -1, ids_h].reshape(-1).float().cpu(); return o   # the head also runs on the negative side's own forward
def multi_rec(p, g): t = _rm(p, g); TK.append(int(t.reshape(-1)[0])); LG.append(LAST[0]); return t   # the logits this draw was made from
def voice_rec(enc, tok): VO.append([int(m.shape[0]) * int(m.shape[1]) for m in enc.mean]); return _rs(enc, tok)
model.lm_head.forward = head_rec; vv_fast.row_multinomial = multi_rec; vv_fast.row_sample = voice_rec
import vibevoice_turbo.vv_voicecache as vc
TEXT = ("Speaker 1: Did the ferry come in this morning?\nSpeaker 2: It did, an hour late, with the mail and two crates of oranges.\n"
        "Speaker 1: Then the road over the hill must be open again.\nSpeaker 2: Open, but nobody has taken a cart across it yet.")
def render(tag, seed, text=TEXT, voices=("en-Alice_woman.wav", "en-Frank_man.wav")):
    LG.clear(); TK.clear(); VO.clear()
    j = ns["confine"](ns["request_jobs"]("/batch", {"jobs": [{"text": text, "speakers": list(voices), "out": f"t5b_{tag}.wav", "seed": seed, "autocorrect": False}]}))
    res = ns["render_batch"](j); print(tag, {"steps": len(TK), "audio_s": res[0].get("audio_s"), "error": res[0].get("error"), "voices": list(VO)}, flush=True)
    return [x.clone() for x in LG], list(TK), [list(v) for v in VO]
import inspect
print("INFO row_sample is called from:", "vv_voicecache" if "row_sample" in inspect.getsource(vc.install) else "?", flush=True)
S2 = []; DIFF = ns["proc"].tokenizer.speech_diffusion_id if "proc" in ns else None
tok = None
for k, v in ns.items():
    if hasattr(v, "tokenizer") and hasattr(getattr(v, "tokenizer"), "speech_diffusion_id"): tok = v.tokenizer
DIFF = tok.speech_diffusion_id; print("INFO valid ids (head order):", ids_h, "diffusion", DIFF, "start", tok.speech_start_id, "end", tok.speech_end_id, "eos", tok.eos_token_id, "bos", getattr(tok, "bos_token_id", None), flush=True)
for tag, seed in (("a", 1234), ("b", 77)):
    lg, tk, vo = render(tag, seed); s = vv_native.Stream(seed); ok = len(lg) == len(tk) and len(tk) > 10; mism = []; held = {st for st, _ in vv_fast._TAIL_LOG}
    for sizes in vo:
        for n in sizes: s.randn(1); s.randn(n)
    for i, (l, t) in enumerate(zip(lg, tk)):
        u = float(s.rand(1)[0]); nt = ids_h[int(vv_native.sample_tokens(l.numpy()[None], np.array([u], dtype=np.float32), True, 0.8, 0.95)[0])]
        if nt != t: mism.append((i, t, nt))
        if t == DIFF or i in held: s.randn(64)   # a held speech_end renders a frame too
    S2.append({"take": tag, "seed": seed, "steps": len(tk), "voice_draws": vo, "mismatches": mism[:5], "n_mismatch": len(mism), "ok": ok, "held_steps": sorted(held)})
model.lm_head.forward = _fw; vv_fast.row_multinomial = _rm; vv_fast.row_sample = _rs
R["S2"] = S2
check("S2 sampler and stream inside a render", all(x["ok"] and x["n_mismatch"] == 0 and x["voice_draws"] for x in S2), "; ".join(f"seed {x['seed']}: {x['steps'] - x['n_mismatch']} of {x['steps']} steps give the loop's token (voice draws {x['voice_draws']})" + (f", first mismatches {x['mismatches']}" if x["n_mismatch"] else "") for x in S2))
# ---- C
sch = inner.noise_scheduler; C = []
import copy
for S in (5, 7, 10, 20):
    s2 = copy.deepcopy(sch); s2.set_timesteps(S); st = (s2, S, s2.timesteps, s2.sigmas, s2.num_inference_steps, True)
    py = vv_native.solver_coefficients(s2, st); ts, sg, co = vv_native.solver_tables(S, sch.config.num_train_timesteps)
    e = max(abs(x - y) / max(abs(y), 1e-3) for rn, rp in zip(co, py) for x, y in zip(rn, rp))
    C.append({"steps": S, "timesteps_equal": ts == s2.timesteps.tolist(), "sigma_max_rel": max(abs(x - y) / max(abs(y), 1e-6) for x, y in zip(sg, s2.sigmas.tolist())), "coef_max_rel": e})
R["C"] = C
check("C solver tables against the scheduler", all(c["timesteps_equal"] and c["sigma_max_rel"] < 1e-6 and c["coef_max_rel"] < 1e-5 for c in C), json.dumps(C))
print("INFO scheduler config:", {k: sch.config[k] for k in ("algorithm_type", "solver_type", "solver_order", "prediction_type", "beta_schedule", "final_sigmas_type", "timestep_spacing", "lower_order_final", "thresholding")}, "steps", model.ddpm_inference_steps, flush=True)
# ---- E
like = torch.zeros(2, head.cond_proj.weight.shape[0], device=dev, dtype=torch.bfloat16); st, te = vv_fast._diff_tables(model, head, like); E = []
for k, t in enumerate(st[2].tolist()):
    nat = vv_native.temb(head, t, rows=2); ref = te[k]
    E.append({"t": t, "identical": int((nat == ref).sum()), "of": ref.numel(), "max_abs": float((nat.float() - ref.float()).abs().max()), "scale": float(ref.float().abs().max()), "rel": float((nat.float() - ref.float()).norm() / ref.float().norm())})
R["E"] = E
check("E timestep embeddings", all(e["rel"] < 5e-3 for e in E), "; ".join(f"t={e['t']}: {e['identical']} of {e['of']} identical, relative difference {e['rel']:.5f}" for e in E))
# ---- R
D = lm.config.hidden_size // lm.config.num_attention_heads; N = 8192; cos_t, sin_t = vv_native._table(model, N)
inv_m = lm.rotary_emb.inv_freq.float().cpu().tolist(); inv_f = [float(np.float32(1.0) / np.float32(lm.config.rope_theta) ** (np.float32(i) / np.float32(D))) for i in range(0, D, 2)]
RR = {}
for name, inv in (("model inv_freq", inv_m), ("formula", inv_f)):
    c, s_ = vv_native.rope_table(N, D, inv); RR[name] = {"cos_identical": int((c == cos_t).sum()), "sin_identical": int((s_ == sin_t).sum()), "of": cos_t.numel(), "max_abs": float(max((c.float() - cos_t.float()).abs().max(), (s_.float() - sin_t.float()).abs().max()))}
RR["inv_freq_dtype"] = str(lm.rotary_emb.inv_freq.dtype); RR["formula_equals_model"] = inv_m == inv_f; RR["formula_bf16_equals_model"] = [float(torch.tensor(x).to(torch.bfloat16).float()) for x in inv_f] == inv_m
R["R"] = RR
check("R position tables from the model's inv_freq", RR["model inv_freq"]["cos_identical"] == RR["model inv_freq"]["of"] == RR["model inv_freq"]["sin_identical"], json.dumps(RR))
# ---- H
g1 = torch.Generator().manual_seed(3); h = (torch.randn(64, lm.config.hidden_size, generator=g1) * 3).to(dev, torch.bfloat16); w = model.lm_head.w.contiguous(); nv = w.shape[0]
ref = model.lm_head(h)[:, ids_h]; out = torch.empty(64, nv, device=dev, dtype=torch.bfloat16)
vv_native._lib().vvn_linear_bf16.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3
rc = vv_native._lib().vvn_linear_bf16(h.data_ptr(), w.data_ptr(), None, out.data_ptr(), 64, nv, lm.config.hidden_size)
R["H"] = {"rc": rc, "identical": int((out == ref).sum()), "of": ref.numel(), "max_abs": float((out.float() - ref.float()).abs().max())}
check("H token head on the valid tokens", rc == 0 and R["H"]["max_abs"] <= 0.0626, json.dumps(R["H"]))
json.dump(R, open(os.path.join(OUT, "t5b_result.json"), "w"), indent=1)
bad_ = [k for k, v in R["checks"].items() if not v]; print(f"{len(R['checks']) - len(bad_)} PASS, {len(bad_)} FAIL of {len(R['checks'])}"); sys.exit(1 if bad_ else 0)
