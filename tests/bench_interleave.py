#!/usr/bin/env python
"""bench_interleave.py: a lever's speed gain against its NEIGHBOURING baseline runs, in one process (one model load).
Arms run interleaved, baseline first and last: base, L1, base, L2, base, L1, base, L2, ..., base. Each round renders one passage at batch
1 (round k: passage k mod n, the same passage and seed for every arm in the round) and all passages at batch --batch. A lever's gain at
one slot = its mean step ms / the mean of the two baseline runs just before and after it. So drift between arms (host load, clocks)
shows up in the baselines on both sides instead of in the gain. Guards and settings as bench_bundle.py (heal off, per-row streams,
sampling 0.8 / 0.95, cfg 1.3, 7 steps). Levers: fused_norms, fuse_projections, standard_weights (switched on and off in place between runs; standard_weights and fuse_projections are not combinable, run them in separate invocations).
Run:  python tests/bench_interleave.py OUT --texts TEXTS.json [--voice-dir DIR] [--model PATH] [--rounds 4] [--batch 4]
"""
import argparse, json, os, sys, time
ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("out"); ap.add_argument("--texts", required=True); ap.add_argument("--voice-dir", default=None)
ap.add_argument("--model", default=os.environ.get("VV_MODEL", "vibevoice/VibeVoice-7B")); ap.add_argument("--rounds", type=int, default=4)
ap.add_argument("--batch", type=int, default=4); ap.add_argument("--levers", nargs="+", default=["fused_norms", "fuse_projections"], help="fused_norms fuse_projections standard_weights")
ap.add_argument("--seed", type=int, default=3234)
a = ap.parse_args()
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.makedirs(a.out, exist_ok=True); os.environ.setdefault("VV_VOICECACHE", os.path.join(a.out, "cache"))
import torch
from vibevoice.modular.modeling_vibevoice_inference import VibeVoiceForConditionalGenerationInference
from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor
from vibevoice_turbo import vv_fast, vv_voicecache, vv_rollback


def log(*x): print(time.strftime("%H:%M:%S"), *x, flush=True)


T = json.load(open(a.texts)); vd = a.voice_dir or T["voice_dir"]; P = T["passages"]
proc = VibeVoiceProcessor.from_pretrained(a.model)
model = VibeVoiceForConditionalGenerationInference.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
model.eval(); model.set_ddpm_inference_steps(num_steps=7)
vv_fast.few_row_head(model, proc.tokenizer); vv_voicecache.install(model); vv_fast.gqa_attention(True); vv_fast.merged_pass(model, slab=True)
vv_rollback.install(model); vv_rollback.Watch.SAVE_EVERY = 2
GUARDS = tuple(g for g in vv_rollback.DEFAULT_GUARDS + ("ast",) if g != "gap")
SAMP = {"do_sample": True, "temperature": 0.8, "top_p": 0.95}
if "fuse_projections" in a.levers:
    vv_fast.fuse_projections(model)                   # built once; switched off/on below by hiding the fused weights
FQ = [(getattr(L.self_attn, "_vv_qkv", None), getattr(L.mlp, "_vv_gu", None)) for L in model.model.language_model.layers]
MEM_BF16 = torch.cuda.memory_allocated() / 2**30   # before any weight swap
STD = []   # standard_weights arm: (parent, name, bf16 Linear, 8-bit module) for every swapped linear; both are kept so the arm can switch in place
if "standard_weights" in a.levers:
    import torch.nn as nn
    roots = [model.model.language_model.layers] + list(model.model.prediction_head.layers)
    for root in roots:
        for parent in root.modules():
            for nm, ch in list(parent.named_children()):
                if isinstance(ch, nn.Linear) and ch.in_features >= 128 and ch.in_features % 128 == 0: STD.append([parent, nm, ch, None])
    vv_fast.w8_weights(model)
    for e in STD: e[3] = getattr(e[0], e[1])
    print("standard_weights linears:", len(STD), flush=True)


def arm(name):
    vv_fast.fused_norms(model, name == "fused_norms")
    for L, (q, g) in zip(model.model.language_model.layers, FQ):
        L.self_attn._vv_qkv, L.mlp._vv_gu = (q, g) if name == "fuse_projections" else (None, None)
    for p_, nm_, bf_, w8_ in STD: setattr(p_, nm_, w8_ if name == "standard_weights" else bf_)


def tree_state(root, model):
    """What a run actually used: the tree's commit (a COMMIT file written when the tree was exported, if any), the AST dtype in force,
    and the levers active in the model (RMSNorm modules swapped by fused_norms, decoder layers with fused projections)."""
    c = os.path.join(root, "COMMIT")
    L = model.model.language_model.layers
    return {"commit": open(c).read().strip() if os.path.exists(c) else None, "ast_dtype": str(getattr(vv_rollback, "AST_DTYPE", torch.float32)),
            "ast_every": vv_rollback.Watch.AST_EVERY_S, "fused_norm_modules": sum(1 for m in model.modules() if getattr(m, "_vv_norm", False)),
            "fused_qkv_layers": sum(1 for x in L if getattr(x.self_attn, "_vv_qkv", None) is not None),
            "fused_gu_layers": sum(1 for x in L if getattr(x.mlp, "_vv_gu", None) is not None),
            "w8_modules_on": sum(1 for m in model.modules() if hasattr(m, "w_fp8")),
            "gpu_gib_allocated": round(torch.cuda.memory_allocated() / 2**30, 2)}


class TimedWatch(vv_rollback.BatchWatch):
    def tick(self, step, chunks, fin):
        self.ts.append(time.perf_counter()); return super().tick(step, chunks, fin)


def render(idx, seed):
    texts = [P[i]["text"] for i in idx]; voices = [[os.path.join(vd, P[i]["voice"])] for i in idx]
    inputs = proc(text=texts, voice_samples=voices, padding=True, return_tensors="pt", return_attention_mask=True)
    inputs = {k: (v.to("cuda") if torch.is_tensor(v) else v) for k, v in inputs.items()}
    n = len(idx); W = TimedWatch(n, mode="live", seed=seed, back=0.5, heal=False, guards=GUARDS, log=lambda m: None); W.ts = []
    for r, w in enumerate(W.rows): w.seed = seed + r
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    vv_rollback._RB[0] = W; vv_fast._ROWGEN[0] = [torch.Generator(device="cuda").manual_seed(seed + r) for r in range(n)]
    vv_fast._VOICE_ROWS[0] = list(range(n))
    try:
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t = time.time()
        out = model.generate(**inputs, max_new_tokens=None, cfg_scale=1.3, tokenizer=proc.tokenizer, generation_config=SAMP,
                             verbose=False, is_prefill=True, max_length_times=4)
        torch.cuda.synchronize(); wall = time.time() - t
    finally:
        vv_rollback._RB[0] = None; vv_fast._ROWGEN[0] = None; vv_fast._VOICE_ROWS[0] = None
    aud = sum(0 if s is None else s.shape[-1] for s in out.speech_outputs) / 24000
    dd = [b - x for x, b in zip(W.ts[:-1], W.ts[1:])]; d = dd[10:]; late = dd[int(0.6 * len(dd)): int(0.9 * len(dd))]
    return {"rtf": round(wall / aud, 4), "steps": W.steps, "rollbacks": W.rollbacks, "step_ms": round(1000 * sum(d) / max(len(d), 1), 2),
            "step_ms_late": round(1000 * sum(late) / max(len(late), 1), 2), "load": float(open("/proc/loadavg").read().split()[0]),
            "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2), "audio_s": round(aud, 2)}


R = {"gib_allocated_bf16_only": round(MEM_BF16, 2), "model": a.model, "levers": a.levers, "rounds": a.rounds, "batch": a.batch, "gpu": torch.cuda.get_device_name(0), "runs": []}
arm("final"); render([0], a.seed + 999)                          # warm-up
seq = []
for k in range(a.rounds):
    for lv in a.levers: seq += [("final", k), (lv, k)]
seq.append(("final", a.rounds - 1))
for i, (name, k) in enumerate(seq):
    arm(name); b1 = render([k % len(P)], a.seed + 100 * k); bn = render([j % len(P) for j in range(a.batch)], a.seed + 100 * k + 50)
    R["runs"].append({"slot": i, "arm": name, "round": k, "b1": b1, "bn": bn, "state": tree_state(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), model)}); log(json.dumps(R["runs"][-1]))
    json.dump(R, open(f"{a.out}/interleave.json", "w"), indent=1)
G = {}                                                          # each lever slot vs the mean of its two neighbouring final slots
for i, r in enumerate(R["runs"]):
    if r["arm"] == "final": continue
    lo, hi = R["runs"][i - 1], R["runs"][i + 1]
    for b in ("b1", "bn"):
        for m in ("step_ms", "step_ms_late"):
            ref = (lo[b][m] + hi[b][m]) / 2
            G.setdefault(r["arm"], {}).setdefault(f"{b}_{m}", []).append(round(100 * (r[b][m] / ref - 1), 2))
R["gain_vs_neighbours_pct"] = G
json.dump(R, open(f"{a.out}/interleave.json", "w"), indent=1); log("gain vs neighbouring final runs (%):", json.dumps(G)); log("DONE")
