#!/usr/bin/env python
"""bench_bundle.py: render speed with the speedups and the guard as examples/serve.py sets them, for a before/after comparison.
Production settings (no deterministic mode): few-row head, voice cache, GQA attention, merged pass with the slab, vv_rollback with
BatchWatch live (DEFAULT_GUARDS + ast, without gap; heal off: a row that gives up is only reported), per-row streams, sampling at
temperature 0.8 / top-p 0.95, cfg 1.3, 7 diffusion steps, tail hold on, max_length_times 4. Optional speedups (--extra) are applied
only when named, so an older tree runs the same script.
Per rep: every text alone at batch 1, one after another, then all of them in one batch. Reported per run: render s, audio s, render s
per audio s, loop steps (from the guard's tick count), mean step ms over steps 10..end and over 60-90% of the loop (step_ms_late, as S0;
timestamps at each guard tick), rollbacks. Heal is off on purpose: a batch-1 heal's render time would bury per-step differences.
Texts: a JSON file {"passages": [{"name", "voice", "text"}, ...], "voice_dir": DIR}; the first --n passages are used.
Run:  python tests/bench_bundle.py OUT --texts TEXTS.json [--voice-dir DIR] [--model PATH] [--lib TREE] [--extra ...] [--reps 2]
      [--b1-n K] [--batch N] [--ast-dtype float16] [--ast-every 1.0]
"""
import argparse, json, os, sys, time
ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("out"); ap.add_argument("--texts", required=True); ap.add_argument("--voice-dir", default=None)
ap.add_argument("--model", default=os.environ.get("VV_MODEL", "vibevoice/VibeVoice-7B")); ap.add_argument("--lib", default=None)
ap.add_argument("--extra", nargs="*", default=[]); ap.add_argument("--reps", type=int, default=2); ap.add_argument("--n", type=int, default=4)
ap.add_argument("--seed", type=int, default=1234); ap.add_argument("--b1-n", type=int, default=None, help="passages run at batch 1 (default all)")
ap.add_argument("--batch", type=int, default=None, help="rows in the batched run: the passages cycled (default: one row each)")
ap.add_argument("--ast-dtype", default=None, help="vv_rollback.AST_DTYPE (default: the tree's own)"); ap.add_argument("--ast-every", type=float, default=None)
a = ap.parse_args()
sys.path.insert(0, os.path.abspath(a.lib) if a.lib else os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.makedirs(a.out, exist_ok=True); os.environ.setdefault("VV_VOICECACHE", os.path.join(a.out, "cache"))
import torch
from vibevoice.modular.modeling_vibevoice_inference import VibeVoiceForConditionalGenerationInference
from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor
import vibevoice_turbo
from vibevoice_turbo import vv_fast, vv_voicecache, vv_rollback


def log(*x): print(time.strftime("%H:%M:%S"), *x, flush=True)


T = json.load(open(a.texts)); vd = a.voice_dir or T["voice_dir"]; P = T["passages"][: a.n]
proc = VibeVoiceProcessor.from_pretrained(a.model)
model = VibeVoiceForConditionalGenerationInference.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
model.eval(); model.set_ddpm_inference_steps(num_steps=7)
vv_fast.few_row_head(model, proc.tokenizer); vv_voicecache.install(model); vv_fast.gqa_attention(True); vv_fast.merged_pass(model, slab=True)
for name in a.extra:
    getattr(vv_fast, name)(model)
vv_rollback.install(model); vv_rollback.Watch.SAVE_EVERY = 2
if a.ast_dtype: vv_rollback.AST_DTYPE = getattr(torch, a.ast_dtype)
if a.ast_every: vv_rollback.Watch.AST_EVERY_S = a.ast_every
GUARDS = tuple(g for g in vv_rollback.DEFAULT_GUARDS + ("ast",) if g != "gap")
SAMP = {"do_sample": True, "temperature": 0.8, "top_p": 0.95}
log("vibevoice_turbo from", os.path.dirname(vibevoice_turbo.__file__), "extra", a.extra, "AST dtype", getattr(vv_rollback, "AST_DTYPE", torch.float32))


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
        torch.cuda.synchronize(); t = time.time()
        out = model.generate(**inputs, max_new_tokens=None, cfg_scale=1.3, tokenizer=proc.tokenizer, generation_config=SAMP,
                             verbose=False, is_prefill=True, max_length_times=4)
        torch.cuda.synchronize(); wall = time.time() - t
    finally:
        vv_rollback._RB[0] = None; vv_fast._ROWGEN[0] = None; vv_fast._VOICE_ROWS[0] = None
    aud = sum(0 if s is None else s.shape[-1] for s in out.speech_outputs) / 24000
    dd = [b - x for x, b in zip(W.ts[:-1], W.ts[1:])]; d = dd[10:]; late = dd[int(0.6 * len(dd)): int(0.9 * len(dd))]
    return {"texts": [P[i]["name"] for i in idx], "render_s": round(wall, 2), "audio_s": round(aud, 2), "rtf": round(wall / aud, 4),
            "steps": W.steps, "redone": W.redone, "rollbacks": W.rollbacks, "step_ms": round(1000 * sum(d) / max(len(d), 1), 2), "step_ms_late": round(1000 * sum(late) / max(len(late), 1), 2),
            "ast_s": round(sum(w.ast_s for w in W.rows), 2)}


R = {"model": a.model, "lib": os.path.dirname(vibevoice_turbo.__file__), "extra": a.extra, "gpu": torch.cuda.get_device_name(0),
     "ast_dtype": str(getattr(vv_rollback, "AST_DTYPE", torch.float32)), "ast_every": vv_rollback.Watch.AST_EVERY_S, "runs": []}
R["tree"] = tree_state(os.path.dirname(os.path.dirname(os.path.abspath(vibevoice_turbo.__file__))), model); log("tree", json.dumps(R["tree"]))
render([0], a.seed + 999)   # warm-up: AST load, voice cache, kernels
for rep in range(a.reps):
    tot = {"render_s": 0.0, "audio_s": 0.0, "steps": 0, "ms": 0.0}
    if a.b1_n != 0:
        for i in range(len(P) if a.b1_n is None else a.b1_n):
            r = render([i], a.seed + 100 * rep + i); r.update(rep=rep, batch=1); R["runs"].append(r); log(json.dumps(r))
            tot["render_s"] += r["render_s"]; tot["audio_s"] += r["audio_s"]
        R["runs"].append({"rep": rep, "batch": 1, "total": True, "render_s": round(tot["render_s"], 2), "audio_s": round(tot["audio_s"], 2),
                          "rtf": round(tot["render_s"] / tot["audio_s"], 4)})
        log("batch-1 total", json.dumps(R["runs"][-1]))
    nb = a.batch or len(P)
    r = render([i % len(P) for i in range(nb)], a.seed + 100 * rep + 50); r.update(rep=rep, batch=nb); R["runs"].append(r); log(json.dumps(r))
    json.dump(R, open(f"{a.out}/bench.json", "w"), indent=1)
log("DONE")
