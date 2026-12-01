#!/usr/bin/env python
"""lever_check.py: what an opt-in lever does to the audio. Two parts.
  diverge  Deterministic mode, greedy decoding, the speedups and the live guard as examples/serve.py sets them (heal off). Each lever
           ALONE vs the baseline (no lever, AST float32), same texts and seed, batch 1 and batch 3: per row, bit-identical or not,
           and the first differing sample (seconds).
  glitch   Sampling as in production (temperature 0.8, top-p 0.95, per-row streams), the guard's detectors in DETECTION-ONLY mode
           (BatchWatch mode "dry": nothing is rolled back, every detection is recorded as an issue, one per incident per guard kind,
           as vv_rollback.scan does), heal off. Texts: each paragraph line of each passage on its own (short takes). The baseline and
           each lever render every text with every seed, in batches of --batch (a row's stream is seeded by seed + its position, the
           same on both sides), so takes pair by (text, seed). Reported: issues per audio minute and per guard kind, takes with an
           issue, and the paired sign test on the per-take issue count (lever worse / better / tie). A changed take is a new sample:
           read the result as "no measured change at n" or as a measured change, never as a pass; under 40 pairs it is inconclusive.
Levers: fused_norms, fuse_projections, standard_weights (vv_fast functions), ast_fp16 (vv_rollback.AST_DTYPE = float16).
Run:  python tests/lever_check.py OUT --texts TEXTS.json --voice-dir DIR [--model PATH] [--parts diverge glitch]
      [--levers fused_norms fuse_projections ast_fp16] [--seeds 11 22 33 44] [--batch 4]
"""
import argparse, json, os, sys, time
ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("out"); ap.add_argument("--texts", required=True); ap.add_argument("--voice-dir", default=None)
ap.add_argument("--model", default=os.environ.get("VV_MODEL", "vibevoice/VibeVoice-7B"))
ap.add_argument("--parts", nargs="+", default=["diverge", "glitch"])
ap.add_argument("--levers", nargs="+", default=["fused_norms", "fuse_projections", "ast_fp16"])
ap.add_argument("--ast-dtype", default=None, help="vv_rollback.AST_DTYPE for the whole run (the shipped default is float16)")
ap.add_argument("--voice-limits", action="store_true", help="the guards' per-voice floor limit and lead-in limit (margin 8 dB) as examples/serve.py sets them "
                "(default: the fixed limits, as the S2 runs)")
ap.add_argument("--save-wavs", action="store_true", help="glitch part: save every take as OUT/wav/{arm}_{text}_{seed}.wav (arm baseline = default)")
ap.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33, 44]); ap.add_argument("--batch", type=int, default=4)
a = ap.parse_args()
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.makedirs(a.out, exist_ok=True); os.environ.setdefault("VV_VOICECACHE", os.path.join(a.out, "cache"))
import numpy as np, torch, soundfile as sf
from vibevoice.modular.modeling_vibevoice_inference import VibeVoiceForConditionalGenerationInference
from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor
from vibevoice_turbo import vv_fast, vv_voicecache, vv_rollback


def log(*x): print(time.strftime("%H:%M:%S"), *x, flush=True)


T = json.load(open(a.texts)); vd = a.voice_dir or T["voice_dir"]; P = T["passages"]
LINES = [{"name": f'{p["name"]}_{i}', "voice": p["voice"], "text": l.strip()} for p in P for i, l in enumerate(p["text"].splitlines()) if l.strip()]
proc = VibeVoiceProcessor.from_pretrained(a.model)
model = VibeVoiceForConditionalGenerationInference.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
model.eval(); model.set_ddpm_inference_steps(num_steps=7)
vv_fast.few_row_head(model, proc.tokenizer); vv_voicecache.install(model); vv_fast.gqa_attention(True); vv_fast.merged_pass(model, slab=True)
vv_rollback.install(model); vv_rollback.Watch.SAVE_EVERY = 2
if a.ast_dtype: vv_rollback.AST_DTYPE = getattr(torch, a.ast_dtype)
GUARDS = tuple(g for g in vv_rollback.DEFAULT_GUARDS + ("ast",) if g != "gap")
R = {"voice_limits": bool(a.voice_limits), "ast_dtype": str(vv_rollback.AST_DTYPE), "model": a.model, "levers": a.levers, "guards": GUARDS}
def save(): json.dump(R, open(f"{a.out}/result.json", "w"), indent=1)


def lever(name, on):
    """Turn one lever on or off (fuse_projections cannot be undone in place: it only changes _dual_forward, which reads _vv_qkv/_vv_gu)."""
    if name == "fused_norms": vv_fast.fused_norms(model, on)
    elif name == "standard_weights":   # no undo (the bf16 weights are freed): only valid as the LAST lever, after the baseline arm
        if on and not hasattr(model.model.language_model.layers[0].self_attn.q_proj, "w_fp8"): vv_fast.w8_weights(model); torch.cuda.empty_cache()
    elif name == "ast_fp16": vv_rollback.AST_DTYPE = torch.float16 if on else torch.float32
    elif name == "fuse_projections":
        if on: vv_fast.fuse_projections(model)
        else:
            for L in model.model.language_model.layers:
                L.self_attn._vv_qkv = None; L.mlp._vv_gu = None


def render(idx, seed, samp, mode, src=None):
    src = src or P; texts = [src[i]["text"] for i in idx]; voices = [[os.path.join(vd, src[i]["voice"])] for i in idx]
    inputs = proc(text=texts, voice_samples=voices, padding=True, return_tensors="pt", return_attention_mask=True)
    inputs = {k: (v.to("cuda") if torch.is_tensor(v) else v) for k, v in inputs.items()}
    FL = LL = None
    if a.voice_limits:   # each row's own reference clips set its floor and lead-in limits, as serve.py does
        vs = [[os.path.join(vd, src[i]["voice"])] for i in idx]
        FL = [vv_rollback.floor_limits(v) for v in vs]; LL = [vv_rollback.lead_limits(v, limit=8) for v in vs]
    n = len(idx); W = vv_rollback.BatchWatch(n, mode=mode, seed=seed, back=0.5, heal=False, guards=GUARDS, log=lambda m: None, floors=FL, leads=LL)
    for r, w in enumerate(W.rows):
        w.seed = seed + r
        if mode == "dry": w.gave_up = (0.0, "detection only: record every detection")
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    vv_rollback._RB[0] = W; vv_fast._ROWGEN[0] = [torch.Generator(device="cuda").manual_seed(seed + r) for r in range(n)]
    vv_fast._VOICE_ROWS[0] = list(range(n))
    try:
        out = model.generate(**inputs, max_new_tokens=None, cfg_scale=1.3, tokenizer=proc.tokenizer, generation_config=samp,
                             verbose=False, is_prefill=True, max_length_times=4)
    finally:
        vv_rollback._RB[0] = None; vv_fast._ROWGEN[0] = None; vv_fast._VOICE_ROWS[0] = None
    aud = [s.float().cpu().flatten().numpy() for s in out.speech_outputs]
    return aud, W


if "diverge" in a.parts:
    torch.use_deterministic_algorithms(True, warn_only=True); torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    G = {"do_sample": False}; cases = {"b1": [0], "b3": [1, 2, 3]}
    base = {c: render(ix, 1234, G, "live")[0] for c, ix in cases.items()}
    R["diverge"] = {}
    for lv in a.levers:
        lever(lv, True); res = {}
        for c, ix in cases.items():
            aud = render(ix, 1234, G, "live")[0]; rows = []
            for x, y in zip(base[c], aud):
                k = min(len(x), len(y)); d = np.nonzero(x[:k] != y[:k])[0]
                rows.append({"identical": bool(len(x) == len(y) and not len(d)), "s": [round(len(x) / 24000, 2), round(len(y) / 24000, 2)],
                             "first_diff_s": None if not len(d) and len(x) == len(y) else round((int(d[0]) if len(d) else k) / 24000, 3)})
            res[c] = rows
        lever(lv, False); R["diverge"][lv] = res; log("diverge", lv, json.dumps(res)); save()
    torch.use_deterministic_algorithms(False); torch.backends.cudnn.deterministic = False

if "glitch" in a.parts:
    from scipy.stats import binomtest
    S = {"do_sample": True, "temperature": 0.8, "top_p": 0.95}; R["glitch"] = {"texts": [l["name"] for l in LINES], "seeds": a.seeds}; per = {}
    groups = [list(range(k, min(k + a.batch, len(LINES)))) for k in range(0, len(LINES), a.batch)]
    for lv in ["baseline"] + a.levers:
        if lv != "baseline": lever(lv, True)
        kinds, takes = {}, {}
        for sd in a.seeds:
            for g in groups:
                aud, W = render(g, sd, S, "dry", LINES)
                for i, w, x in zip(g, W.rows, aud):
                    takes[(i, sd)] = (len(w.issues), len(x) / 24000)
                    if a.save_wavs:
                        os.makedirs(f"{a.out}/wav", exist_ok=True); sf.write(f"{a.out}/wav/{'default' if lv == 'baseline' else lv}_{LINES[i]['name']}_{sd}.wav", x, 24000)
                    for it in w.issues:
                        k = it["rule"].split()[0].rstrip(":"); kinds[k] = kinds.get(k, 0) + 1
        per[lv] = takes; tot = sum(n for n, _ in takes.values()); aud_s = sum(s_ for _, s_ in takes.values())
        g_ = {"takes": len(takes), "audio_min": round(aud_s / 60, 2), "issues": tot, "issues_per_min": round(tot / (aud_s / 60), 3),
              "takes_with_issue": sum(1 for n, _ in takes.values() if n), "by_kind": dict(sorted(kinds.items()))}
        if lv != "baseline":
            b = per["baseline"]; keys = sorted(set(b) & set(takes))
            worse = sum(1 for k in keys if takes[k][0] > b[k][0]); better = sum(1 for k in keys if takes[k][0] < b[k][0])
            g_["paired"] = {"n": len(keys), "worse": worse, "better": better, "ties": len(keys) - worse - better,
                            "sign_test_p": round(binomtest(worse, worse + better, 0.5).pvalue, 3) if worse + better else None,
                            "reading": ("inconclusive (n < 40)" if len(keys) < 40 else "no measured change at n=%d" % len(keys)
                                        if (worse + better == 0 or binomtest(worse, worse + better, 0.5).pvalue >= 0.05) else
                                        "measured change at n=%d (%s)" % (len(keys), "worse" if worse > better else "better"))}
            lever(lv, False)
        g_["per_take"] = {f"{LINES[i]['name']}_{sd}": n for (i, sd), (n, _) in sorted(takes.items())}   # issues per take, so a paired split can be re-derived
        R["glitch"][lv] = g_; log("glitch", lv, json.dumps({k: v for k, v in g_.items() if k != "per_take"})); save()
log("DONE")
