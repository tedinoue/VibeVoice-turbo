#!/usr/bin/env python
"""test_bundle_parity.py: does a code change leave the rendered audio bit for bit the same? Deterministic mode.
Renders a fixed set of cases with the speedups and the guard set up as examples/serve.py sets them (few-row head, voice cache, GQA
attention, merged pass with the slab, vv_rollback installed, Watch.SAVE_EVERY 2, back 0.5 s, guards = DEFAULT_GUARDS + ast without gap,
heal off), sampling at temperature 0.8 / top-p 0.95, cfg 1.3, 7 diffusion steps, tail hold on. Optional speedups (fused_norms,
fuse_projections) are applied only when --extra names them, so a tree that lacks them runs the same cases.
Cases:  b1_guarded   batch 1, per-row streams, live BatchWatch           b3_guarded   batch 3, per-row streams, live BatchWatch
        b3_plain     batch 3, per-row streams, no guard (merged generate)  b2_global    batch 2, global RNG (no per-row streams), no guard
Run once with the old tree (--lib OLD_TREE) to write a reference, then with the new tree and --ref: every row of every case must be
bit-identical (same length, same samples), and the guard's events must match.
--syncs: also count the synchronizing CUDA calls per loop step (torch.cuda.set_sync_debug_mode('warn'), one record per call, grouped
by source line) on b1_guarded and b3_guarded. Counting adds CPU work, so a --syncs run is not a timing run.
Run:  python tests/test_bundle_parity.py OUT --voices V1.wav V2.wav [--model PATH] [--lib TREE] [--ref REF_OUT] [--syncs]
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import hashlib, json, sys, time, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common


def extra_args(ap):
    ap.add_argument("--lib", default=None, help="repository tree to import vibevoice_turbo from (default: this one)")
    ap.add_argument("--ref", default=None, help="output directory of a reference run to compare against")
    ap.add_argument("--syncs", action="store_true", help="count synchronizing CUDA calls per loop step")
    ap.add_argument("--cases", nargs="+", default=None, help="subset of cases to run")
    ap.add_argument("--extra", nargs="*", default=[], help="optional speedups to apply: fused_norms fuse_projections")
    ap.add_argument("--seed", type=int, default=1234)


args = common.parse_args(__doc__.splitlines()[0], extra=extra_args)
if args.lib:
    sys.path.insert(0, os.path.abspath(args.lib))
OUT = args.out
os.environ.setdefault("VV_VOICECACHE", os.path.join(OUT, "cache"))
import numpy as np, torch
torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
from vibevoice.modular.modeling_vibevoice_inference import VibeVoiceForConditionalGenerationInference
from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor
import vibevoice_turbo
from vibevoice_turbo import vv_fast, vv_voicecache, vv_rollback


def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)


log("vibevoice_turbo from", os.path.dirname(vibevoice_turbo.__file__))
V1, V2 = args.voices
proc = VibeVoiceProcessor.from_pretrained(args.model)
model = VibeVoiceForConditionalGenerationInference.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
model.eval(); model.set_ddpm_inference_steps(num_steps=7)
vv_fast.few_row_head(model, proc.tokenizer); vv_voicecache.install(model); vv_fast.gqa_attention(True); vv_fast.merged_pass(model, slab=True)
for name in args.extra:
    getattr(vv_fast, name)(model)
MERGED = model.generate; vv_rollback.install(model); GUARDED = model.generate; model.generate = MERGED; vv_rollback.Watch.SAVE_EVERY = 2
GUARDS = tuple(g for g in vv_rollback.DEFAULT_GUARDS + ("ast",) if g != "gap")
SAMP = {"do_sample": True, "temperature": 0.8, "top_p": 0.95}
S, M, D = args.short, args.med, args.dialog
CASES = {"b1_guarded": ([M], [[V1]], True, True), "b3_guarded": ([M, D, S], [[V1], [V1, V2], [V2]], True, True),
         "b3_plain": ([M, D, S], [[V1], [V1, V2], [V2]], True, False), "b2_global": ([S, D], [[V2], [V2, V1]], False, False)}
log("loaded", args.model, "extra", args.extra)


def gen(texts, voices, rows_on, guarded, seed):
    inputs = proc(text=texts, voice_samples=voices, padding=True, return_tensors="pt", return_attention_mask=True)
    inputs = {k: (v.to("cuda") if torch.is_tensor(v) else v) for k, v in inputs.items()}
    n = len(texts); W = vv_rollback.BatchWatch(n, mode="live", seed=seed, back=0.5, heal=False, guards=GUARDS, log=lambda m: None) if guarded else None
    if W:
        for r, w in enumerate(W.rows): w.seed = seed + r
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    vv_rollback._RB[0] = W; model.generate = GUARDED if guarded else MERGED
    if rows_on:
        vv_fast._ROWGEN[0] = [torch.Generator(device="cuda").manual_seed(seed + r) for r in range(n)]
        vv_fast._VOICE_ROWS[0] = [r for r, v in enumerate(voices) for _ in v]
    try:
        torch.cuda.synchronize(); t = time.time()
        out = model.generate(**inputs, max_new_tokens=None, cfg_scale=1.3, tokenizer=proc.tokenizer, generation_config=SAMP,
                             verbose=False, is_prefill=True, max_length_times=4)
        torch.cuda.synchronize(); wall = time.time() - t
    finally:
        vv_rollback._RB[0] = None; model.generate = MERGED; vv_fast._ROWGEN[0] = None; vv_fast._VOICE_ROWS[0] = None
    audio = [None if s is None else s.float().cpu().flatten().numpy() for s in out.speech_outputs]
    ev = [[(round(t_, 3), why, what) for t_, why, what in w.events] for w in W.rows] if W else None
    return audio, ev, (W.steps if W else None), wall


def gen_src():
    """The rollback generate's source as vv_rollback.build() compiles it (to name the lines that sync)."""
    import inspect, textwrap
    import vibevoice.modular.modeling_vibevoice_inference as Mi
    src = textwrap.dedent(inspect.getsource(Mi.VibeVoiceForConditionalGenerationInference.generate))
    for old, new in vv_fast._EDITS + vv_rollback._CLIFF + vv_rollback._BUDGET + vv_rollback._LOG + [(vv_rollback._ANCHOR, vv_rollback._HOOK)]:
        src = src.replace(vv_fast._undent(old), vv_fast._undent(new))
    return src.splitlines()


R = {"model": args.model, "lib": os.path.dirname(vibevoice_turbo.__file__), "extra": args.extra, "seed": args.seed, "cases": {},
     "head_inlined": vv_fast._plain_head(model.model.prediction_head) if hasattr(vv_fast, "_plain_head") else None}
gen([S], [[V1]], True, True, args.seed)   # warm-up (AST load, voice cache)
for name, (texts, voices, rows_on, guarded) in CASES.items():
    if args.cases and name not in args.cases: continue
    audio, ev, steps, wall = gen(texts, voices, rows_on, guarded, args.seed)
    c = {"rows": [], "events": ev, "steps": steps, "wall_s": round(wall, 2)}
    for i, a in enumerate(audio):
        np.save(f"{OUT}/{name}_{i}.npy", a)
        c["rows"].append({"n": len(a), "s": round(len(a) / 24000, 2), "sha1": hashlib.sha1(a.tobytes()).hexdigest()})
    if args.ref:
        cmp = []
        for i, a in enumerate(audio):
            b = np.load(f"{args.ref}/{name}_{i}.npy"); n = min(len(a), len(b)); d = np.nonzero(a[:n] != b[:n])[0]
            cmp.append({"identical": bool(len(a) == len(b) and len(d) == 0), "len": [len(b), len(a)],
                        "first_diff_s": None if not len(d) else round(int(d[0]) / 24000, 3),
                        "max_abs_diff": round(float(np.abs(a[:n] - b[:n]).max()), 6) if n else None})
        rj = json.load(open(f"{args.ref}/result.json"))["cases"].get(name, {})
        c["vs_ref"] = {"rows": cmp, "events_same": rj.get("events") == json.loads(json.dumps(ev)), "steps_ref": rj.get("steps")}
        c["vs_ref"]["PASS"] = all(x["identical"] for x in cmp) and c["vs_ref"]["events_same"]
    R["cases"][name] = c
    log(name, json.dumps({k: v for k, v in c.items() if k != "events"}))
    json.dump(R, open(f"{OUT}/result.json", "w"), indent=1)

if args.syncs:
    src = gen_src(); R["syncs"] = {}
    for name in ("b1_guarded", "b3_guarded"):
        texts, voices, rows_on, guarded = CASES[name]
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            torch.cuda.set_sync_debug_mode("warn")
            try: audio, ev, steps, wall = gen(texts, voices, rows_on, guarded, args.seed)
            finally: torch.cuda.set_sync_debug_mode("default")
        by = {}
        for w in rec:
            if "synchronizing" not in str(w.message): continue
            f = w.filename; line = ""
            if f == "<vv_rollback generate>" and 0 < w.lineno <= len(src): line = src[w.lineno - 1].strip()[:110]
            elif os.path.exists(f):
                try: line = open(f).read().splitlines()[w.lineno - 1].strip()[:110]
                except Exception: pass
            k = f"{os.path.basename(f)}:{w.lineno}  {line}"; by[k] = by.get(k, 0) + 1
        tot = sum(by.values())
        R["syncs"][name] = {"steps": steps, "total": tot, "per_step": round(tot / max(steps, 1), 2),
                            "by_line_per_step": {k: round(v / max(steps, 1), 3) for k, v in sorted(by.items(), key=lambda kv: -kv[1])}}
        log("syncs", name, R["syncs"][name]["per_step"], "per step over", steps, "steps")
        json.dump(R, open(f"{OUT}/result.json", "w"), indent=1)
if args.ref:
    ok = all(c.get("vs_ref", {}).get("PASS", False) for c in R["cases"].values())
    R["PASS"] = ok; json.dump(R, open(f"{OUT}/result.json", "w"), indent=1)
    print(("PASS" if ok else "FAIL") + ": every case bit-identical to the reference, guard events equal", flush=True)
log("DONE")
