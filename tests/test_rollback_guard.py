#!/usr/bin/env python
"""test_rollback_guard.py: the live rollback guard (vv_rollback.Watch, batch 1). Deterministic mode.
Setup as examples/serve.py: merged pass with the slab, vv_rollback installed next to it, Watch.SAVE_EVERY = 2, back = 0.5 s,
guards = DEFAULT_GUARDS without gap, sampling at temperature 0.8 / top-p 0.95, cfg 1.3, 7 diffusion steps, tail hold on.
Per-row streams stay off (the global RNG, upstream's behaviour).
Part A, natural triggers. Each case (voice x line x seed) is rendered unguarded (vv_fast's merged generate, no watcher) and
guarded (vv_rollback's generate with Watch(mode="live")), from the same seed.
  A1 no-fire identity  a guarded render in which no guard acted is bit-identical to the unguarded render.
  A2 natural fire      (only when a guard fired) the render rolled back, finished, and kept its audio before the earliest
                       rollback point bit-identical to the unguarded render. The final take is re-scanned with the same guards:
                       a take the guard reports 'clean' must have no issue of the kind that fired, and a take that still has
                       one must list it in the guard's report (after its retries the guard accepts an issue and reports it).
                       result.json counts the fired renders whose fault is gone and those where it was left in.
Part B, injected (one render of --short with the last voice; it does not depend on a natural trigger).
  B1 replay            Watch(mode="replay", force_at=K, force_back=F), the documented identity check: a rollback forced at
                       step K with the RNG state restored must reproduce the unguarded render bit for bit.
  B2 injected fault    a Watch whose dropout detector reports a fault with onset T once, at the first check at or after step K
                       (a test subclass; vv_rollback has no fault-injection switch), with only the dropout guard on, so that no
                       other guard acts on this render. The render must roll back to the latest
                       snapshot at or before T - back, finish, keep the audio before that snapshot bit-identical to the
                       unguarded render, and differ after it (it re-renders with a new seed).
The re-scan is vv_rollback.scan() (every detection in a finished file) plus the lead guard's opening rule, which judges live
takes only. Lines are written for this repository; voices are the caller's (for example upstream's demo voices).
Run:  python tests/test_rollback_guard.py OUT --voices VOICE.wav [VOICE.wav ...] [--model PATH] [--seeds ...] [--lines ...]
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import json, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common

LINES = ["Speaker 1: Hello and welcome to the show!",
         "Speaker 1: Welcome back, everyone. It's good to have you here.",
         "Speaker 1: Hi there, and thanks for tuning in today."]


def extra_args(ap):
    ap.add_argument("--lines", nargs="+", default=LINES, help="short single-speaker scripts for part A")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1234, 7, 42, 99, 2024], help="seeds for part A")
    ap.add_argument("--steps", type=int, default=7, help="diffusion steps (default 7, as examples/settings.py)")
    ap.add_argument("--weights", default="best", choices=["best", "standard"], help="vv_fast.weights mode (every identity here compares two renders of the SAME model)")
    ap.add_argument("--greedy", action="store_true", help="greedy decoding instead of sampling")
    ap.add_argument("--guards", nargs="+", default=None, help="guards (default: vv_rollback.DEFAULT_GUARDS without gap)")
    ap.add_argument("--force-at", type=int, default=33, help="B1: step of the forced rollback (default 33)")
    ap.add_argument("--force-back", type=int, default=10, help="B1: frames back from there (default 10, 1.33 s)")
    ap.add_argument("--inject-step", type=int, default=33, help="B2: first step at which the injected fault may fire (default 33)")
    ap.add_argument("--inject-onset", type=float, default=2.5, help="B2: onset in seconds the injected fault reports (default 2.5)")


args = common.parse_args(__doc__.splitlines()[0], voices="+", extra=extra_args)
OUT = args.out
import numpy as np, soundfile as sf, torch
torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
from vibevoice.modular.modeling_vibevoice_inference import VibeVoiceForConditionalGenerationInference
from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor
from vibevoice_turbo import vv_fast, vv_rollback

SR = 24000
BACK = 0.5
GUARDS = tuple(args.guards) if args.guards else tuple(g for g in vv_rollback.DEFAULT_GUARDS if g != "gap")
SAMP = {"do_sample": False} if args.greedy else {"do_sample": True, "temperature": 0.8, "top_p": 0.95}
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)

proc = VibeVoiceProcessor.from_pretrained(args.model)
model = VibeVoiceForConditionalGenerationInference.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
model.eval(); model.set_ddpm_inference_steps(num_steps=args.steps)
vv_fast.merged_pass(model, slab=True)
print("weights", args.weights, vv_fast.weights(model, args.weights)[:2], "(mode applied, linears changed)", flush=True)
MERGED = model.generate; vv_rollback.install(model); GUARDED = model.generate; model.generate = MERGED
vv_rollback.Watch.SAVE_EVERY = 2
log("loaded", {"guards": GUARDS, "decoding": SAMP, "steps": args.steps, "tail": list(vv_fast._TAIL)})


class Rec(vv_rollback.Watch):
    """A Watch that records every rollback it orders (the step, the snapshot restored, the snapshots it chose from).
    fault=(step, onset_s): the dropout detector reports a fault with that onset once, at the first check at or after that step."""

    def __init__(self, *a, fault=None, **kw):
        super().__init__(*a, log=lambda m: log("   guard:", m), **kw)
        self.rb = []; self.stops = []; self.fault = fault; self.fault_step = None

    def decide(self, step):
        pre = [(s["step"], s["t"], s["nbuf"]) for s in self.snaps]; now = len(self.buf) / self.SR; ne = len(self.events)
        buf = self.buf.copy()   # the audio as it stood before this decision (a rollback cuts it)
        r = super().decide(step)
        if isinstance(r, tuple) and isinstance(r[0], dict):
            s = r[0]
            self.rb.append({"at_step": step, "at_s": round(now, 3), "to_step": s["step"], "to_s": round(s["t"], 4), "to_nbuf": s["nbuf"],
                            "keep_rng": bool(r[1]), "why": self.events[-1][1] if len(self.events) > ne else None, "_snaps": pre, "_buf": buf})
        elif isinstance(r, tuple) and r[0] == "stop":
            self.stops.append(step)
        return r

    def _dropout(self):
        if self.fault is not None and self.fault_step is None and self.cur >= self.fault[0]:
            self.fault_step = self.cur
            return self.fault[1], f"injected fault at {self.fault[1]:.2f}s (test hook)"
        return super()._dropout()


def gen(text, voice, seed, watch=None):
    inputs = proc(text=[text], voice_samples=[[voice]], padding=True, return_tensors="pt", return_attention_mask=True)
    inputs = {k: (v.to("cuda") if torch.is_tensor(v) else v) for k, v in inputs.items()}
    vv_rollback._RB[0] = watch; model.generate = MERGED if watch is None else GUARDED
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    try:
        out = model.generate(**inputs, max_new_tokens=None, cfg_scale=1.3, tokenizer=proc.tokenizer,
                             generation_config=dict(SAMP), verbose=False, is_prefill=True)
    finally:
        vv_rollback._RB[0] = None; model.generate = MERGED
    sp = out.speech_outputs[0]
    return (None if sp is None else sp.float().cpu().flatten()), bool(out.reach_max_step_sample[0])


def first_diff(a, b):
    n = min(len(a), len(b)); d = (a[:n] != b[:n]).nonzero()
    return int(d[0]) if len(d) else (None if len(a) == len(b) else n)


def kind(rule):
    """the guard a rule string belongs to (event reasons and scan issues use the detectors' own rule strings)"""
    w = rule.split()[0].rstrip(":").lower()
    return {"floors": "floor", "pure": "music", "dead": "deadair", "low": "lowband", "end": "endcliff", "no": "speech",
            "lead-in": "lead", "stopped": "speech"}.get(w, w)


def rescan(x, name):
    """issues the guards find in a finished take: vv_rollback.scan() over the same guards, plus the lead guard's live-only
    opening rule (scan() runs a dry Watch, which judges only the first 10 ms)."""
    p = f"{OUT}/_scan_{name}.wav"; sf.write(p, x.numpy(), SR)
    iss = [dict(t0=i["t0"], rule=i["rule"]) for i in vv_rollback.scan(p, guards=tuple(g for g in GUARDS if g != "ast"))]
    os.remove(p)
    if "lead" in GUARDS:
        w = vv_rollback.Watch(mode="live", log=lambda m: None, guards=GUARDS); w.buf = x.numpy()
        g = w._lead()
        if g is not None and not any(kind(i["rule"]) == "lead" for i in iss): iss.insert(0, dict(t0=g[0], rule=g[1]))
    return iss


def save(x, path):
    if x is not None: proc.save_audio(x.view(1, -1), output_path=path)


R = {"weights": args.weights, "model": args.model, "voices": args.voices, "guards": GUARDS, "decoding": SAMP, "steps": args.steps, "back": BACK,
     "save_every": vv_rollback.Watch.SAVE_EVERY, "tail": list(vv_fast._TAIL), "A": [], "B": {}}
def dump(): json.dump(R, open(f"{OUT}/result.json", "w"), indent=1, default=str)

# ---- Part A: natural triggers -------------------------------------------------------------------------------------------
for v in args.voices:
    for li, text in enumerate(args.lines):
        for seed in args.seeds:
            name = f"A_{os.path.splitext(os.path.basename(v))[0]}_l{li}_{seed}"
            torch.cuda.reset_peak_memory_stats(); t0 = time.time()
            u, cap_u = gen(text, v, seed)
            w = Rec(mode="live", seed=seed, back=BACK, guards=GUARDS)
            g, cap_g = gen(text, v, seed, w); wall = round(time.time() - t0, 1)
            rep = w.report()
            fired = bool(w.events or w.rollbacks or w.issues or w.stops)
            c = {"name": name, "voice": os.path.basename(v), "line": li, "seed": seed, "fired": fired,
                 "unguarded_s": None if u is None else round(len(u) / SR, 3), "guarded_s": None if g is None else round(len(g) / SR, 3),
                 "identical": bool(u is not None and g is not None and len(u) == len(g) and torch.equal(u, g)),
                 "first_diff_s": None if u is None or g is None or first_diff(u, g) is None else round(first_diff(u, g) / SR, 4),
                 "step_cap": [cap_u, cap_g], "rollbacks": w.rollbacks, "events": [[round(t, 2), why, what] for t, why, what in w.events],
                 "rollback_points": [{k: x for k, x in r.items() if not k.startswith("_")} for r in w.rb], "stops": w.stops,
                 "report": rep, "wall_s": wall, "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
            if fired and u is not None and g is not None:
                nb = min([r["to_nbuf"] for r in w.rb] or [0])
                fk = sorted({kind(e[1]) for e in w.events})
                c["prefix_samples"] = nb
                c["prefix_identical"] = bool(len(g) >= nb and len(u) >= nb and torch.equal(g[:nb], u[:nb]))
                c["fired_kinds"] = fk
                c["unguarded_scan"] = rescan(u, name + "_u"); c["guarded_scan"] = rescan(g, name + "_g")
                c["left_after"] = [i for i in c["guarded_scan"] if kind(i["rule"]) in fk]
                save(u, f"{OUT}/{name}_unguarded.wav"); save(g, f"{OUT}/{name}_guarded.wav")
            R["A"].append(c); dump()
            log(name, {k: c[k] for k in ("fired", "identical", "unguarded_s", "guarded_s", "rollbacks", "wall_s", "peak_gb")},
                c.get("fired_kinds", ""), c.get("prefix_identical", ""), c.get("left_after", ""))

# ---- Part B: injected -----------------------------------------------------------------------------------------------------
v = args.voices[-1]; seed = args.seeds[0]; name = f"B_{os.path.splitext(os.path.basename(v))[0]}_{seed}"
torch.cuda.reset_peak_memory_stats()
u, cap_u = gen(args.short, v, seed); save(u, f"{OUT}/{name}_unguarded.wav")
B = R["B"]; B.update(voice=os.path.basename(v), seed=seed, script=args.short, unguarded_s=round(len(u) / SR, 3), unguarded_step_cap=cap_u)

w = Rec(mode="replay", seed=seed, force_at=args.force_at, force_back=args.force_back, back=BACK, guards=GUARDS)
r1, cap1 = gen(args.short, v, seed, w); save(r1, f"{OUT}/{name}_replay.wav")
B["B1"] = {"force_at": args.force_at, "force_back": args.force_back, "rollbacks": w.rollbacks,
           "rollback_points": [{k: x for k, x in r.items() if not k.startswith("_")} for r in w.rb], "step_cap": cap1,
           "replay_s": round(len(r1) / SR, 3), "identical": bool(len(r1) == len(u) and torch.equal(r1, u)),
           "first_diff_s": None if first_diff(r1, u) is None else round(first_diff(r1, u) / SR, 4)}
dump(); log("B1", {k: x for k, x in B["B1"].items()})

w = Rec(mode="live", seed=seed, back=BACK, guards=("dropout",), fault=(args.inject_step, args.inject_onset))   # only the guard that carries the fault
r2, cap2 = gen(args.short, v, seed, w); save(r2, f"{OUT}/{name}_injected.wav")
inj = [r for r in w.rb if r["why"] and r["why"].startswith("injected")]
b2 = {"guards": ["dropout"], "inject_step": args.inject_step, "inject_onset_s": args.inject_onset, "fault_fired_at_step": w.fault_step,
      "rollbacks": w.rollbacks, "rollback_points": [{k: x for k, x in r.items() if not k.startswith("_")} for r in w.rb],
      "events": [[round(t, 2), why, what] for t, why, what in w.events], "step_cap": cap2, "injected_s": round(len(r2) / SR, 3),
      "report": w.report()}
if inj:
    r = inj[0]; target = args.inject_onset - BACK
    ok = [s for s in r["_snaps"] if s[1] <= target + 1e-6] or r["_snaps"][:1]
    exp = ok[-1]; nb = r["to_nbuf"]; pb = torch.from_numpy(r["_buf"])
    b2.update(target_s=round(target, 4), expected_snapshot={"step": exp[0], "t": round(exp[1], 4), "nbuf": exp[2]},
              right_point=bool(r["to_step"] == exp[0] and r["to_nbuf"] == exp[2]),
              natural_rollbacks_before=sum(1 for x in w.rb if x is not r and x["at_step"] < r["at_step"]),
              prefix_samples=nb, prefix_identical=bool(len(r2) >= nb and torch.equal(r2[:nb], u[:nb])),
              pre_rollback_s=round(len(pb) / SR, 4), pre_rollback_identical_to_unguarded=bool(torch.equal(pb, u[:len(pb)])),
              prefix_identical_to_pre_rollback=bool(len(r2) >= nb and torch.equal(r2[:nb], pb[:nb])),
              first_diff_sample=first_diff(r2, u), first_diff_s=None if first_diff(r2, u) is None else round(first_diff(r2, u) / SR, 4),
              finished=bool(not cap2 and r2 is not None and len(r2) > r["to_nbuf"]))
B["B2"] = b2; B["peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2); dump(); log("B2", {k: x for k, x in b2.items() if k not in ("report",)})

# ---- checks ---------------------------------------------------------------------------------------------------------------
A = R["A"]; nf = [c for c in A if not c["fired"]]; fd = [c for c in A if c["fired"]]
checks, detail = {}, {}
checks["A1_no_fire_identity"] = all(c["identical"] for c in nf) if nf else None
detail["A1_no_fire_identity"] = f"{sum(c['identical'] for c in nf)}/{len(nf)} no-fire renders bit-identical to unguarded ({len(fd)} of {len(A)} renders fired)"
if fd:
    checks["A2_rolled_back_and_finished"] = all(c["rollbacks"] > 0 and not c["step_cap"][1] and c["guarded_s"] for c in fd)
    detail["A2_rolled_back_and_finished"] = f"{sum(c['rollbacks'] > 0 and not c['step_cap'][1] and bool(c['guarded_s']) for c in fd)}/{len(fd)}"
    checks["A2_prefix_unchanged"] = all(c.get("prefix_identical") for c in fd)
    detail["A2_prefix_unchanged"] = f"{sum(bool(c.get('prefix_identical')) for c in fd)}/{len(fd)} fired renders identical before the earliest rollback point"
    gone = [c for c in fd if not c.get("left_after")]; left = [c for c in fd if c.get("left_after")]
    R["A2_counts"] = {"fired": len(fd), "fault_gone": len(gone), "left_in": len(left), "left_in_names": [c["name"] for c in left]}
    # The guard's contract (README, "The report"): 'clean' = nothing left that the guards can hear; anything left is reported.
    cl = [c for c in fd if c["report"]["status"] == "clean"]
    checks["A2_clean_is_clean"] = all(not c.get("left_after") for c in cl) if cl else None
    detail["A2_clean_is_clean"] = (f"{sum(not c.get('left_after') for c in cl)}/{len(cl)} takes reported clean have no issue of the kind that fired "
                                   f"on re-scan (fault gone in {len(gone)}/{len(fd)} fired renders)")
    rk = lambda c: {kind(i["rule"]) for i in c["report"]["issues"]}
    checks["A2_left_is_reported"] = all({kind(i["rule"]) for i in c["left_after"]} <= rk(c) for c in left) if left else None
    detail["A2_left_is_reported"] = (f"{sum({kind(i['rule']) for i in c['left_after']} <= rk(c) for c in left)}/{len(left)} takes with the fired kind "
                                     f"still in them list it in the guard's report")
else:
    for k in ("A2_rolled_back_and_finished", "A2_prefix_unchanged", "A2_clean_is_clean", "A2_left_is_reported"):
        checks[k] = None; detail[k] = f"no guard fired naturally in {len(A)} renders"
b1 = B["B1"]
checks["B1_replay_identity"] = b1["rollbacks"] == 1 and b1["identical"]
detail["B1_replay_identity"] = f"rollbacks {b1['rollbacks']}, identical {b1['identical']}, points {[(r['at_step'], r['to_step'], r['to_s']) for r in b1['rollback_points']]}"
checks["B2_rollback_point"] = bool(inj) and b2.get("right_point", False)
detail["B2_rollback_point"] = (f"fault at step {w.fault_step}, target {b2.get('target_s')} s, rolled back to {[(r['to_step'], r['to_s']) for r in inj]}, "
                               f"expected {b2.get('expected_snapshot')}")
checks["B2_finished"] = bool(b2.get("finished"))
detail["B2_finished"] = f"{b2['injected_s']} s, step cap {cap2}"
checks["B2_prefix_unchanged"] = bool(b2.get("prefix_identical") and b2.get("prefix_identical_to_pre_rollback") and b2.get("prefix_samples"))
detail["B2_prefix_unchanged"] = (f"first {b2.get('prefix_samples')} samples ({round((b2.get('prefix_samples') or 0) / SR, 4)} s) identical to the unguarded "
                                 f"render {b2.get('prefix_identical')} and to the guarded audio just before the rollback {b2.get('prefix_identical_to_pre_rollback')} "
                                 f"(that audio, {b2.get('pre_rollback_s')} s, identical to the unguarded render: {b2.get('pre_rollback_identical_to_unguarded')}); "
                                 f"natural rollbacks before it: {b2.get('natural_rollbacks_before')}")
checks["B2_rerendered_after"] = b2.get("first_diff_sample") is not None and b2.get("prefix_samples") is not None and b2["first_diff_sample"] >= b2["prefix_samples"]
detail["B2_rerendered_after"] = f"audio differs from the unguarded render from {b2.get('first_diff_s')} s (rollback point {round((b2.get('prefix_samples') or 0) / SR, 4)} s)"
R["checks"] = {k: "NOT RUN" if v is None else "PASS" if v else "FAIL" for k, v in checks.items()}; R["check_detail"] = detail; dump()
for k, v in checks.items():
    print(f"{'NOT RUN' if v is None else 'PASS' if v else 'FAIL'} {k}: {detail[k]}", flush=True)
log("DONE")
