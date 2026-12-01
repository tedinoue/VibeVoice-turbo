#!/usr/bin/env python
"""test_voice_floor.py: the floor guard's per-voice limit (vv_rollback.floor_limits). Deterministic mode, batch 1.
Setup as tests/test_rollback_guard.py (and examples/serve.py): merged pass with the slab, Watch.SAVE_EVERY = 2, back = 0.5 s,
guards = DEFAULT_GUARDS without gap, sampling at temperature 0.8 / top-p 0.95, cfg 1.3, 7 diffusion steps, tail hold on.
"Voice limit" = Watch(floor=floor_limits([voice])); "fixed" = Watch(floor=floor_limits([voice], on=False)), the switch off.
  U  unit (CPU)      floor_limits: the fixed limits when off; per rule, the loudest floor among a row's voices + margin; the clip
                     statistic equals what Watch's own frames give.
  A  noisy voices    (--noisy, e.g. upstream's en-Maya_woman.wav) x texts x seeds, each rendered with the voice limit and with the
                     fixed limit. With the voice limit the floor guard must not fire, and the final take's floors must sit under
                     the voice limit. result.json: per render the clip floors, both limits, the take's floors, floor fires both ways.
  B  clean voices    (--clean, e.g. Carter, Alice, Frank) x texts x --clean-seeds: voice limit vs fixed limit. A voice whose limit
                     stays at the fixed one must render bit-identically with identical guard events. A voice whose clip floor
                     raises its limit is reported (identical or not, its floor fires both ways), not required.
  C  noise bed       a pink noise bed at --noise-db dBFS RMS (default -50) from --noise-from s (default 6) to the end. Live: heard
                     by the guard only (a Watch whose audio store adds it; the model never hears it), on the first noisy and the
                     first clean voice with their voice limits; the floor guard must fire. Offline: every take from A and B
                     re-scanned at its voice limit (vv_rollback.scan) without the bed (reported) and with it (must fire), plus a
                     sweep of bed levels giving the quietest bed that fires.
  D  switch off      --baseline DIR, a checkout of the code before per-voice limits: a child process renders the A cases with its
                     Watch first (one model on the GPU at a time); the fixed-limit renders here must equal them bit for bit, with
                     identical guard events.
Run:  python tests/test_voice_floor.py OUT --noisy MAYA.wav --clean CARTER.wav ALICE.wav FRANK.wav [--baseline DIR] [--model PATH]
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse, json, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common

TEXTS = [common.MED,
         # written for this repository (MIT)
         "Speaker 1: The ferry left at seven, and by the time it cleared the harbour wall the town behind it was only a row of lights. "
         "Nobody on deck said much. A man in a grey coat leaned on the rail and watched the water, and a girl with a red scarf counted the "
         "buoys out loud until her mother told her to stop. Then the wind picked up, the spray came over the bow, and everyone went "
         "inside to wait for the island to appear out of the dark."]


def extra_args(ap):
    ap.add_argument("--noisy", nargs="+", required=True, help="voices whose clip has an audible floor (room tone, breaths)")
    ap.add_argument("--clean", nargs="+", required=True, help="voices with quiet pauses")
    ap.add_argument("--texts", nargs="+", default=TEXTS, help="single-speaker scripts (each at least ~15 s of audio)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1234, 7, 42], help="seeds for A")
    ap.add_argument("--clean-seeds", type=int, nargs="+", default=[1234], help="seeds for B")
    ap.add_argument("--steps", type=int, default=7)
    ap.add_argument("--noise-db", type=float, default=-50.0, help="C: pink noise bed level, dBFS RMS (default -50: over Maya's limits)")
    ap.add_argument("--noise-from", type=float, default=6.0, help="C: the bed starts here, seconds (default 6)")
    ap.add_argument("--baseline", default=None, help="D: root of a checkout without per-voice limits")
    ap.add_argument("--child", default=None, help=argparse.SUPPRESS)


args = common.parse_args(__doc__.splitlines()[0], voices=None, extra=extra_args)
OUT = args.out
SR = 24000; BACK = 0.5


def cases_A():
    return [(v, ti, s) for v in args.noisy for ti in range(len(args.texts)) for s in args.seeds]


# ---- D, part 1: the baseline renders, in a child process that imports the baseline's vibevoice_turbo
if args.baseline and not args.child:
    t0 = time.time()
    cmd = [sys.executable, os.path.abspath(__file__), OUT, "--noisy", *args.noisy, "--clean", *args.clean, "--texts", *args.texts,
           "--seeds", *map(str, args.seeds), "--steps", str(args.steps), "--model", args.model, "--baseline", args.baseline,
           "--child", f"{OUT}/baseline_A.npz"]
    subprocess.run(cmd, check=True)   # raises if the child fails
    print(f"baseline child done in {time.time() - t0:.0f}s", flush=True)
if args.child:
    sys.path.insert(0, os.path.realpath(args.baseline))

import numpy as np, soundfile as sf, torch
torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
from vibevoice.modular.modeling_vibevoice_inference import VibeVoiceForConditionalGenerationInference
from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor
from vibevoice_turbo import vv_fast, vv_rollback

GUARDS = tuple(g for g in vv_rollback.DEFAULT_GUARDS if g != "gap")
SAMP = {"do_sample": True, "temperature": 0.8, "top_p": 0.95}
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)


def load():
    proc = VibeVoiceProcessor.from_pretrained(args.model)
    model = VibeVoiceForConditionalGenerationInference.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
    model.eval(); model.set_ddpm_inference_steps(num_steps=args.steps)
    vv_fast.merged_pass(model, slab=True)
    merged = model.generate; vv_rollback.install(model); guarded = model.generate; model.generate = merged
    vv_rollback.Watch.SAVE_EVERY = 2
    return proc, model, merged, guarded


def gen(text, voice, seed, watch):
    inputs = proc(text=[text], voice_samples=[[voice]], padding=True, return_tensors="pt", return_attention_mask=True)
    inputs = {k: (v.to("cuda") if torch.is_tensor(v) else v) for k, v in inputs.items()}
    vv_rollback._RB[0] = watch; model.generate = GUARDED
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    try:
        out = model.generate(**inputs, max_new_tokens=None, cfg_scale=1.3, tokenizer=proc.tokenizer,
                             generation_config=dict(SAMP), verbose=False, is_prefill=True)
    finally:
        vv_rollback._RB[0] = None; model.generate = MERGED
    return out.speech_outputs[0].float().cpu().flatten().numpy(), bool(out.reach_max_step_sample[0])


def ev(w): return [[round(t, 3), why, what] for t, why, what in w.events]
def vname(v): return os.path.splitext(os.path.basename(v))[0]
def wav(x, path): sf.write(path, x, SR, subtype="FLOAT")


if args.child:   # D: the baseline's Watch (it has no floor argument)
    proc, model, MERGED, GUARDED = load()
    log("baseline child:", vv_rollback.__file__, "has floor_limits:", hasattr(vv_rollback, "floor_limits"))
    if hasattr(vv_rollback, "floor_limits"): sys.exit("--baseline must be code WITHOUT per-voice floor limits")
    D = {}; meta = {}
    for v, ti, s in cases_A():
        w = vv_rollback.Watch(mode="live", seed=s, back=BACK, guards=GUARDS, log=lambda m: None)
        x, cap = gen(args.texts[ti], v, s, w); key = f"{vname(v)}_t{ti}_{s}"
        D[key] = x; meta[key] = {"events": ev(w), "report": w.report(), "cap": cap}
        log("baseline", key, round(len(x) / SR, 2), "s,", len(w.events), "events")
    np.savez(args.child, **D); json.dump(meta, open(args.child + ".json", "w"), indent=1, default=str)
    torch.cuda.empty_cache(); sys.exit(0)

R = {"model": args.model, "guards": GUARDS, "decoding": SAMP, "steps": args.steps, "back": BACK, "margin_db": vv_rollback.VOICE_FLOOR_MARGIN,
     "fixed_db": list(vv_rollback.FLOOR_FIXED), "texts": args.texts, "U": {}, "A": [], "B": [], "C": {}, "D": {}}
def dump(): json.dump(R, open(f"{OUT}/result.json", "w"), indent=1, default=str)
checks, detail = {}, {}
def check(k, ok, d):
    checks[k] = ok; detail[k] = d; print(f"{'NOT RUN' if ok is None else 'PASS' if ok else 'FAIL'} {k}: {d}", flush=True)

# ---- U: unit checks (CPU) ----------------------------------------------------------------------------------------------------------
allv = args.noisy + args.clean; m = vv_rollback.VOICE_FLOOR_MARGIN
VF = {vname(v): vv_rollback.voice_floor(v) for v in allv}
FL = {vname(v): vv_rollback.floor_limits([v]) for v in allv}
R["U"]["clip_floors"] = VF; R["U"]["limits"] = {k: f["limit_db"] for k, f in FL.items()}
off = vv_rollback.floor_limits(allv, on=False); multi = vv_rollback.floor_limits(allv)
lim = lambda vs: [max(vv_rollback.FLOOR_FIXED[i], round(max(VF[vname(v)][r] for v in vs) + m, 2)) for i, r in enumerate(("rule1", "rule2"))]
check("U_off_is_fixed", off["limit_db"] == list(vv_rollback.FLOOR_FIXED) and off["applied"] == "fixed", f"off -> {off['limit_db']}")
check("U_multi_speaker_loudest", multi["limit_db"] == lim(allv), f"{[vname(v) for v in allv]} -> {multi['limit_db']}, expected {lim(allv)}")
check("U_per_voice_rule", all(FL[vname(v)]["limit_db"] == lim([v]) for v in allv),
      "; ".join(f"{k} floor {VF[k]['rule1']}/{VF[k]['rule2']} -> limit {FL[k]['limit_db']}" for k in VF))
x0 = vv_rollback._load_voice(args.noisy[0]); w = vv_rollback.Watch(mode="dry", log=lambda m: None, guards=("floor",)); w.buf = x0
fr = w._frame_db(); k = int(w.WIN * w.F)
seen = max(fr[n - k: n].min() for n in range(k, len(fr) + 1)) if len(fr) >= k else None
check("U_same_statistic", seen is not None and abs(seen - VF[vname(args.noisy[0])]["rule1"]) < 0.01,
      f"{vname(args.noisy[0])}: loudest window floor from Watch._frame_db {seen}, clip_floor rule1 {VF[vname(args.noisy[0])]['rule1']}")
dump()

proc, model, MERGED, GUARDED = load()
log("loaded", {"guards": GUARDS, "margin": m, "limits": R["U"]["limits"]})


def render(v, ti, s, on, cls=vv_rollback.Watch):
    w = cls(mode="live", seed=s, back=BACK, guards=GUARDS, floor=vv_rollback.floor_limits([v], on=on), log=lambda m: None)
    t0 = time.time(); x, cap = gen(args.texts[ti], v, s, w)
    return x, w, cap, round(time.time() - t0, 1)


def floor_events(w): return [e for e in w.events if e[1].startswith("floor")]
def take_floor(x): return vv_rollback.clip_floor(x, normalize=False)


# ---- A: noisy voices ------------------------------------------------------------------------------------------------------------------
TAKES, FIXED = {}, {}
for v, ti, s in cases_A():
    key = f"{vname(v)}_t{ti}_{s}"
    xo, wo, capo, wallo = render(v, ti, s, True)
    xf, wf, capf, wallf = render(v, ti, s, False)
    wav(xo, f"{OUT}/A_{key}_voice.wav"); wav(xf, f"{OUT}/A_{key}_fixed.wav")
    TAKES[key] = (v, xo, "A"); FIXED[key] = xf
    c = {"key": key, "voice": vname(v), "text": ti, "seed": s, "clip_floor": VF[vname(v)], "limit_voice": wo.floor["limit_db"],
         "limit_fixed": wf.floor["limit_db"], "take_floor_voice": take_floor(xo), "take_floor_fixed": take_floor(xf),
         "floor_fires_voice": len(floor_events(wo)), "floor_fires_fixed": len(floor_events(wf)), "events_voice": ev(wo), "events_fixed": ev(wf),
         "report_voice": wo.report(), "report_fixed": wf.report(), "audio_s": [round(len(xo) / SR, 2), round(len(xf) / SR, 2)],
         "wall_s": [wallo, wallf], "rollbacks": [wo.rollbacks, wf.rollbacks], "step_cap": [capo, capf]}
    R["A"].append(c); dump()
    log("A", key, {k: c[k] for k in ("limit_voice", "take_floor_voice", "floor_fires_voice", "floor_fires_fixed", "rollbacks", "audio_s", "wall_s")})

A = R["A"]
check("A_no_fire_on_own_floor", all(c["floor_fires_voice"] == 0 for c in A),
      f"floor fires with the voice limit: {sum(c['floor_fires_voice'] for c in A)} in {len(A)} renders; with the fixed limit: "
      f"{sum(c['floor_fires_fixed'] for c in A)} fires in {sum(c['floor_fires_fixed'] > 0 for c in A)}/{len(A)} renders")
check("A_take_floor_under_limit", all(c["take_floor_voice"]["rule1"] <= c["limit_voice"][0] and c["take_floor_voice"]["rule2"] <= c["limit_voice"][1] for c in A),
      "take floors rule1/rule2 vs voice limits: " + "; ".join(f"{c['key']} {c['take_floor_voice']['rule1']}/{c['take_floor_voice']['rule2']} vs {c['limit_voice']}" for c in A))

# ---- B: clean voices ------------------------------------------------------------------------------------------------------------------
for v in args.clean:
    for ti in range(len(args.texts)):
        for s in args.clean_seeds:
            key = f"{vname(v)}_t{ti}_{s}"
            xo, wo, capo, _ = render(v, ti, s, True)
            xf, wf, capf, _ = render(v, ti, s, False)
            wav(xo, f"{OUT}/B_{key}_voice.wav"); TAKES[key] = (v, xo, "B")
            c = {"key": key, "voice": vname(v), "clip_floor": VF[vname(v)], "limit_voice": wo.floor["limit_db"], "applied": wo.floor["applied"],
                 "identical": bool(len(xo) == len(xf) and np.array_equal(xo, xf)), "same_events": ev(wo) == ev(wf),
                 "events_voice": ev(wo), "events_fixed": ev(wf), "floor_fires": [len(floor_events(wo)), len(floor_events(wf))],
                 "take_floor": take_floor(xo), "audio_s": round(len(xo) / SR, 2), "status": [wo.report()["status"], wf.report()["status"]]}
            R["B"].append(c); dump()
            log("B", key, {k: c[k] for k in ("limit_voice", "applied", "identical", "same_events", "floor_fires", "take_floor", "status")})
B = R["B"]; bf = [c for c in B if c["applied"] == "fixed"]; bv = [c for c in B if c["applied"] == "voice"]
check("B_fixed_limit_voices_identical", all(c["identical"] and c["same_events"] for c in bf) if bf else None,
      f"{sum(c['identical'] and c['same_events'] for c in bf)}/{len(bf)} renders of voices whose limit stays fixed: bit-identical, same events")
R["B_raised"] = [{k: c[k] for k in ("key", "clip_floor", "limit_voice", "identical", "same_events", "floor_fires")} for c in bv]
detail["B_raised_limit_voices"] = (f"{len(bv)} renders of voices whose limit is raised: {sum(c['identical'] and c['same_events'] for c in bv)} identical "
                                   f"to the fixed path; floor fires voice/fixed {[c['floor_fires'] for c in bv]} (reported, not required)")
print("INFO B_raised_limit_voices:", detail["B_raised_limit_voices"], flush=True)


# ---- C: noise bed -----------------------------------------------------------------------------------------------------------------
def pink(n, db, seed=5):
    g = np.random.default_rng(seed); f = np.fft.rfftfreq(n, 1 / SR); X = np.fft.rfft(g.standard_normal(n))
    X[1:] /= np.sqrt(f[1:]); X[0] = 0; y = np.fft.irfft(X, n)
    return (y * 10 ** (db / 20) / np.sqrt(np.mean(y ** 2))).astype(np.float32)


NB = pink(300 * SR, args.noise_db); S0 = int(args.noise_from * SR)


class Noisy(vv_rollback.Watch):
    """A Watch that hears the noise bed NB from S0 on (position-indexed, so re-rendered audio gets the same bed)."""
    def _append(self, x):
        a = self._n; b = a + len(x)
        if b > S0:
            x = x.copy(); i = max(a, S0); x[i - a:] += NB[i:b]
        super()._append(x)


live = {}
for v in (args.noisy[0], args.clean[0]):
    key = f"{vname(v)}_t0_{args.seeds[0]}"
    x, w, cap, wall = render(v, 0, args.seeds[0], True, cls=Noisy)
    fe = floor_events(w)
    live[key] = {"limit": w.floor["limit_db"], "floor_fires": len(fe), "first_floor_event": fe[0] if fe else None, "rollbacks": w.rollbacks,
                 "status": w.report()["status"], "floor_issues": [i for i in w.issues if i["rule"].startswith("floor")], "wall_s": wall}
    log("C live", key, live[key])
R["C"]["live"] = live; dump()
check("C_live_noise_bed_fires", all(c["floor_fires"] > 0 for c in live.values()),
      "; ".join(f"{k}: limit {c['limit']}, {c['floor_fires']} floor fires, first {c['first_floor_event']}" for k, c in live.items()))


def scan_floor(x, fl):
    p = f"{OUT}/_scan.wav"; wav(x, p)
    r = [i for i in vv_rollback.scan(p, guards=("floor",), floor=fl) if i["rule"].startswith("floor")]
    os.remove(p); return r


def bed(x, level):
    y = x.copy(); y[S0:] += NB[: len(y) - S0] * np.float32(10 ** ((level - args.noise_db) / 20)); return y


levels = [-75, -70, -67, -64, -62, -60, -58, -56, -55, -53, -50]
offl = {}
for key, (v, x, part) in TAKES.items():
    fl = vv_rollback.floor_limits([v]); fires = {L: len(scan_floor(bed(x, L), fl)) > 0 for L in levels}
    offl[key] = {"part": part, "limit": fl["limit_db"], "fires_no_bed": len(scan_floor(x, fl)), "fires_with_bed": len(scan_floor(bed(x, args.noise_db), fl)),
                 "quietest_bed_that_fires_db": min([L for L in levels if fires[L]], default=None), "sweep": fires}
    log("C offline", key, {k: offl[key][k] for k in ("limit", "fires_no_bed", "fires_with_bed", "quietest_bed_that_fires_db")})
R["C"]["offline"] = offl; R["C"]["noise_db"] = args.noise_db; R["C"]["noise_from_s"] = args.noise_from; dump()
check("C_offline_noise_bed_fires", all(c["fires_with_bed"] > 0 for c in offl.values()),
      f"{sum(c['fires_with_bed'] > 0 for c in offl.values())}/{len(offl)} takes with a {args.noise_db:g} dB bed fire the floor rule at their voice limit")
detail["C_offline_no_bed"] = (f"{sum(c['fires_no_bed'] == 0 for c in offl.values())}/{len(offl)} final takes without the bed: no floor fire at their "
                              f"voice limit (reported, not required: a final take may keep an issue the guard accepted)")
print("INFO C_offline_no_bed:", detail["C_offline_no_bed"], flush=True)

# ---- D: switch off == the code before per-voice limits ------------------------------------------------------------------------------
if args.baseline:
    bz = np.load(f"{OUT}/baseline_A.npz"); bm = json.load(open(f"{OUT}/baseline_A.npz.json"))
    for c in A:
        xb = bz[c["key"]]; xf = FIXED[c["key"]]
        R["D"][c["key"]] = {"identical": bool(len(xb) == len(xf) and np.array_equal(xb, xf)), "same_events": c["events_fixed"] == bm[c["key"]]["events"],
                            "events": len(bm[c["key"]]["events"])}
    D = R["D"]
    check("D_switch_off_identical", all(d["identical"] and d["same_events"] for d in D.values()),
          f"{sum(d['identical'] and d['same_events'] for d in D.values())}/{len(D)} fixed-limit renders bit-identical to the baseline code, same events "
          f"(baseline events per render {[d['events'] for d in D.values()]})")
else:
    check("D_switch_off_identical", None, "no --baseline given")

R["checks"] = {k: "NOT RUN" if v is None else "PASS" if v else "FAIL" for k, v in checks.items()}; R["check_detail"] = detail; dump()
torch.cuda.empty_cache(); log("DONE")
