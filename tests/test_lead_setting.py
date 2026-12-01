#!/usr/bin/env python
"""test_lead_setting.py: the lead guard's lead-in limit SETTING (vv_rollback.lead_limits(voices, limit=...)): "strict", a margin
in dB (default 8), or "off". Deterministic mode, batch 1, setup as tests/test_voice_leadin.py (merged pass with the slab, back 0.5 s,
DEFAULT_GUARDS without gap, 0.8 / 0.95, cfg 1.3, 7 steps, per-voice floor limit on).
  U  unit (CPU)     the setting's parser (accepted and refused values); each mode's limits for --breathy and --clean voices
                    (strict -50; margin: loudest lead-in level + margin, -50 for a clip with dead-air pauses; off: no limit);
                    the default is 8 dB; the S1c call forms (on=False, margin=1) still mean strict and a 1 dB margin.
  W  Watch._lead    (CPU) --openings DIR (raw first draws named VOICE_tT_S.wav): --raw NAME ... (default en-Maya_woman_t0_1
                    and _t2_1, the two seed-1 inhales) each judged under strict (must fire "before the first word"), the
                    8 dB margin (must pass) and off (must pass). Synthetic openings: a 0.2 s sound at -40 dB in the dead air
                    (strict fires; 8 dB and off pass), a 40 ms click at -25 dB (strict and 8 dB fire, off passes), a pop in
                    the first 10 ms (strict and 8 dB fire, off passes), a sound running
                    into the word longer than a rise, and one with under 80 ms of silence before it (both fire under strict
                    and 8 dB; off passes them: "off" turns off every lead-in rule), a 40 ms burst 6 dB over / under the 8 dB limit (over: strict and 8 dB fire; under: strict only; off passes both).
  E  real effects   --effects DIR --spots spots.json: the hand-zeroed lead-in effects (the entries with before_cal) as openings,
                    judged by the real Watch._lead under strict, each raised voice's 8 dB limit and off. Reported; checked only
                    for consistency (whatever 8 dB catches, strict catches).
  G  GPU renders    --cases VOICE=t:s,... x modes strict / margin 1 / default (8) / off, --clean cases x strict, default:
                    * strict is bit-identical (audio and guard events) to --baseline's fixed path, and margin 1 to its voice
                      path (--baseline: a checkout of the S1c commit, lead_limits(voices, on=...); a child process renders them);
                    * at 8 dB no dead-air fire at or under the limit; where strict fired on dead air at a level under the 8 dB
                      limit, the 8 dB render has none (--must-pass: those cases are named in the report);
                    * off: no render has any lead-in fire; where strict never fires a lead-in rule, off, 1 dB and 8 dB
                      are bit-identical to strict;
                    * clean voices: default renders bit-identical to strict;
                    * a 40 ms noise burst 6 dB over the 8 dB limit, heard live by the guard only, still fires.
Run:  python tests/test_lead_setting.py OUT --breathy MAYA.wav FRANK.wav --clean ALICE.wav CARTER.wav --cases "en-Maya_woman=0:1,2:1" ...
      --baseline S1C_TREE --openings DIR --effects DIR --spots JSON [--model PATH]
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse, glob, json, re, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common

TEXTS = ["Speaker 1: She shut the shutters before the storm arrived, and the house went quiet.",
         "Speaker 1: Charles checked the chimney twice before dawn, then went back to bed.",
         "Speaker 1: The ferry left at seven, and the harbour lights faded behind it.",
         "Speaker 1: Well, I suppose we should start without them after all.",
         "Speaker 1: Shadows crept across the floor as the sun went down over the hills.",
         "Speaker 1: Hello again. It has been a long time since we last spoke.",
         "Speaker 1: Children were chasing each other through the square all afternoon.",
         "Speaker 1: Yes. That is exactly what I meant when I said it."]
# what the demo voices must give at the default 8 dB (clip lead-in level + 8, or -50 when the pauses are dead air)
EXPECT8 = {"en-Maya_woman": -36.68, "en-Frank_man": -38.48, "zh-Xinran_woman": -37.08, "en-Alice_woman": -50.0, "en-Carter_man": -50.0}


def extra_args(ap):
    ap.add_argument("--breathy", nargs="+", required=True, help="voices whose clip breathes in its pauses")
    ap.add_argument("--clean", nargs="+", required=True, help="voices whose clip's pauses are dead air")
    ap.add_argument("--texts", nargs="+", default=TEXTS, help="single-speaker scripts")
    ap.add_argument("--cases", nargs="+", required=True, help="G: text:seed pairs per breathy voice, VOICE=t:s,t:s")
    ap.add_argument("--clean-cases", nargs="+", default=["0:1", "1:2"], help="G: text:seed pairs, rendered for every --clean voice")
    ap.add_argument("--steps", type=int, default=7)
    ap.add_argument("--burst-db", type=float, default=6.0, help="burst RMS level over the 8 dB limit, dB (default 6)")
    ap.add_argument("--baseline", default=None, help="G: root of a checkout of the S1c commit (lead_limits(voices, on=..., margin=...))")
    ap.add_argument("--openings", default=None, help="W: a directory of raw first draws VOICE_tT_S.wav")
    ap.add_argument("--raw", nargs="+", default=["en-Maya_woman_t0_1", "en-Maya_woman_t2_1"], help="W: the raw draws that strict fires on and 8 dB passes")
    ap.add_argument("--effects", default=None, help="E: a directory of opening wavs with a lead-in effect")
    ap.add_argument("--spots", default=None, help="E: spots.json; only the entries with before_cal (the 30) count")
    ap.add_argument("--child", default=None, help=argparse.SUPPRESS)


args = common.parse_args(__doc__.splitlines()[0], voices=None, extra=extra_args)
OUT = args.out
SR = 24000; BACK = 0.5
def vname(v): return os.path.splitext(os.path.basename(v))[0]


def cases_G():
    """[(voice, text index, seed)] from --cases."""
    out = []
    for c in args.cases:
        vn, pairs = c.split("=", 1); v = [x for x in args.breathy if vname(x) == vn][0]
        out += [(v, int(t), int(s)) for t, s in (p.split(":") for p in pairs.split(","))]
    return out


def clean_cases():
    return [(v, int(t), int(s)) for v in args.clean for t, s in (p.split(":") for p in args.clean_cases)]


# ---- G, part 1: the S1c renders, in a child process that imports the S1c tree
if args.baseline and not args.child:
    t0 = time.time()
    cmd = [sys.executable, os.path.abspath(__file__), OUT, "--breathy", *args.breathy, "--clean", *args.clean, "--texts", *args.texts,
           "--cases", *args.cases, "--clean-cases", *args.clean_cases, "--steps", str(args.steps), "--model", args.model,
           "--baseline", args.baseline, "--child", f"{OUT}/s1c_G.npz"]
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
def wav(x, path): sf.write(path, x, SR, subtype="FLOAT")


if args.child:   # G part 1: the S1c tree's fixed path (on=False) and voice path (margin 1)
    proc, model, MERGED, GUARDED = load()
    log("S1c child:", vv_rollback.__file__, "margin", vv_rollback.VOICE_LEAD_MARGIN, "has lead_mode:", hasattr(vv_rollback, "lead_mode"))
    if hasattr(vv_rollback, "lead_mode") or vv_rollback.VOICE_LEAD_MARGIN != 1.0 or not hasattr(vv_rollback, "lead_limits"):
        sys.exit("--baseline must be the S1c commit (lead_limits without a setting, margin 1)")
    D = {}; meta = {}
    for v, ti, s in cases_G() + clean_cases():
        for kind, on in (("fixed", False), ("voice", True)):
            w = vv_rollback.Watch(mode="live", seed=s, back=BACK, guards=GUARDS, floor=vv_rollback.floor_limits([v]), lead=vv_rollback.lead_limits([v], on=on), log=lambda m: None)
            x, cap = gen(args.texts[ti], v, s, w); key = f"{kind}_{vname(v)}_t{ti}_{s}"
            D[key] = x; meta[key] = {"events": ev(w), "limit": w.lead["limit_db"], "cap": cap}
            log("S1c", key, round(len(x) / SR, 2), "s,", len(w.events), "events, limit", w.lead["limit_db"])
    np.savez(args.child, **D); json.dump(meta, open(args.child + ".json", "w"), indent=1, default=str)
    torch.cuda.empty_cache(); sys.exit(0)

W = vv_rollback.Watch
R = {"model": args.model, "guards": GUARDS, "decoding": SAMP, "steps": args.steps, "back": BACK, "default_margin_db": vv_rollback.VOICE_LEAD_MARGIN,
     "fixed_db": vv_rollback.LEAD_FIXED, "texts": args.texts, "U": {}, "W": {}, "E": {}, "G": {}}
def dump(): json.dump(R, open(f"{OUT}/result.json", "w"), indent=1, default=str)
checks, detail = {}, {}
def check(k, ok, d):
    checks[k] = ok; detail[k] = d; print(f"{'NOT RUN' if ok is None else 'PASS' if ok else 'FAIL'} {k}: {d}", flush=True)


def frames(x):
    h = SR // 100; n = len(x) // h
    return 20 * np.log10(np.sqrt((np.asarray(x[: n * h], np.float64).reshape(n, h) ** 2).mean(1)) + 1e-9)


def lead_rule(x, lead):
    """Watch._lead (live) on an opening x under a lead_limits() dict: the rule string, '' for a clean opening, None if undecided."""
    w = W(mode="live", log=lambda m: None, guards=("lead",), lead=lead)
    w.buf = np.asarray(x, np.float32); r = w._lead()
    return r[1] if r is not None else ("" if w.lead_done else None)


def opening(x):
    """The guard's view of an opening: first word (60 ms over -35), its rise start (walked back over -50), the dead air's loudest frame."""
    db = frames(x[: 4 * SR]); n = len(db); on = None
    for i in range(n - W.LEAD_ONRUN + 1):
        if (db[i: i + W.LEAD_ONRUN] > W.LEAD_ON).all(): on = i; break
    e = n if on is None else on; a = e
    while a > 0 and db[a - 1] > W.LEAD_AIR: a -= 1
    return {"word_s": e / 100, "rise_s": a / 100, "dead_air_max_db": round(float(db[:a].max()), 2) if a else None, "first_10ms_db": round(float(db[0]), 2)}


DEAD = re.compile(r"lead-in: (-?\d+) dB before the first word")
F0 = re.compile(r"lead-in: -?\d+ dB in the first 10 ms")
def dead_air_fires(w): return [e for e in w.events if DEAD.match(e[1])]
def f0_fires(w): return [e for e in w.events if F0.match(e[1])]
def lead_fires(w): return [e for e in w.events if e[1].startswith("lead-in")]

# ---- U: unit checks (CPU) ----------------------------------------------------------------------------------------------------------
allv = args.breathy + args.clean
VL = {vname(v): vv_rollback.voice_lead(v) for v in allv}
good = [("strict", ("strict", None)), ("off", ("off", None)), ("  Strict ", ("strict", None)), ("OFF", ("off", None)), (8, ("margin", 8.0)),
        (8.0, ("margin", 8.0)), ("8", ("margin", 8.0)), (0, ("margin", 0.0)), (-3.5, ("margin", -3.5)), (True, ("margin", vv_rollback.VOICE_LEAD_MARGIN)),
        (False, ("strict", None))]
bad = [None, "", "loose", "on", float("nan"), float("inf"), [], {}, "8dB"]
okp = {repr(k): vv_rollback.lead_mode(k) == v for k, v in good}
badp = {}
for b in bad:
    try: vv_rollback.lead_mode(b); badp[repr(b)] = False
    except ValueError as e: badp[repr(b)] = repr(b) in str(e)   # the message names the value
R["U"]["parser"] = {"accepted": okp, "refused": badp}
check("U_parser", all(okp.values()) and all(badp.values()), f"{sum(okp.values())}/{len(okp)} accepted values parse as expected; {sum(badp.values())}/{len(badp)} bad values raise ValueError")
check("U_default_is_8", vv_rollback.VOICE_LEAD_MARGIN == 8.0 and vv_rollback.lead_limits(allv) == vv_rollback.lead_limits(allv, limit=8),
      f"VOICE_LEAD_MARGIN {vv_rollback.VOICE_LEAD_MARGIN}; lead_limits(voices) == lead_limits(voices, limit=8): {vv_rollback.lead_limits(allv) == vv_rollback.lead_limits(allv, limit=8)}")
rows = {}; ok = True
for v in allv:
    n = vname(v); lv = VL[n]["lead"]
    s = vv_rollback.lead_limits([v], limit="strict"); d = vv_rollback.lead_limits([v]); o = vv_rollback.lead_limits([v], limit="off"); m1 = vv_rollback.lead_limits([v], limit=1)
    exp8 = max(-50.0, round(lv + 8, 2)) if lv is not None else -50.0; exp1 = max(-50.0, round(lv + 1, 2)) if lv is not None else -50.0
    good_v = (s["limit_db"] == -50.0 and s["mode"] == "strict" and s["applied"] == "fixed"
              and d["limit_db"] == exp8 and d["mode"] == "margin" and d["margin_db"] == 8.0 and d["applied"] == ("voice" if exp8 != -50.0 else "fixed")
              and (n not in EXPECT8 or d["limit_db"] == EXPECT8[n])
              and o["limit_db"] is None and o["mode"] == "off" and o["applied"] == "off"
              and m1["limit_db"] == exp1
              and vv_rollback.lead_limits([v], on=False)["limit_db"] == -50.0 and vv_rollback.lead_limits([v], on=False)["mode"] == "strict"
              and vv_rollback.lead_limits([v], margin=1)["limit_db"] == exp1)
    ok &= good_v; rows[n] = {"clip_lead_db": lv, "strict": s["limit_db"], "default_8": d["limit_db"], "margin_1": m1["limit_db"], "off": o["limit_db"], "ok": good_v}
R["U"]["limits"] = rows
check("U_limits_per_mode", ok, "; ".join(f"{n}: clip {r['clip_lead_db']} strict {r['strict']} 8dB {r['default_8']} 1dB {r['margin_1']} off {r['off']}" for n, r in rows.items()))
multi = vv_rollback.lead_limits(allv)
check("U_multi_speaker_loudest", multi["limit_db"] == max(r["default_8"] for r in rows.values()), f"row of all voices -> {multi['limit_db']}")
dump()

# ---- W: Watch._lead on raw draws and synthetic openings (CPU) ---------------------------------------------------------------------
def noise(n, db, seed=3):
    y = np.random.default_rng(seed).standard_normal(n); return (y * 10 ** (db / 20) / np.sqrt(np.mean(y ** 2))).astype(np.float32)


def synth(lead_sound=None, first10=None, silence_s=0.6, rise_s=0.0, word_s=0.5, tail_s=0.6):
    """silence_s of dead air, a word (-20 dB noise, word_s) with rise_s of -45 dB noise joined before it; lead_sound = (start_s, len_s, dB)
    in the dead air; first10 = dB of the first 10 ms (a pop)."""
    x = noise(int(SR * 3.0), -80.0, 5)
    w0 = int(silence_s * SR)
    if rise_s: x[w0: w0 + int(rise_s * SR)] = noise(int(rise_s * SR), -45.0, 6); w0 += int(rise_s * SR)
    x[w0: w0 + int(word_s * SR)] = noise(int(word_s * SR), -20.0, 7)
    if lead_sound: a, l, db = lead_sound; x[int(a * SR): int((a + l) * SR)] = noise(int(l * SR), db, 8)
    if first10 is not None: x[: SR // 100] = noise(SR // 100, first10, 9)
    return x


modes = {"strict": vv_rollback.lead_limits(args.breathy[:1], limit="strict"), "8dB": vv_rollback.lead_limits(args.breathy[:1], limit=8), "off": vv_rollback.lead_limits(args.breathy[:1], limit="off")}
L8 = modes["8dB"]["limit_db"]
Wr = {"limit_8dB": L8, "raw": {}, "synthetic": {}}
raw_ok = bool(args.openings)
if args.openings:
    for nm in args.raw:
        x, sr = sf.read(os.path.join(args.openings, nm + ".wav"), dtype="float32"); assert sr == SR
        r = {m: lead_rule(x, lead) for m, lead in modes.items()}
        Wr["raw"][nm] = dict(r, opening=opening(x))
        raw_ok &= (bool(r["strict"]) and DEAD.match(r["strict"]) is not None and r["8dB"] == "" and r["off"] == "")
    # the draws must be Maya's: the 8 dB limit is the first breathy voice's
    check("W_raw_inhales", raw_ok, "; ".join(f"{nm}: dead air max {v['opening']['dead_air_max_db']} dB, limit {L8}; strict {v['strict']!r}; 8 dB {v['8dB']!r}; off {v['off']!r}" for nm, v in Wr["raw"].items()))
else: check("W_raw_inhales", None, "no --openings given")
syn = {"dead_air_0.2s_-40dB": synth(lead_sound=(0.2, 0.2, -40.0)), "click_40ms_-25dB": synth(lead_sound=(0.2, 0.04, -25.0)), "pop_first10ms": synth(first10=-30.0),
       "long_rise": synth(rise_s=0.45), "no_silence": synth(silence_s=0.04), "burst_L8+6": synth(lead_sound=(0.2, 0.04, L8 + 6.0)),
       "burst_L8-6": synth(lead_sound=(0.2, 0.04, L8 - 6.0)), "clean": synth()}
exp = {"dead_air_0.2s_-40dB": (1, 0, 0), "click_40ms_-25dB": (1, 1, 0), "pop_first10ms": (1, 1, 0), "long_rise": (1, 1, 0), "no_silence": (1, 1, 0),
       "burst_L8+6": (1, 1, 0), "burst_L8-6": (1, 0, 0), "clean": (0, 0, 0)}
synok = True
for k, x in syn.items():
    r = {m: lead_rule(x, lead) for m, lead in modes.items()}; Wr["synthetic"][k] = r
    got = tuple(int(bool(r[m])) for m in ("strict", "8dB", "off")); synok &= got == exp[k]
    Wr["synthetic"][k]["fires (strict, 8dB, off)"] = got; Wr["synthetic"][k]["expected"] = exp[k]
R["W"] = Wr; dump()
check("W_synthetic", synok, "; ".join(f"{k}: fires strict/8dB/off {v['fires (strict, 8dB, off)']} (expected {v['expected']})" for k, v in Wr["synthetic"].items()))
check("W_off_passes_rise_rules", not any(bool(Wr["synthetic"][k]["off"]) for k in ("long_rise", "no_silence")), "off retakes neither a rise longer than 0.3 s nor a sound with under 80 ms of silence before it: "
      + "; ".join(f"{k}: {Wr['synthetic'][k]['off']!r}" for k in ("long_rise", "no_silence")))

# ---- E: real effects (CPU) -----------------------------------------------------------------------------------------------------------
if args.effects:
    keep = None
    if args.spots: keep = {r["name"] for r in json.load(open(args.spots)) if r.get("before_cal")}
    raised = sorted({(vname(v), vv_rollback.lead_limits([v])["limit_db"]) for v in allv if vv_rollback.lead_limits([v])["applied"] == "voice"}, key=lambda kv: kv[1])
    eff = {}
    for p in sorted(glob.glob(os.path.join(args.effects, "*.wav"))):
        nm = os.path.basename(p)[:-4]
        if keep is not None and nm not in keep: continue
        x, sr = sf.read(p, dtype="float32", always_2d=True); x = x.mean(1); assert sr == SR, (p, sr)
        eff[nm] = {"strict": lead_rule(x, vv_rollback.lead_limits([], limit="strict")), "off": lead_rule(x, vv_rollback.lead_limits([], limit="off")),
                   **{k: lead_rule(x, vv_rollback.lead_limits([v for v in allv if vname(v) == k], limit=8)) for k, _ in raised}}
    caught = {m: sum(bool(e[m]) for e in eff.values()) for m in ["strict", "off"] + [k for k, _ in raised]}
    consist = all(bool(e["strict"]) for e in eff.values() if any(e[k] for k, _ in raised)) and all(not e["off"] or e["strict"] for e in eff.values())
    R["E"] = {"limits_8dB": dict(raised), "n": len(eff), "caught": caught, "effects": eff}; dump()
    print(f"INFO E_real_effects: {len(eff)} effects{' (before_cal)' if keep is not None else ''}; caught by the lead guard (real Watch._lead): strict -50: {caught['strict']}; "
          + "; ".join(f"{k} 8 dB ({L:g}): {caught[k]}" for k, L in raised) + f"; off: {caught['off']}", flush=True)
    check("E_consistent", consist, f"every effect caught at 8 dB or off is caught by strict ({len(eff)} effects)")
else: check("E_consistent", None, "no --effects given")

# ---- G: GPU renders ------------------------------------------------------------------------------------------------------------------
proc, model, MERGED, GUARDED = load()
log("loaded", {"guards": GUARDS})


def render(v, ti, s, limit, cls=vv_rollback.Watch):
    w = cls(mode="live", seed=s, back=BACK, guards=GUARDS, floor=vv_rollback.floor_limits([v]), lead=vv_rollback.lead_limits([v], limit=limit), log=lambda m: None)
    t0 = time.time(); x, cap = gen(args.texts[ti], v, s, w)
    return x, w, cap, round(time.time() - t0, 1)


def cut(x):
    o = opening(x); n = int(max(3.0, o["word_s"] + 2.0) * SR); return x[:n]


G, X = [], {}
for v, ti, s in cases_G():
    key = f"{vname(v)}_t{ti}_{s}"; c = {"key": key, "voice": vname(v), "text": ti, "seed": s, "clip_lead": VL[vname(v)]["lead"]}
    for mode, lim in (("strict", "strict"), ("m1", 1), ("d8", 8), ("off", "off")):
        x, w, cap, wall = render(v, ti, s, lim); X[(key, mode)] = x
        c[mode] = {"limit": w.lead["limit_db"], "audio_s": round(len(x) / SR, 2), "events": ev(w), "dead_air_fires": [[e[0], int(DEAD.match(e[1]).group(1)), e[1]] for e in dead_air_fires(w)],
                   "f0_fires": [e[1] for e in f0_fires(w)], "lead_fires": len(lead_fires(w)), "status": w.report()["status"], "wall_s": wall, "step_cap": cap, "opening": opening(x)}
    G.append(c); R["G"]["cases"] = G; dump()
    log("G", key, {m: (c[m]["limit"], [f[1] for f in c[m]["dead_air_fires"]], len(c[m]["f0_fires"]), c[m]["lead_fires"]) for m in ("strict", "m1", "d8", "off")})
# the clean voices: strict vs the default 8 dB
CL = []
for v, ti, s in clean_cases():
    key = f"{vname(v)}_t{ti}_{s}"; xs, ws, _, _ = render(v, ti, s, "strict"); xd, wd, _, _ = render(v, ti, s, 8); X[(key, "strict")] = xs; X[(key, "d8")] = xd
    CL.append({"key": key, "limit_d8": wd.lead["limit_db"], "applied": wd.lead["applied"], "identical": bool(len(xs) == len(xd) and np.array_equal(xs, xd)),
               "same_events": ev(ws) == ev(wd), "lead_fires": [len(lead_fires(wd)), len(lead_fires(ws))], "audio_s": round(len(xd) / SR, 2)})
    log("G clean", key, CL[-1])
R["G"]["clean"] = CL; dump()

# G1/G2: bit-identity with the S1c tree
if args.baseline:
    bz = np.load(f"{OUT}/s1c_G.npz"); bm = json.load(open(f"{OUT}/s1c_G.npz.json"))
    def idem(key, mode, kind):
        xb = bz[f"{kind}_{key}"]; xn = X[(key, mode)]; return bool(len(xb) == len(xn) and np.array_equal(xb, xn))
    S, M1 = {}, {}
    for c in G:
        eb = bm[f"fixed_{c['key']}"]["events"]; S[c["key"]] = {"identical": idem(c["key"], "strict", "fixed"), "same_events": c["strict"]["events"] == eb, "events": len(eb)}
        eb = bm[f"voice_{c['key']}"]["events"]; M1[c["key"]] = {"identical": idem(c["key"], "m1", "voice"), "same_events": c["m1"]["events"] == eb, "events": len(eb), "limit": c["m1"]["limit"]}
    for c in CL:   # clean voices: S1c fixed and S1c voice (margin 1) against strict here (audio only)
        S[c["key"]] = {"identical": idem(c["key"], "strict", "fixed"), "same_events": None}; M1[c["key"]] = {"identical": idem(c["key"], "strict", "voice"), "same_events": None}
    R["G"]["vs_s1c_fixed"] = S; R["G"]["vs_s1c_voice_margin1"] = M1
    check("G_strict_equals_S1c_fixed", all(r["identical"] and r["same_events"] in (True, None) for r in S.values()),
          f"{sum(r['identical'] and r['same_events'] in (True, None) for r in S.values())}/{len(S)} renders bit-identical to the S1c fixed path (events equal on the {len(G)} breathy-voice cases; events per render {[r['events'] for r in S.values() if 'events' in r]})")
    check("G_margin1_equals_S1c_voice", all(r["identical"] and r["same_events"] in (True, None) for k, r in M1.items() if k in {c['key'] for c in G}),
          f"{sum(r['identical'] and r['same_events'] in (True, None) for k, r in M1.items() if k in {c['key'] for c in G})}/{len(G)} breathy-voice renders at margin 1 bit-identical to the S1c voice path, same events "
          f"(events per render {[r['events'] for k, r in M1.items() if k in {c['key'] for c in G}]}); limits here {[c['m1']['limit'] for c in G]}")
else:
    check("G_strict_equals_S1c_fixed", None, "no --baseline given"); check("G_margin1_equals_S1c_voice", None, "no --baseline given")

# G3: the 8 dB limit
still = [(c["key"], f) for c in G for f in c["d8"]["dead_air_fires"] if f[1] <= c["d8"]["limit"]]
gone = [(c["key"], f) for c in G for f in c["strict"]["dead_air_fires"] if -50 < f[1] <= c["d8"]["limit"] and f[1] <= c["d8"]["limit"]]
passed = [c["key"] for c in G if c["strict"]["dead_air_fires"] and not c["d8"]["dead_air_fires"]]
check("G_8dB_no_fire_at_own_level", not still and bool(passed),
      f"dead-air fires at or under the 8 dB limit: strict path {len(gone)} in {len({k for k, _ in gone})} renders, 8 dB path {len(still)}; cases where strict fired on dead air and 8 dB did not: {passed}; "
      f"all dead-air fires per case (strict / 8 dB): " + "; ".join(f"{c['key']} {[f[1] for f in c['strict']['dead_air_fires']]} / {[f[1] for f in c['d8']['dead_air_fires']]} (limit {c['d8']['limit']})" for c in G if c["strict"]["dead_air_fires"] or c["d8"]["dead_air_fires"]))
want = [c for c in G if c["voice"] == "en-Maya_woman" and c["text"] in (0, 2) and c["seed"] == 1]
check("G_maya_seed1_inhales_pass_at_8dB", bool(want) and all(c["strict"]["dead_air_fires"] and not c["d8"]["dead_air_fires"] for c in want),
      "; ".join(f"{c['key']}: strict dead-air fires {[f[1] for f in c['strict']['dead_air_fires']]}, 8 dB {[f[1] for f in c['d8']['dead_air_fires']]} (limit {c['d8']['limit']})" for c in want) or "no Maya t0:1 / t2:1 case in --cases")
# G4: off
with_dead = [c for c in G if c["strict"]["dead_air_fires"] or c["strict"]["f0_fires"]]
check("G_off_no_lead_in_fire", all(not c["off"]["lead_fires"] and not c["off"]["dead_air_fires"] and not c["off"]["f0_fires"] for c in G) and bool(with_dead),
      f"off: dead-air fires {sum(len(c['off']['dead_air_fires']) for c in G)}, first-10 ms fires {sum(len(c['off']['f0_fires']) for c in G)} in {len(G)} renders; "
      f"strict had {sum(len(c['strict']['dead_air_fires']) for c in G)} dead-air and {sum(len(c['strict']['f0_fires']) for c in G)} first-10 ms fires in {len(with_dead)} of them; "
      f"lead-in fires per render strict/8 dB/off: " + "; ".join(f"{c['key']} {c['strict']['lead_fires']}/{c['d8']['lead_fires']}/{c['off']['lead_fires']}" for c in G))
same_nofire = [c for c in G if c["strict"]["lead_fires"] == 0]
def alike(c, m): return bool(len(X[(c["key"], m)]) == len(X[(c["key"], "strict")]) and np.array_equal(X[(c["key"], m)], X[(c["key"], "strict")])) and c[m]["events"] == c["strict"]["events"]
check("G_identical_when_strict_never_fires", bool(same_nofire) and all(alike(c, m) for c in same_nofire for m in ("m1", "d8", "off")),
      f"{len(same_nofire)} of {len(G)} cases where strict has no lead-in fire ({[c['key'] for c in same_nofire]}): 1 dB, 8 dB and off bit-identical to strict with the same events: "
      f"{sum(alike(c, m) for c in same_nofire for m in ('m1', 'd8', 'off'))}/{3 * len(same_nofire)}")
for c in G:   # saved for a human: what each mode ended with (>= 3 s)
    for mode in ("strict", "d8", "off"):
        wav(cut(X[(c["key"], mode)]), f"{OUT}/G_{c['key']}_{mode}.wav")
# G5: clean voices
check("G_clean_default_identical_to_strict", bool(CL) and all(c["applied"] == "fixed" and c["identical"] and c["same_events"] for c in CL),
      f"{sum(c['applied'] == 'fixed' for c in CL)}/{len(CL)} keep -50 at 8 dB; {sum(c['identical'] and c['same_events'] for c in CL)}/{len(CL)} bit-identical to strict with the same events")
R["G"]["status_all_clean"] = all(c[m]["status"] == "clean" for c in G for m in ("strict", "m1", "d8", "off")); R["G"]["statuses"] = {c["key"]: {m: c[m]["status"] for m in ("strict", "m1", "d8", "off")} for c in G}; dump()


# G6: a real burst over the 8 dB limit, heard live by the guard only
def burst(n, db, seed=11):
    g = np.random.default_rng(seed); y = g.standard_normal(n); f = min(n // 4, int(0.01 * SR))
    y[:f] *= np.linspace(0, 1, f); y[-f:] *= np.linspace(1, 0, f)
    return (y * 10 ** (db / 20) / np.sqrt(np.mean(y ** 2))).astype(np.float32)


BN = int(0.04 * SR)   # under the guard's 60 ms of word level: a click-like burst, so it can sit far over a limit that is itself close to -35 dB
class Burst(vv_rollback.Watch):
    """A Watch that hears a 40 ms noise burst at BURST_AT (position-indexed: a retake hears it again at the same place)."""
    BURST_DB = -40.0; BURST_AT = 0
    def _append(self, x):
        a = self._n; b = a + len(x); s0 = self.BURST_AT; s1 = s0 + BN
        if b > s0 and a < s1:
            x = x.copy(); i, j = max(a, s0), min(b, s1); x[i - a: j - a] += burst(BN, self.BURST_DB)[i - s0: j - s0]
        super()._append(x)


live = {}
for v in args.breathy:
    cs = [c for c in G if c["voice"] == vname(v) and c["d8"]["lead_fires"] == 0]   # the 8 dB first draw passed: a fire here is the burst's
    if not cs: live[vname(v)] = {"skipped": "no case whose first draw passed at 8 dB"}; continue
    c = max(cs, key=lambda c: c["d8"]["opening"]["rise_s"]); ti, s = c["text"], c["seed"]
    at = c["d8"]["opening"]["rise_s"] - 0.05 - BN / SR
    if at < W.LEAD_MIN: live[f"{vname(v)}_t{ti}_{s}"] = {"skipped": f"dead air {c['d8']['opening']['rise_s']}s too short"}; continue
    Lv = vv_rollback.lead_limits([v], limit=8)["limit_db"]; Burst.BURST_DB = Lv + args.burst_db; Burst.BURST_AT = int(at * SR)
    x, w, cap, wall = render(v, ti, s, 8, cls=Burst)
    lf = lead_fires(w); e = lf[0] if lf else None; m = re.search(r"at ([0-9.]+)s", e[1]) if e else None
    live[f"{vname(v)}_t{ti}_{s}"] = {"limit": Lv, "burst_rms_db": Burst.BURST_DB, "burst_at_s": round(at, 3), "lead_fires": len(lf), "first_lead_event": e,
                                     "fire_at_burst": bool(m) and float(m.group(1)) >= at + BN / SR, "status": w.report()["status"], "wall_s": wall}
    log("G burst", vname(v), live[f"{vname(v)}_t{ti}_{s}"])
R["G"]["burst_live"] = live; dump()
check("G_burst_over_8dB_fires", bool(live) and any("skipped" not in c for c in live.values()) and all(c["lead_fires"] and c["fire_at_burst"] for c in live.values() if "skipped" not in c),
      "; ".join(f"{k}: {c['skipped']}" if "skipped" in c else f"{k}: limit {c['limit']}, burst {c['burst_rms_db']:g} dB RMS at {c['burst_at_s']}s, {c['lead_fires']} lead-in fires, first {c['first_lead_event']}, after the burst: {c['fire_at_burst']}" for k, c in live.items()))

R["checks"] = {k: "NOT RUN" if v is None else "PASS" if v else "FAIL" for k, v in checks.items()}; R["check_detail"] = detail; dump()
torch.cuda.empty_cache(); log("DONE")
