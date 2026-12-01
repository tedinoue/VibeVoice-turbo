#!/usr/bin/env python
"""test_voice_leadin.py: the lead guard's per-voice lead-in limit (vv_rollback.lead_limits). Deterministic mode, batch 1.
Setup as tests/test_voice_floor.py (and examples/serve.py): merged pass with the slab, Watch.SAVE_EVERY = 2, back = 0.5 s,
guards = DEFAULT_GUARDS without gap, sampling at temperature 0.8 / top-p 0.95, cfg 1.3, 7 diffusion steps, tail hold on, and the
per-voice floor limit on (serve.py's default) in every render. "Voice limit" = Watch(lead=lead_limits([voice], limit=--margin)), the margin mode at --margin dB (default 1,
the margin this test's cases were chosen for; the setting's own default, 8 dB, and "off" are tested by test_lead_setting.py); "fixed" =
Watch(lead=lead_limits([voice], limit="strict")), the fixed -50.
  U  unit (CPU)      lead_limits: the fixed -50 when off; the loudest lead-in level among a row's voices + margin; the clip
                     statistic equals what Watch._lead decides on the same audio (a Watch fed the clip from the counted pause
                     to past its word fires with its limit 0.01 dB under the clip's level, and not 0.01 dB over it).
  A  breathy voices  (--breathy, e.g. upstream's en-Maya_woman.wav, en-Alice_woman.wav) x --cases (text index:seed), each rendered
                     with the voice limit and with the fixed limit. Every dead-air fire ("dB before the first word") of the
                     fixed path at a level at or under the voice limit must be gone with the voice limit, and with the voice
                     limit no dead-air fire may be at or under it (each fire's level vs the limit is in result.json). For each
                     case where the fixed path retook an opening that the voice limit kept, both openings are saved for
                     listening (A_<key>_kept.wav: the opening the voice limit kept; A_<key>_retaken.wav: what the fixed limit
                     kept after its retakes), each the first max(3 s, first word + 2 s).
  B  clean voices    (--clean: voices whose clip has no breath-like pause sound) x texts x --clean-seeds: the limit stays at
                     the fixed one, and renders are bit-identical to the fixed path with identical guard events.
  C  artifact        a 150 ms noise burst --burst-db over the voice limit (default 6), in the dead air before the first word.
                     Live: heard by the guard only (the model never hears it), on each breathy voice's A case with the longest
                     dead air among those whose voice-limit render had no lead-in fire (so its first draw passed; the draw is
                     the same here: same seed, and the model does not hear the burst), ending 0.05 s before that opening's
                     rise, with its voice limit: the lead guard must fire, and its first fire must be at the burst's place. Offline: every A opening the voice limit kept, the
                     burst put in its dead air (ending 0.05 s before the word's rise), judged by Watch._lead at the voice
                     limit: must fire; plus the quietest burst that fires (levels relative to the limit).
  D  switch off      --baseline DIR, a checkout of the code before per-voice lead-in limits (with per-voice floor limits): a
                     child process renders the A cases with its Watch first; the fixed-limit renders here must equal them bit
                     for bit, with identical guard events.
  E  real effects    --effects DIR (optional): every wav in DIR is an opening (dead air, an effect, the first word). Each is
                     judged by Watch._lead at the fixed limit and at every raised voice limit (U's voices): how many the lead
                     guard catches under each. Reported, not required.
Run:  python tests/test_voice_leadin.py OUT --breathy MAYA.wav ALICE.wav --clean CARTER.wav [--baseline DIR] [--effects DIR] [--model PATH]
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse, glob, json, re, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common

# written for this repository (MIT): short lines whose first words open on breaths, sh / ch and other soft onsets
TEXTS = ["Speaker 1: She shut the shutters before the storm arrived, and the house went quiet.",
         "Speaker 1: Charles checked the chimney twice before dawn, then went back to bed.",
         "Speaker 1: The ferry left at seven, and the harbour lights faded behind it.",
         "Speaker 1: Well, I suppose we should start without them after all.",
         "Speaker 1: Shadows crept across the floor as the sun went down over the hills.",
         "Speaker 1: Hello again. It has been a long time since we last spoke.",
         "Speaker 1: Children were chasing each other through the square all afternoon.",
         "Speaker 1: Yes. That is exactly what I meant when I said it."]


def extra_args(ap):
    ap.add_argument("--breathy", nargs="+", required=True, help="voices whose clip breathes in its pauses")
    ap.add_argument("--clean", nargs="+", required=True, help="voices whose clip's pauses are dead air")
    ap.add_argument("--texts", nargs="+", default=TEXTS, help="single-speaker scripts")
    ap.add_argument("--cases", nargs="+", default=None, help="A: text:seed pairs per breathy voice, VOICE=t:s,t:s (default: every text x --seeds)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3], help="A: seeds when --cases is not given")
    ap.add_argument("--clean-seeds", type=int, nargs="+", default=[1, 2], help="B: seeds")
    ap.add_argument("--clean-texts", type=int, nargs="+", default=[0, 1, 2], help="B: text indices")
    ap.add_argument("--steps", type=int, default=7)
    ap.add_argument("--margin", type=float, default=1.0, help="the margin in dB the voice limit is built with (default 1: what the A cases were chosen for; the setting's default of 8 dB is tested by test_lead_setting.py)")
    ap.add_argument("--burst-db", type=float, default=6.0, help="C: burst RMS level over the voice limit, dB (default 6)")
    ap.add_argument("--baseline", default=None, help="D: root of a checkout without per-voice lead-in limits")
    ap.add_argument("--effects", default=None, help="E: a directory of opening wavs with a lead-in effect")
    ap.add_argument("--child", default=None, help=argparse.SUPPRESS)


args = common.parse_args(__doc__.splitlines()[0], voices=None, extra=extra_args)
OUT = args.out
SR = 24000; BACK = 0.5
def vname(v): return os.path.splitext(os.path.basename(v))[0]


def cases_A():
    """[(voice, text index, seed)] for A: --cases VOICE=t:s,t:s or every text x --seeds."""
    if args.cases:
        out = []
        for c in args.cases:
            vn, pairs = c.split("=", 1); v = [x for x in args.breathy if vname(x) == vn][0]
            out += [(v, int(t), int(s)) for t, s in (p.split(":") for p in pairs.split(","))]
        return out
    return [(v, ti, s) for v in args.breathy for ti in range(len(args.texts)) for s in args.seeds]


# ---- D, part 1: the baseline renders, in a child process that imports the baseline's vibevoice_turbo
if args.baseline and not args.child:
    t0 = time.time()
    cmd = [sys.executable, os.path.abspath(__file__), OUT, "--breathy", *args.breathy, "--clean", *args.clean, "--texts", *args.texts,
           "--seeds", *map(str, args.seeds), "--steps", str(args.steps), "--model", args.model, "--baseline", args.baseline,
           "--child", f"{OUT}/baseline_A.npz"] + (["--cases", *args.cases] if args.cases else [])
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


if args.child:   # D: the baseline's Watch (it has no lead argument; per-voice floor limits as here)
    proc, model, MERGED, GUARDED = load()
    log("baseline child:", vv_rollback.__file__, "has lead_limits:", hasattr(vv_rollback, "lead_limits"))
    if hasattr(vv_rollback, "lead_limits"): sys.exit("--baseline must be code WITHOUT per-voice lead-in limits")
    D = {}; meta = {}
    for v, ti, s in cases_A():
        w = vv_rollback.Watch(mode="live", seed=s, back=BACK, guards=GUARDS, floor=vv_rollback.floor_limits([v]), log=lambda m: None)
        x, cap = gen(args.texts[ti], v, s, w); key = f"{vname(v)}_t{ti}_{s}"
        D[key] = x; meta[key] = {"events": ev(w), "report": w.report(), "cap": cap}
        log("baseline", key, round(len(x) / SR, 2), "s,", len(w.events), "events")
    np.savez(args.child, **D); json.dump(meta, open(args.child + ".json", "w"), indent=1, default=str)
    torch.cuda.empty_cache(); sys.exit(0)

W = vv_rollback.Watch
R = {"model": args.model, "guards": GUARDS, "decoding": SAMP, "steps": args.steps, "back": BACK, "margin_db": args.margin,
     "fixed_db": vv_rollback.LEAD_FIXED, "sound_min_s": vv_rollback.LEAD_SOUND_MIN, "texts": args.texts, "U": {}, "A": [], "B": [], "C": {}, "D": {}, "E": {}}
def dump(): json.dump(R, open(f"{OUT}/result.json", "w"), indent=1, default=str)
checks, detail = {}, {}
def check(k, ok, d):
    checks[k] = ok; detail[k] = d; print(f"{'NOT RUN' if ok is None else 'PASS' if ok else 'FAIL'} {k}: {d}", flush=True)


def frames(x):
    h = SR // 100; n = len(x) // h
    return 20 * np.log10(np.sqrt((np.asarray(x[: n * h], np.float64).reshape(n, h) ** 2).mean(1)) + 1e-9)


def lead_rule(x, limit):
    """Watch._lead (live) on an opening x at a given dead-air limit: the rule string, '' for a clean opening, None if undecided."""
    w = W(mode="live", log=lambda m: None, guards=("lead",), lead={"applied": "test", "limit_db": limit, "fixed_db": vv_rollback.LEAD_FIXED,
                                                                  "margin_db": None, "voices": []})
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
def dead_air_fires(w): return [e for e in w.events if DEAD.match(e[1])]
def lead_fires(w): return [e for e in w.events if e[1].startswith("lead-in")]

# ---- U: unit checks (CPU) ----------------------------------------------------------------------------------------------------------
allv = args.breathy + args.clean; m = args.margin
VL = {vname(v): vv_rollback.voice_lead(v) for v in allv}
LL = {vname(v): vv_rollback.lead_limits([v], limit=m) for v in allv}
R["U"]["clip_lead"] = VL; R["U"]["limits"] = {k: f["limit_db"] for k, f in LL.items()}
off = vv_rollback.lead_limits(allv, limit="strict"); multi = vv_rollback.lead_limits(allv, limit=m)
lim = lambda vs: max([vv_rollback.LEAD_FIXED] + [round(VL[vname(v)]["lead"] + m, 2) for v in vs if VL[vname(v)]["lead"] is not None])
check("U_off_is_fixed", off["limit_db"] == vv_rollback.LEAD_FIXED and off["applied"] == "fixed", f"off -> {off['limit_db']}")
check("U_multi_speaker_loudest", multi["limit_db"] == lim(allv), f"{[vname(v) for v in allv]} -> {multi['limit_db']}, expected {lim(allv)}")
check("U_per_voice_rule", all(LL[vname(v)]["limit_db"] == lim([v]) for v in allv),
      "; ".join(f"{k} lead-in level {VL[k]['lead']} -> limit {LL[k]['limit_db']}" for k in VL))
same = {}
for v in args.breathy:
    c = VL[vname(v)]
    if c["lead"] is None: continue
    t, ln, lv = max(c["sounds"], key=lambda s: s[2])
    x0 = vv_rollback._load_voice(v); db = frames(x0); i = int(round(t * 100))
    b = i
    while b > 0 and db[b - 1] <= W.LEAD_AIR: b -= 1                   # back to the start of the quiet before the counted sound
    seg = x0[b * (SR // 100): (i + 300) * (SR // 100)]                 # from there to 3 s on: past the next word
    lo, hi = lead_rule(seg, c["lead"] - 0.01), lead_rule(seg, c["lead"] + 0.01)
    same[vname(v)] = {"sound_t": t, "level": lv, "rule_at_level_minus": lo, "rule_at_level_plus": hi}
R["U"]["same_statistic"] = same
check("U_same_statistic", bool(same) and all(bool(s["rule_at_level_minus"]) and s["rule_at_level_plus"] == "" for s in same.values()),
      "; ".join(f"{k}: sound at {s['sound_t']}s {s['level']} dB; Watch._lead at level-0.01: {s['rule_at_level_minus']!r}, at +0.01: {s['rule_at_level_plus']!r}"
                for k, s in same.items()))
dump()

# ---- E: real effects (CPU) -----------------------------------------------------------------------------------------------------------
if args.effects:
    raised = sorted({(k, f["limit_db"]) for k, f in LL.items() if f["applied"] == "voice"}, key=lambda kv: kv[1])
    eff = {}
    for p in sorted(glob.glob(os.path.join(args.effects, "*.wav"))):
        x, sr = sf.read(p, dtype="float32", always_2d=True); x = x.mean(1); assert sr == SR, (p, sr)
        eff[os.path.basename(p)] = {"fixed": lead_rule(x, vv_rollback.LEAD_FIXED), **{k: lead_rule(x, L) for k, L in raised}, "opening": opening(x)}
    caught = {"fixed": sum(bool(e["fixed"]) for e in eff.values()), **{k: sum(bool(e[k]) for e in eff.values()) for k, _ in raised}}
    R["E"] = {"limits": dict(raised), "caught": caught, "effects": eff, "n": len(eff)}; dump()
    print(f"INFO E_real_effects: {len(eff)} openings; caught by the lead guard: fixed -50: {caught['fixed']}; "
          + "; ".join(f"{k} ({L:g}): {caught[k]}" for k, L in raised), flush=True)

proc, model, MERGED, GUARDED = load()
log("loaded", {"guards": GUARDS, "margin": m, "limits": R["U"]["limits"]})


def render(v, ti, s, on, cls=vv_rollback.Watch):
    w = cls(mode="live", seed=s, back=BACK, guards=GUARDS, floor=vv_rollback.floor_limits([v]), lead=vv_rollback.lead_limits([v], limit=args.margin if on else "strict"), log=lambda m: None)
    t0 = time.time(); x, cap = gen(args.texts[ti], v, s, w)
    return x, w, cap, round(time.time() - t0, 1)


def cut(x):
    o = opening(x); n = int(max(3.0, o["word_s"] + 2.0) * SR); return x[:n]


# ---- A: breathy voices ----------------------------------------------------------------------------------------------------------------
FIXED, KEPT, VOICE_X = {}, {}, {}
for v, ti, s in cases_A():
    key = f"{vname(v)}_t{ti}_{s}"
    xo, wo, capo, wallo = render(v, ti, s, True)
    xf, wf, capf, wallf = render(v, ti, s, False)
    FIXED[key] = xf; VOICE_X[key] = xo; L = wo.lead["limit_db"]
    fo = [[e[0], int(DEAD.match(e[1]).group(1)), e[1]] for e in dead_air_fires(wo)]
    ff = [[e[0], int(DEAD.match(e[1]).group(1)), e[1]] for e in dead_air_fires(wf)]
    kept = bool(ff) and not fo and ff[0][1] <= L
    if kept:   # the fixed limit retook an opening the voice limit kept: both, for listening
        wav(cut(xo), f"{OUT}/A_{key}_kept.wav"); wav(cut(xf), f"{OUT}/A_{key}_retaken.wav"); KEPT[key] = (v, xo)
    c = {"key": key, "voice": vname(v), "text": ti, "seed": s, "clip_lead": VL[vname(v)]["lead"], "limit_voice": L, "limit_fixed": wf.lead["limit_db"],
         "dead_air_fires_voice": fo, "dead_air_fires_fixed": ff, "lead_fires": [len(lead_fires(wo)), len(lead_fires(wf))],
         "opening_voice": opening(xo), "opening_fixed": opening(xf), "kept_for_listening": kept,
         "events_voice": ev(wo), "events_fixed": ev(wf), "report_voice": wo.report(), "report_fixed": wf.report(),
         "audio_s": [round(len(xo) / SR, 2), round(len(xf) / SR, 2)], "wall_s": [wallo, wallf], "step_cap": [capo, capf]}
    R["A"].append(c); dump()
    log("A", key, {k: c[k] for k in ("limit_voice", "dead_air_fires_voice", "dead_air_fires_fixed", "lead_fires", "kept_for_listening", "wall_s")})

A = R["A"]
gone = [(c["key"], f) for c in A for f in c["dead_air_fires_fixed"] if f[1] <= c["limit_voice"]]
still = [(c["key"], f) for c in A for f in c["dead_air_fires_voice"] if f[1] <= c["limit_voice"]]
check("A_no_fire_at_own_level", not still and bool(gone),
      f"dead-air fires at or under the voice limit: fixed path {len(gone)} in {len({k for k, _ in gone})} renders, voice path {len(still)}; "
      f"all dead-air fires: fixed {sum(len(c['dead_air_fires_fixed']) for c in A)}, voice {sum(len(c['dead_air_fires_voice']) for c in A)} "
      f"(levels/limits: " + "; ".join(f"{c['key']} limit {c['limit_voice']} fixed {[f[1] for f in c['dead_air_fires_fixed']]} voice {[f[1] for f in c['dead_air_fires_voice']]}"
                                       for c in A if c["dead_air_fires_fixed"] or c["dead_air_fires_voice"]) + ")")
detail["A_listening"] = f"{len(KEPT)} cases saved for listening: {sorted(KEPT)}"
print("INFO A_listening:", detail["A_listening"], flush=True)

# ---- B: clean voices ------------------------------------------------------------------------------------------------------------------
for v in args.clean:
    for ti in args.clean_texts:
        for s in args.clean_seeds:
            key = f"{vname(v)}_t{ti}_{s}"
            xo, wo, _, _ = render(v, ti, s, True)
            xf, wf, _, _ = render(v, ti, s, False)
            c = {"key": key, "voice": vname(v), "clip_lead": VL[vname(v)]["lead"], "limit_voice": wo.lead["limit_db"], "applied": wo.lead["applied"],
                 "identical": bool(len(xo) == len(xf) and np.array_equal(xo, xf)), "same_events": ev(wo) == ev(wf),
                 "lead_fires": [len(lead_fires(wo)), len(lead_fires(wf))], "events_voice": ev(wo), "audio_s": round(len(xo) / SR, 2)}
            R["B"].append(c); dump()
            log("B", key, {k: c[k] for k in ("limit_voice", "applied", "identical", "same_events", "lead_fires")})
B = R["B"]
check("B_clean_voices_fixed_and_identical", all(c["applied"] == "fixed" and c["identical"] and c["same_events"] for c in B) if B else None,
      f"{sum(c['applied'] == 'fixed' for c in B)}/{len(B)} renders keep the fixed limit; {sum(c['identical'] and c['same_events'] for c in B)}/{len(B)} "
      f"bit-identical to the fixed path with the same events (lead-in fires {[c['lead_fires'][0] for c in B]})")


# ---- C: an artifact in the dead air -----------------------------------------------------------------------------------------------
def burst(n, db, seed=11):
    g = np.random.default_rng(seed); y = g.standard_normal(n); f = min(n // 4, int(0.01 * SR))
    y[:f] *= np.linspace(0, 1, f); y[-f:] *= np.linspace(1, 0, f)
    return (y * 10 ** (db / 20) / np.sqrt(np.mean(y ** 2))).astype(np.float32)


BN = int(0.15 * SR)
class Burst(vv_rollback.Watch):
    """A Watch that hears a 150 ms noise burst at BURST_AT (position-indexed: a retake hears it again at the same place)."""
    BURST_DB = -40.0; BURST_AT = 0
    def _append(self, x):
        a = self._n; b = a + len(x); s0 = self.BURST_AT; s1 = s0 + BN
        if b > s0 and a < s1:
            x = x.copy(); i, j = max(a, s0), min(b, s1); x[i - a: j - a] += burst(BN, self.BURST_DB)[i - s0: j - s0]
        super()._append(x)


live = {}
for v in args.breathy:
    # only a case whose voice-limit render had no lead-in fire (its first draw passed), so a fire here is the burst's
    cs = [c for c in A if c["voice"] == vname(v) and c["lead_fires"][0] == 0]
    if not cs: live[vname(v)] = {"skipped": "no A case whose first draw passed at the voice limit", "lead_fires": None}; continue
    c = max(cs, key=lambda c: c["opening_voice"]["rise_s"]); ti, s = c["text"], c["seed"]
    at = c["opening_voice"]["rise_s"] - 0.05 - BN / SR
    if at < W.LEAD_MIN: live[f"{vname(v)}_t{ti}_{s}"] = {"skipped": f"dead air {c['opening_voice']['rise_s']}s too short", "lead_fires": None}; continue
    Lv = vv_rollback.lead_limits([v], limit=args.margin)["limit_db"]; Burst.BURST_DB = Lv + args.burst_db; Burst.BURST_AT = int(at * SR)
    x, w, cap, wall = render(v, ti, s, True, cls=Burst)
    lf = lead_fires(w)
    live[f"{vname(v)}_t{ti}_{s}"] = {"limit": Lv, "burst_rms_db": Burst.BURST_DB, "burst_at_s": round(at, 3), "lead_fires": len(lf),
                                     "first_lead_event": lf[0] if lf else None, "status": w.report()["status"], "wall_s": wall}
    log("C live", vname(v), live[f"{vname(v)}_t{ti}_{s}"])
R["C"]["live"] = live; dump()
def at_burst(c):   # the first fire's 'before the first word at T' is after the burst, and the burst sits in that dead air
    e = c.get("first_lead_event"); m = re.search(r"at ([0-9.]+)s", e[1]) if e else None
    return bool(m) and float(m.group(1)) >= c["burst_at_s"] + BN / SR
for c in live.values():
    if "skipped" not in c: c["fire_at_burst"] = at_burst(c)
dump()
check("C_live_burst_fires", bool(live) and all(c["lead_fires"] and c.get("fire_at_burst") for c in live.values()),
      "; ".join(f"{k}: {c['skipped']}" if "skipped" in c else f"{k}: limit {c['limit']}, burst {c['burst_rms_db']:g} dB RMS at {c['burst_at_s']}s, "
                f"{c['lead_fires']} lead-in fires, first {c['first_lead_event']}, after the burst: {c.get('fire_at_burst')}" for k, c in live.items()))

offl = {}
for c in A:   # every A opening the voice limit kept (all of them: the guard passed each final take's opening)
    xo = VOICE_X[c["key"]]; o = opening(xo); Lv = c["limit_voice"]; a = int(o["rise_s"] * SR)
    if a < BN + int(0.05 * SR) + int(W.LEAD_MIN * SR): offl[c["key"]] = {"skipped": f"dead air {o['rise_s']}s too short for the burst"}; continue
    at = a - int(0.05 * SR) - BN
    def put(rel):
        y = xo.copy(); y[at: at + BN] += burst(BN, Lv + rel); return y
    rels = [-12, -9, -6, -4, -2, 0, 2, 4, 6]
    fires = {r: bool(lead_rule(put(r), Lv)) for r in rels}
    offl[c["key"]] = {"limit": Lv, "rise_s": o["rise_s"], "burst_at_s": round(at / SR, 3), "fires_at_burst_db": fires[args.burst_db] if args.burst_db in fires else bool(lead_rule(put(args.burst_db), Lv)),
                      "no_burst": lead_rule(xo, Lv), "quietest_burst_that_fires_rel_db": min([r for r in rels if fires[r]], default=None)}
    log("C offline", c["key"], offl[c["key"]])
R["C"]["offline"] = offl; dump()
ok = [o for o in offl.values() if "skipped" not in o]
check("C_offline_burst_fires", bool(ok) and all(o["fires_at_burst_db"] for o in ok),
      f"{sum(o['fires_at_burst_db'] for o in ok)}/{len(ok)} kept openings fire with a burst {args.burst_db:g} dB over their voice limit "
      f"(quietest that fires, relative to the limit: {[o['quietest_burst_that_fires_rel_db'] for o in ok]}; {len(offl) - len(ok)} skipped)")

# ---- D: switch off == the code before per-voice lead-in limits ---------------------------------------------------------------------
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
