#!/usr/bin/env python
"""test_g4.py: chunk G4 of TurboC-2 (heal, in place), on the engine, by its builder.
Part A, the forced heal (the reference's `split` switch): --guards replay --force-heal makes the forced rollback a heal with the
random stream kept: the watcher is replaced, the steps are renumbered, every snapshot is dropped. The wav must be the
control's (the TurboC-1 binary, no guards) byte for byte.
  A1 every forced heal = the control's wav, with exactly one heal in the result and in the session log
  A2 a speech_start, a tail-hold step and the take's start each lie inside some healed span
  A3 the test can fail: the same forced heal with one piece of state left out of its restore gives another wav
Part B, live. The same jobs with --guards live, heal off and on (per-voice limits, as production), and a second set with the
fixed floor limits (--fixed-floor: voices with a floor of their own then keep the floor guard firing, which is how a take
runs out of retries).
  B1 the new binary with heal off = the G3 binary's wav for the same job (--g3-dir: test_g3b's takes), where there is one
  B2 heal on and no heal needed = the heal-off wav byte for byte
  B3 a healed render repeats itself (same job and seed twice = the same wav)
  B4 every heal-on render ends normally with a report; a healed one carries join_s and the first watcher's report
  measured, not judged: heals and where they joined, what each report leaves open, the REFERENCE guards (vv_rollback.scan,
  Python) over the heal-off and heal-on takes, render time.
Every heal-on render writes a session log (OUT/g4/*_session.*) for test_g3a's decision replay.
Run:  python native/test_g4.py OUT --model-dir DIR --tokenizer-dir DIR --turboc NEW --control OLD --voices-dir DIR [--g3-dir DIR] [--seeds 3] [--extra CASES.json]
      a case: {"name", "seed", "voices": [...], "text" | "script_file"}; script files are read by the binaries and never printed."""
import json, os, subprocess, sys, time, hashlib
OUT = os.path.abspath(sys.argv[1]); T6 = os.path.join(OUT, "t6"); G4 = os.path.join(OUT, "g4"); os.makedirs(G4, exist_ok=True)
def opt(name, default=None): return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default
TB, CTL, MOD, TOK, VD, NS, G3 = opt("--turboc"), opt("--control"), opt("--model-dir"), opt("--tokenizer-dir"), os.path.abspath(opt("--voices-dir")), int(opt("--seeds", "3")), opt("--g3-dir")
BASE = json.load(open(os.path.join(T6, "cases.json")))["cases"]
CASES = [dict(c, seeds=[c["seed"] + i for i in range(NS)]) for c in BASE]
if opt("--extra"): CASES += [dict(c, seeds=c.get("seeds", [c["seed"]])) for c in json.load(open(opt("--extra")))["cases"]]
GUARDS = ("floor", "lowband", "deadair", "music", "lead", "speech", "click", "dropout", "endcliff")
START = 151652
checks = {}; RES = {}
def check(k, ok, d=""): checks[k] = bool(ok); print(f"{'PASS' if ok else 'FAIL'} {k}: {d}", flush=True)
def md5(p): return hashlib.md5(open(p, "rb").read()).hexdigest() if p and os.path.exists(p) else None
def vpath(v): return v if os.path.isabs(v) else os.path.join(VD, v)

def run(binary, c, seed, tag, extra=()):
    if "script_file" in c: sp = c["script_file"]
    else: sp = os.path.join(G4, c["name"] + ".script.txt"); open(sp, "w", encoding="utf-8").write(c["text"])
    o = os.path.join(G4, f"{c['name']}_s{seed}_{tag}.wav")
    if os.path.exists(o): os.remove(o)
    cmd = [binary, "--model", MOD, "--tokenizer", TOK, "--script", sp, "--out", o, "--seed", str(seed), "--quiet", *extra]
    for v in c["voices"]: cmd += ["--voice", vpath(v)]
    t = time.time(); r = subprocess.run(cmd, capture_output=True, text=True); w = time.time() - t
    info = {}
    try: info = json.loads(r.stdout.strip().split("\n")[-1])
    except Exception: pass
    return {"rc": r.returncode, "wav": o, "md5": md5(o), "process_s": round(w, 2), "info": info, "err": r.stderr.strip()[-300:] if r.returncode not in (0, 3) else ""}

def heals(session):
    """[(step of the heal command, snapshot step, stream kept, kept samples, net steps)] from a session log"""
    out = []; L = [l.split() for l in open(session + ".txt")] if os.path.exists(session + ".txt") else []
    for i, p in enumerate(L):
        if p and p[0] == "T" and p[2] == "4":
            j = L[i + 1] if i + 1 < len(L) else []
            out.append((int(p[1]), int(p[3]), int(p[4]), int(j[1]) if j and j[0] == "J" else None, int(j[2]) if j and j[0] == "J" else None))
    return out

# ---------------- Part A: the forced heal, stream kept
A = []; D = []; spans = {"restart": 0, "tail": 0, "start": 0}; RES["forced"] = {}
for c in BASE:
    n = c["name"]; seed = c["seed"]
    ctl = run(CTL, c, seed, "control"); dump = os.path.join(G4, n + "_dump"); off = run(TB, c, seed, "off", ["--dump", dump])
    steps = [l.split() for l in open(os.path.join(dump, "steps.txt"))]; toks = [int(p[1]) for p in steps]; held = [int(p[3]) for p in steps]; N = len(toks)
    plan = []
    if N > 24: plan.append(("mid", N // 2, 12))
    st = [i for i, t in enumerate(toks) if t == START and i > 8 and i + 6 < N]
    if st: plan.append(("restart", st[0] + 5, 14))
    if len(st) > 1: plan.append(("restart2", st[-1] + 3, 30))
    th = [i for i, h in enumerate(held) if h and i > 8 and i + 5 < N]
    if th: plan.append(("tail", th[0] + 4, 12))
    if N > 34: plan.append(("start", 30, 100000))
    if N > 40: plan.append(("late", N - 4, 20))
    RES["forced"][n] = {"steps": N, "control": ctl["md5"], "off_same": off["md5"] == ctl["md5"], "replays": []}
    print(f"{n}: {N} steps, control {ctl['md5']}, guards off {'same' if off['md5'] == ctl['md5'] else 'DIFFERENT'}", flush=True)
    for tag, at, back in plan:
        ses = os.path.join(G4, f"{n}_forced_{tag}_session")
        r = run(TB, c, seed, "forced_" + tag, ["--guards", "replay", "--force-at", str(at), "--force-back", str(back), "--force-heal", "--session", ses])
        hs = heals(ses); g = r["info"].get("guard") or {}
        same = r["md5"] is not None and r["md5"] == ctl["md5"]
        one = len(hs) == 1 and hs[0][2] == 1 and r["info"].get("healed") is True and "join_s" in g and isinstance(g.get("batch"), dict)
        inside = {"restart": any(hs and hs[0][1] <= i < hs[0][0] for i, t in enumerate(toks) if t == START), "tail": any(hs and hs[0][1] <= i < hs[0][0] for i, h in enumerate(held) if h),
                  "start": bool(hs and hs[0][1] == 0 and hs[0][3] == 0)}
        for k, v in inside.items(): spans[k] += bool(v and same and one)
        A.append(same and one); row = {"tag": tag, "force_at": at, "force_back": back, "heal": hs, "same": same, "one_heal": one, "inside": inside, "join_s": g.get("join_s"), "rc": r["rc"], "err": r["err"]}
        print(f"  forced heal {tag:<9} at {at:4d} back {back:6d}: {hs} join {g.get('join_s')} s {'same wav' if same else 'DIFFERENT WAV'}{'' if one else ' (NOT exactly one kept-stream heal with a merged report)'} {inside}", flush=True)
        for brk in (("negseg",) if tag in ("restart", "restart2") and inside["restart"] else ()) + (("conv", "rng") if tag == "mid" else ()):
            b = run(TB, c, seed, f"break_{brk}_{tag}", ["--guards", "replay", "--force-at", str(at), "--force-back", str(back), "--force-heal", "--test-break", brk])
            D.append((brk, b["md5"] is not None and b["md5"] != ctl["md5"])); row["break_" + brk] = D[-1][1]
            print(f"    left out of the heal's restore: {brk:<7} -> {'differs (as it must)' if D[-1][1] else 'SAME WAV: the test cannot see this state'}", flush=True)
        RES["forced"][n]["replays"].append(row)
check("A1 every forced heal with the stream kept = the control's wav, exactly one heal", A and all(A), f"{sum(A)} of {len(A)} forced heals")
check("A2 a speech_start, a tail-hold step and the take's start inside healed spans", all(v > 0 for v in spans.values()), json.dumps(spans))
kinds = sorted({k for k, _ in D})
check("A3 each piece of state left out of the heal's restore changes the wav", D and all(v for _, v in D) and kinds == ["conv", "negseg", "rng"], f"{sum(v for _, v in D)} of {len(D)} ({kinds})")

# ---------------- Part B: live, heal off and on
rows = []
for setname, extra in (("voice", []), ("fixed", ["--fixed-floor"])):
    for c in CASES:
        for seed in (c["seeds"] if setname == "voice" else c["seeds"][:1]):
            if setname == "fixed" and c.get("long"): continue
            tag = "" if setname == "voice" else "fx_"; ses = os.path.join(G4, f"{c['name']}_s{seed}_{tag}heal_session")
            off = run(TB, c, seed, tag + "live", ["--guards", "live", *extra]); on = run(TB, c, seed, tag + "heal", ["--guards", "live", "--heal", "--session", ses, *extra])
            healed = on["info"].get("healed") is True
            again = run(TB, c, seed, tag + "heal2", ["--guards", "live", "--heal", *extra]) if healed else None
            g3 = md5(os.path.join(G3, f"{c['name']}_s{seed}_live.wav")) if G3 and setname == "voice" else None
            g0 = off["info"].get("guard") or {}; g1 = on["info"].get("guard") or {}
            rows.append({"set": setname, "name": c["name"], "seed": seed, "voices": c["voices"], "off": off, "on": on, "healed": healed, "again": again and {"md5": again["md5"], "rc": again["rc"]}, "g3_md5": g3, "session": ses,
                         "heal": heals(ses)})
            print(f"{setname:<5} {c['name']:<8} seed {seed:<7} off: {off['info'].get('audio_s')} s in {off['info'].get('total_s')} s, rollbacks {off['info'].get('rollbacks')}, {g0.get('status')}, left {len(g0.get('issues', []))}, gave up {bool(g0.get('gave_up'))}"
                  f" | heal on: {on['info'].get('audio_s')} s in {on['info'].get('total_s')} s, rollbacks {on['info'].get('rollbacks')}, {g1.get('status')}, left {len(g1.get('issues', []))}"
                  + (f", HEALED from {g1.get('join_s')} s ({(g1.get('batch') or {}).get('gave_up')}), repeat {'same' if again['md5'] == on['md5'] else 'DIFFERENT'}" if healed else (", wav = heal off" if on["md5"] == off["md5"] else ", NO HEAL BUT ANOTHER WAV"))
                  + ("" if g3 is None else (", off = G3 binary" if g3 == off["md5"] else ", off DIFFERS FROM THE G3 BINARY")), flush=True)

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from vibevoice_turbo import vv_rollback as R
def kinds_of(issues):
    k = {}
    for i in issues: w = i["rule"].split()[0]; k[w] = k.get(w, 0) + 1
    return k
for r in rows:
    FL = R.floor_limits([vpath(v) for v in r["voices"]], on=r["set"] == "voice")
    for side in ("off", "on"):
        iss = R.scan(r[side]["wav"], guards=GUARDS, floor=FL) if r[side]["md5"] else None
        r[side]["scan"] = None if iss is None else {"issues": len(iss), "kinds": kinds_of(iss), "list": [[i["t0"], i["rule"][:70]] for i in iss][:40]}
    if r["healed"]: print(f"scan {r['set']:<5} {r['name']:<8} seed {r['seed']:<7} heal off {r['off']['scan'] and r['off']['scan']['kinds']} | heal on {r['on']['scan'] and r['on']['scan']['kinds']}", flush=True)

g3rows = [r for r in rows if r["g3_md5"]]
check("B1 heal off = the G3 binary's wav", g3rows and all(r["off"]["md5"] == r["g3_md5"] for r in g3rows), f"{sum(r['off']['md5'] == r['g3_md5'] for r in g3rows)} of {len(g3rows)} jobs with a G3 take")
noheal = [r for r in rows if not r["healed"]]
check("B2 heal on and no heal needed = the heal-off wav", noheal and all(r["on"]["md5"] is not None and r["on"]["md5"] == r["off"]["md5"] for r in noheal), f"{sum(r['on']['md5'] == r['off']['md5'] for r in noheal)} of {len(noheal)}")
hl = [r for r in rows if r["healed"]]
check("B3 a healed render repeats itself", hl and all(r["again"] and r["again"]["md5"] == r["on"]["md5"] for r in hl), f"{sum(bool(r['again']) and r['again']['md5'] == r['on']['md5'] for r in hl)} of {len(hl)} healed renders")
okrep = [r["on"]["rc"] in (0, 3) and r["on"]["md5"] and isinstance(r["on"]["info"].get("guard"), dict) and (not r["healed"] or ("join_s" in r["on"]["info"]["guard"] and isinstance(r["on"]["info"]["guard"].get("batch"), dict) and len(r["heal"]) == 1)) for r in rows]
check("B4 every heal-on render ends normally with a report (a healed one: join_s, the first report, one heal in its log)", rows and all(okrep), f"{sum(bool(x) for x in okrep)} of {len(rows)}")
def summ(sel):
    tot = lambda side: sum(r[side]["scan"]["issues"] for r in sel if r[side].get("scan"))
    left = lambda side: sum(len((r[side]["info"].get("guard") or {}).get("issues", [])) for r in sel)
    return {"renders": len(sel), "healed": sum(r["healed"] for r in sel), "heal_from_0.0": sum(1 for r in sel if r["healed"] and r["heal"] and r["heal"][0][3] == 0),
            "gave_up_heal_off": sum(bool((r["off"]["info"].get("guard") or {}).get("gave_up")) for r in sel), "gave_up_after_heal": sum(bool((r["on"]["info"].get("guard") or {}).get("gave_up")) for r in sel if r["healed"]),
            "left_by_report_off": left("off"), "left_by_report_on": left("on"), "scan_issues_off": tot("off"), "scan_issues_on": tot("on"),
            "clean_by_scan_off": sum(1 for r in sel if r["off"].get("scan") and r["off"]["scan"]["issues"] == 0), "clean_by_scan_on": sum(1 for r in sel if r["on"].get("scan") and r["on"]["scan"]["issues"] == 0),
            "audio_s_off": round(sum(r["off"]["info"].get("audio_s") or 0 for r in sel), 1), "audio_s_on": round(sum(r["on"]["info"].get("audio_s") or 0 for r in sel), 1),
            "loop_s_off": round(sum(r["off"]["info"].get("loop_s") or 0 for r in sel), 1), "loop_s_on": round(sum(r["on"]["info"].get("loop_s") or 0 for r in sel), 1)}
S = {"voice_limits": summ([r for r in rows if r["set"] == "voice"]), "fixed_floor": summ([r for r in rows if r["set"] == "fixed"]), "healed_only": summ(hl)}
print("measured:", json.dumps(S))
RES.update(checks=checks, summary=S, rows=rows)
json.dump(RES, open(os.path.join(G4, "g4_result.json"), "w"), indent=1)
n = sum(checks.values()); print(f"test_g4: {n} of {len(checks)}")
sys.exit(0 if n == len(checks) else 1)
