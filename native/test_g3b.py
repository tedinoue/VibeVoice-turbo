#!/usr/bin/env python
"""test_g3b.py: chunk G3 of TurboC-2 against its control, by its builder. The same jobs are rendered by the TurboC-1 binary
(--control: no guards) and by the new binary with --guards live; the finished wavs of both are then judged by the REFERENCE
guards in Python (vv_rollback.scan with each job's per-voice floor limits), which neither renderer ran.
  1  every guarded render ends normally and returns a report
  2  where the watcher never rolled back, the guarded wav is the control's wav byte for byte (silent guards change nothing)
  3  a guarded render repeats itself: the same job and seed twice gives the same wav (rollbacks included)
  measured, not judged: per job the rollbacks, what the engine's report leaves open, the reference scan's issues in the
  control take and in the guarded take, and the render time of each.
Every guarded render writes a session log (OUT/g3b/NAME_sSEED_session.*) for test_g3a's decision replay.
Run:  python native/test_g3b.py OUT --model-dir DIR --tokenizer-dir DIR --turboc NEW --control OLD --voices-dir DIR [--seeds 3] [--extra CASES.json]
      a case: {"name", "seed", "voices": [...], "text" | "script_file"}; script files are read by the binaries and never printed."""
import json, os, subprocess, sys, time, hashlib
OUT = os.path.abspath(sys.argv[1]); T6 = os.path.join(OUT, "t6"); G3 = os.path.join(OUT, "g3b"); os.makedirs(G3, exist_ok=True)
def opt(name, default=None): return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default
TB, CTL, MOD, TOK, VD, NS = opt("--turboc"), opt("--control"), opt("--model-dir"), opt("--tokenizer-dir"), os.path.abspath(opt("--voices-dir")), int(opt("--seeds", "3"))
CASES = [dict(c, seeds=[c["seed"] + i for i in range(NS)]) for c in json.load(open(os.path.join(T6, "cases.json")))["cases"]]
if opt("--extra"): CASES += [dict(c, seeds=c.get("seeds", [c["seed"]])) for c in json.load(open(opt("--extra")))["cases"]]
GUARDS = ("floor", "lowband", "deadair", "music", "lead", "speech", "click", "dropout", "endcliff")
def md5(p): return hashlib.md5(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None
def vpath(v): return v if os.path.isabs(v) else os.path.join(VD, v)

def run(binary, c, seed, tag, extra=()):
    if "script_file" in c: sp = c["script_file"]
    else: sp = os.path.join(G3, c["name"] + ".script.txt"); open(sp, "w", encoding="utf-8").write(c["text"])
    o = os.path.join(G3, f"{c['name']}_s{seed}_{tag}.wav")
    if os.path.exists(o): os.remove(o)
    cmd = [binary, "--model", MOD, "--tokenizer", TOK, "--script", sp, "--out", o, "--seed", str(seed), "--quiet", *extra]
    for v in c["voices"]: cmd += ["--voice", vpath(v)]
    t = time.time(); r = subprocess.run(cmd, capture_output=True, text=True); w = time.time() - t
    info = {}
    try: info = json.loads(r.stdout.strip().split("\n")[-1])
    except Exception: pass
    return {"rc": r.returncode, "wav": o, "md5": md5(o), "process_s": round(w, 2), "info": info, "err": r.stderr.strip()[-300:] if r.returncode not in (0, 3) else ""}

rows = []
for c in CASES:
    for seed in c["seeds"]:
        ses = os.path.join(G3, f"{c['name']}_s{seed}_session")
        ctl = run(CTL, c, seed, "control"); live = run(TB, c, seed, "live", ["--guards", "live", "--session", ses])
        again = run(TB, c, seed, "live2", ["--guards", "live"]) if c.get("repeat", True) else None
        g = live["info"].get("guard") or {}
        rows.append({"name": c["name"], "seed": seed, "voices": c["voices"], "control": ctl, "live": live, "again": again and {"md5": again["md5"], "rc": again["rc"]}, "session": ses})
        print(f"{c['name']:<8} seed {seed:<7} control {ctl['info'].get('audio_s')} s in {ctl['info'].get('total_s')} s | live {live['info'].get('audio_s')} s in {live['info'].get('total_s')} s, "
              f"rollbacks {live['info'].get('rollbacks')}, status {g.get('status')}, left {len(g.get('issues', []))}, gave up {bool(g.get('gave_up'))}"
              f"{'' if again is None else ', repeat ' + ('same' if again['md5'] == live['md5'] else 'DIFFERENT')}"
              f"{', wav = control' if live['md5'] == ctl['md5'] else ''}", flush=True)

# ---- the reference guards over every finished wav (CPU)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from vibevoice_turbo import vv_rollback as R
def kinds(issues):
    k = {}
    for i in issues: w = i["rule"].split()[0]; k[w] = k.get(w, 0) + 1
    return k
for r in rows:
    FL = R.floor_limits([vpath(v) for v in r["voices"]])
    for side in ("control", "live"):
        iss = R.scan(r[side]["wav"], guards=GUARDS, floor=FL) if r[side]["md5"] else None
        r[side]["scan"] = None if iss is None else {"issues": len(iss), "kinds": kinds(iss), "list": [[i["t0"], i["rule"][:70]] for i in iss][:40]}
    print(f"scan {r['name']:<8} seed {r['seed']:<7} control {r['control']['scan'] and r['control']['scan']['kinds']} | live {r['live']['scan'] and r['live']['scan']['kinds']}", flush=True)

checks = {}
def check(k, ok, d=""): checks[k] = bool(ok); print(f"{'PASS' if ok else 'FAIL'} {k}: {d}", flush=True)
ended = [r["live"]["rc"] in (0, 3) and r["live"]["md5"] and isinstance(r["live"]["info"].get("guard"), dict) for r in rows]
check("1 every guarded render ends normally with a report", rows and all(ended), f"{sum(ended)} of {len(rows)}")
quiet = [r for r in rows if r["live"]["info"].get("rollbacks") == 0]
check("2 no rollback -> the control's wav byte for byte", all(r["live"]["md5"] == r["control"]["md5"] for r in quiet), f"{sum(r['live']['md5'] == r['control']['md5'] for r in quiet)} of {len(quiet)} renders without a rollback")
rep = [r for r in rows if r["again"]]
check("3 a guarded render repeats itself", rep and all(r["again"]["md5"] == r["live"]["md5"] for r in rep), f"{sum(r['again']['md5'] == r['live']['md5'] for r in rep)} of {len(rep)}; {sum(1 for r in rep if r['live']['info'].get('rollbacks'))} of them with rollbacks")
tot = lambda side: sum(r[side]["scan"]["issues"] for r in rows if r[side].get("scan"))
S = {"renders": len(rows), "with_rollbacks": sum(1 for r in rows if r["live"]["info"].get("rollbacks")), "rollbacks": sum(r["live"]["info"].get("rollbacks") or 0 for r in rows),
     "gave_up": sum(bool((r["live"]["info"].get("guard") or {}).get("gave_up")) for r in rows), "unresolved": sum((r["live"]["info"].get("guard") or {}).get("status") == "unresolved" for r in rows),
     "scan_issues_control": tot("control"), "scan_issues_live": tot("live"),
     "takes_clean_by_scan_control": sum(1 for r in rows if r["control"].get("scan") and r["control"]["scan"]["issues"] == 0), "takes_clean_by_scan_live": sum(1 for r in rows if r["live"].get("scan") and r["live"]["scan"]["issues"] == 0),
     "audio_s_control": round(sum(r["control"]["info"].get("audio_s") or 0 for r in rows), 1), "audio_s_live": round(sum(r["live"]["info"].get("audio_s") or 0 for r in rows), 1),
     "loop_s_control": round(sum(r["control"]["info"].get("loop_s") or 0 for r in rows), 1), "loop_s_live": round(sum(r["live"]["info"].get("loop_s") or 0 for r in rows), 1)}
print("measured:", json.dumps(S))
json.dump({"checks": checks, "summary": S, "rows": rows}, open(os.path.join(G3, "g3b_result.json"), "w"), indent=1)
n = sum(checks.values()); print(f"test_g3b: {n} of {len(checks)}")
sys.exit(0 if n == len(checks) else 1)
