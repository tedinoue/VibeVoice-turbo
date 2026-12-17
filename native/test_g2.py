#!/usr/bin/env python
"""test_g2.py: chunk G2 of TurboC-2, by its builder: snapshot and restore of the loop state in turboc, checked the way the
reference checks its own (vv_rollback's replay mode): a FORCED rollback with the random stream restored must give the wav the
render gives without it, byte for byte. The control is the TurboC-1 binary (--control, built from 13c6cc8).
  A  the new binary with the guards off = the control's wav (the refactor changed nothing)
  B  --guards dry (watcher fed, snapshots taken, nothing rolled back) = the control's wav
  C  --guards replay, several forced rollbacks per script = the control's wav, each with exactly one rollback: mid-take; with a
     speech_start (the negative cache's restart) inside the redone span; with a tail-hold step inside it; back to the start
     snapshot (voice noise and prompt read again); near the take's end
  D  the test can fail: with one piece of state left out of the restore (--test-break), the wav must DIFFER
  E  cost: ms per step with the guards off and in dry mode
Run:  python native/test_g2.py OUT --model-dir DIR --tokenizer-dir DIR --turboc NEW --control OLD --voices-dir DIR
      (OUT/t6/cases.json from test_t6's ref step must exist; needs the GPU free)"""
import json, os, subprocess, sys, time, hashlib
OUT = os.path.abspath(sys.argv[1]); T6 = os.path.join(OUT, "t6"); G2 = os.path.join(OUT, "g2"); os.makedirs(G2, exist_ok=True)
def opt(name, default=None): return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default
TB, CTL, MOD, TOK, VD = opt("--turboc"), opt("--control"), opt("--model-dir"), opt("--tokenizer-dir"), os.path.abspath(opt("--voices-dir"))
CASES = json.load(open(os.path.join(T6, "cases.json")))["cases"]
if opt("--extra"): CASES += json.load(open(opt("--extra")))["cases"]
START, END, FRAME, EOS = 151652, 151653, 151654, 151643
checks = {}; R = {"cases": {}}
def check(k, ok, d=""): checks[k] = bool(ok); print(f"{'PASS' if ok else 'FAIL'} {k}: {d}", flush=True)
def md5(p): return hashlib.md5(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None

def run(binary, c, tag, extra=()):
    sp = os.path.join(G2, c["name"] + ".script.txt"); open(sp, "w", encoding="utf-8").write(c["text"]); o = os.path.join(G2, f"{c['name']}_{tag}.wav")
    if os.path.exists(o): os.remove(o)
    cmd = [binary, "--model", MOD, "--tokenizer", TOK, "--script", sp, "--out", o, "--seed", str(c["seed"]), "--quiet", *extra]
    for v in c["voices"]: cmd += ["--voice", os.path.join(VD, v)]
    t = time.time(); r = subprocess.run(cmd, capture_output=True, text=True); w = time.time() - t
    info = {}
    try: info = json.loads(r.stdout.strip().split("\n")[-1])
    except Exception: pass
    return {"rc": r.returncode, "md5": md5(o), "s": round(w, 2), "info": info, "err": r.stderr.strip()[-300:] if r.returncode not in (0, 3) else ""}

def restores(session):
    """[(raw step, snapshot step, kept stream)] from a session log"""
    out = []
    for l in open(session + ".txt"):
        p = l.split()
        if p[0] == "T" and p[2] == "2": out.append((int(p[1]), int(p[3]), int(p[4])))
    return out

A = []; B = []; C = []; D = []; E = []; spans = {"restart": 0, "tail": 0, "start": 0}
for c in CASES:
    n = c["name"]; rc = R["cases"][n] = {}
    ctl = run(CTL, c, "control"); off = run(TB, c, "off", ["--dump", os.path.join(G2, n + "_dump")]); dry = run(TB, c, "dry", ["--guards", "dry"])
    rc.update(control=ctl, off=off, dry=dry)
    A.append(ctl["md5"] is not None and off["md5"] == ctl["md5"]); B.append(dry["md5"] == ctl["md5"] and dry["info"].get("rollbacks") == 0 and dry["info"].get("guard") is not None)
    E.append((n, off["info"].get("ms_per_step"), dry["info"].get("ms_per_step"), off["info"].get("steps")))
    steps = [l.split() for l in open(os.path.join(G2, n + "_dump", "steps.txt"))]
    toks = [int(p[1]) for p in steps]; held = [int(p[3]) for p in steps]; N = len(toks)
    print(f"{n}: {N} steps, control {ctl['md5']}, off {'same' if A[-1] else 'DIFFERENT'}, dry {'same' if dry['md5'] == ctl['md5'] else 'DIFFERENT'}; "
          f"speech_start at {[i for i, t in enumerate(toks) if t == START][:8]}, tail hold at {[i for i, h in enumerate(held) if h][:8]}", flush=True)
    plan = []
    if N > 24: plan.append(("mid", N // 2, 12))
    st = [i for i, t in enumerate(toks) if t == START and i > 8 and i + 6 < N]
    if st: plan.append(("restart", st[0] + 5, 14))
    if len(st) > 1: plan.append(("restart2", st[-1] + 3, 30))
    th = [i for i, h in enumerate(held) if h and i > 8 and i + 5 < N]
    if th: plan.append(("tail", th[0] + 4, 12))
    if N > 34: plan.append(("start", 30, 100000))
    if N > 40: plan.append(("late", N - 4, 20))
    rc["replays"] = []
    for tag, at, back in plan:
        ses = os.path.join(G2, f"{n}_{tag}_session")
        r = run(TB, c, "replay_" + tag, ["--guards", "replay", "--force-at", str(at), "--force-back", str(back), "--session", ses])
        rs = restores(ses) if os.path.exists(ses + ".txt") else []
        same = r["md5"] == ctl["md5"]; one = r["info"].get("rollbacks") == 1 and len(rs) == 1 and rs[0][2] == 1
        inside = {"restart": any(rs and rs[0][1] <= i < rs[0][0] for i, t in enumerate(toks) if t == START), "tail": any(rs and rs[0][1] <= i < rs[0][0] for i, h in enumerate(held) if h),
                  "start": bool(rs and rs[0][1] == 0)}
        for k, v in inside.items(): spans[k] += bool(v and same and one)
        C.append(same and one); rc["replays"].append({"tag": tag, "force_at": at, "force_back": back, "restore": rs, "same": same, "one_rollback": one, "inside": inside, "rc": r["rc"], "err": r["err"]})
        print(f"  replay {tag:<9} at {at:4d} back {back:6d}: restore {rs} {'same wav' if same else 'DIFFERENT WAV'}{'' if one else ' (NOT exactly one kept-stream rollback)'} {inside}", flush=True)
        # D: the same replay with one piece of state left out must differ
        for brk in (("negseg",) if tag in ("restart", "restart2") and inside["restart"] else ()) + (("conv", "rng") if tag == "mid" else ()):
            b = run(TB, c, f"break_{brk}_{tag}", ["--guards", "replay", "--force-at", str(at), "--force-back", str(back), "--test-break", brk])
            D.append((brk, b["md5"] is not None and b["md5"] != ctl["md5"])); rc["replays"][-1]["break_" + brk] = D[-1][1]
            print(f"    left out of the restore: {brk:<7} -> {'differs (as it must)' if D[-1][1] else 'SAME WAV: the test cannot see this state'}", flush=True)

check("A guards off = the TurboC-1 binary's wav", A and all(A), f"{sum(A)} of {len(A)} scripts")
check("B dry mode = the TurboC-1 binary's wav, no rollback, a report returned", B and all(B), f"{sum(B)} of {len(B)} scripts")
check("C every forced rollback with the stream restored = the same wav, exactly one rollback", C and all(C), f"{sum(C)} of {len(C)} replays")
check("C a speech_start lies inside a redone span", spans["restart"] > 0, f"{spans['restart']} replays")
check("C a tail-hold step lies inside a redone span", spans["tail"] > 0, f"{spans['tail']} replays")
check("C a rollback to the start snapshot (prompt read again)", spans["start"] > 0, f"{spans['start']} replays")
kinds = sorted({k for k, _ in D})
check("D each piece of state left out changes the wav", D and all(v for _, v in D) and kinds == ["conv", "negseg", "rng"], f"{sum(v for _, v in D)} of {len(D)} ({kinds})")
R["ms_per_step"] = [{"case": n, "off": a, "dry": b, "steps": s} for n, a, b, s in E]
print("E ms per step (guards off / dry):", json.dumps(R["ms_per_step"]))
R["checks"] = checks; R["passed"] = sum(checks.values()); R["of"] = len(checks)
json.dump(R, open(os.path.join(G2, "g2_result.json"), "w"), indent=1)
print(f"test_g2: {R['passed']} of {R['of']}")
sys.exit(0 if R["passed"] == R["of"] else 1)
