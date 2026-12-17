#!/usr/bin/env python
"""test_g3a.py: chunk G3's decision test, by its builder. The reference watcher (vibevoice_turbo/vv_rollback.py, BatchWatch
with one row, live mode: what examples/serve.py runs at batch 1) is the judge of the C++ one (native/turboc/vv_guard.hpp).

A SESSION LOG is what a C++ watcher was given and what it answered, step by step: every chunk of audio appended (A lines, the
samples in PREFIX.f32), every tick's command (T: none / save / restore to a snapshot step, with the stream kept or the fresh
seed / stop), every end-cliff answer where the model picked speech_end (E), and the final report (R). This script replays a
log through the Python watcher: the same audio in, and at every tick and every end-cliff call the Python answer must be the
C++ answer. A restore is then applied to the Python side as vv_rollback's loop hook applies it (audio cut back to the
snapshot, a fresh stream drawn). At the end the two reports must agree.

Sessions come from two places: the SIMULATED engine (guard_cli live: a file of audio with a defect, cured after N rollbacks or
never; made here, CPU only) and the real engine (turboc --guards live --session PREFIX; pass them with --sessions).

Run:  python native/test_g3a.py OUT --cli native/turboc/guard_cli [--base TAKE.wav] [--sessions PREFIX ...]
"""
import argparse, glob, json, os, subprocess, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np, soundfile as sf, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from vibevoice_turbo import vv_rollback as R
SR = 24000


class Gen:   # stands in for the row's torch generator: records the seed a rollback asks for
    def __init__(self): self.seed = None
    def manual_seed(self, s): self.seed = int(s)
    def get_state(self): return None
    def set_state(self, s): pass


def replay(prefix):
    """-> dict(ok, ticks, restores, first_difference, report_same, ...)"""
    lines = [l.rstrip("\n") for l in open(prefix + ".txt")]
    audio = np.fromfile(prefix + ".f32", dtype=np.float32)
    h = lines[0].split(" ", 8); assert h[0] == "H", lines[0]
    seed, back, save_every, f1, f2, lead, mode = int(h[1]), float(h[2]), int(h[3]), float(h[4]), float(h[5]), h[6], h[7]
    guards = tuple(g for g in h[8].split(",") if g != "-")
    R.Watch.SAVE_EVERY = save_every
    FL = {"applied": "fixed", "limit_db": [f1, f2], "fixed_db": list(R.FLOOR_FIXED), "margin_db": None, "voices": []}
    LL = R.lead_limits([], limit="off") if lead == "off" else dict(R.lead_limits([], limit="strict"), limit_db=float(lead))
    log = []
    W = R.BatchWatch(1, mode=mode, seed=seed, back=back, heal=False, guards=guards, floors=[FL], leads=[LL], log=lambda m: log.append(m))
    G = [Gen()]; chunks = []; fin = torch.zeros(1, dtype=torch.bool); at = 0
    res = {"session": os.path.basename(prefix), "ticks": 0, "restores": [], "cliff_calls": 0, "holds": 0, "first_difference": None, "report_same": None, "kinds": []}

    def differ(what, cpp, py, i):
        if res["first_difference"] is None: res["first_difference"] = {"line": i + 1, "what": what, "cpp": cpp, "python": py, "python_log_tail": log[-4:]}

    for i, l in enumerate(lines[1:], 1):
        p = l.split(" ", 1)
        if p[0] == "A":
            n = int(p[1].split()[1]); chunks.append(torch.from_numpy(audio[at: at + n].copy())); at += n
        elif p[0] == "E":
            step, v = (int(x) for x in p[1].split()); res["cliff_calls"] += 1; res["holds"] += v
            got = bool(W.end_cliff(0, chunks))
            if got != bool(v): differ("end_cliff", v, got, i); break
        elif p[0] == "T":
            f = p[1].split(); step, kind, snapstep, keep, fresh = int(f[0]), int(f[1]), int(f[2]), int(f[3]), int(f[4]); res["ticks"] += 1
            cmd = W.tick(step, [chunks], fin)
            if cmd == "save":
                py = (1, -1, 0, 0); W.push(dict(step=step, nch=len(chunks), nchs=[len(chunks)]))
            elif cmd is None: py = (0, -1, 0, 0)
            elif isinstance(cmd, tuple) and cmd[0] == "stop": py = (3, -1, 0, 0)
            else:
                S, kp = cmd[0], bool(cmd[1])
                del chunks[S["nchs"][0]:]                      # the loop hook: the row's audio back to the snapshot
                G[0].seed = None; W.after_restore(G, S, kp)     # and a fresh stream unless the stream is kept
                py = (2, S["step"], int(kp), 0 if kp else G[0].seed)
                res["restores"].append({"at": step, "to": S["step"], "kept": kp, "why": (W.rows[0].events[-1][1] if W.rows[0].events else "")[:60], "what": (W.rows[0].events[-1][2] if W.rows[0].events else "")[:50]})
            if py != (kind, snapstep, keep, fresh): differ(f"tick at step {step}", [kind, snapstep, keep, fresh], list(py), i); break
        elif p[0] == "R":
            c = json.loads(p[1]); r = W.rows[0].report()
            keys = ("status", "rollbacks", "redone_s", "gave_up", "stopped", "error", "music_tries", "music_left", "lead_tries", "lead_left")
            same = all(c.get(k) == r.get(k) for k in keys) and [(x["t0"], x["t1"], x["rule"]) for x in c["issues"]] == [(x["t0"], x["t1"], x["rule"]) for x in r["issues"]] \
                and c["floor"]["fires"] == r["floor"]["fires"] and c["lead"]["fires"] == r["lead"]["fires"]
            res["report_same"] = same; res["status"] = r["status"]; res["rollbacks"] = r["rollbacks"]; res["issues"] = len(r["issues"]); res["gave_up"] = bool(r["gave_up"]); res["stopped"] = bool(r["stopped"])
            if not same: differ("report", {k: c.get(k) for k in keys} | {"issues": c["issues"]}, {k: r.get(k) for k in keys} | {"issues": r["issues"]}, i)
    res["kinds"] = sorted({e[2].split(" ")[0] + ":" + e[1].split(" ")[0] for e in W.rows[0].events})
    res["ok"] = res["first_difference"] is None and res["report_same"] is True
    return res


def make_sims(out, cli, base):
    """Simulated sessions: (name, bad, good, cure_after, extra args). The files come from test_g1's synthetic defects."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import test_g1
    bx, _ = sf.read(base, dtype="float32", always_2d=True); bx = bx.mean(1)
    syn = test_g1.synth(bx, out, fade=True); clean = syn["clean_head"]
    rng = np.random.default_rng(7); z = lambda s: np.zeros(int(s * SR), np.float32); head = sf.read(clean, dtype="float32")[0]
    def put(name, x):
        p = os.path.join(out, f"sim_{name}.wav"); sf.write(p, np.clip(x, -1, 1).astype(np.float32), SR, subtype="FLOAT"); return p
    # a "good" take for the opening cases: digital silence, then the take
    quiet_open = put("quiet_open", np.concatenate([z(0.32), head]))
    murmur_long = put("murmur_long", (rng.standard_normal(12 * SR) * 10 ** (-45 / 20)).astype(np.float32))
    padded = lambda name: put("pad_" + name, np.concatenate([sf.read(syn[name], dtype="float32")[0], head, head]))   # the defect, then 40 s more of take
    sims = []
    for name in ("click", "tone", "music", "chord", "deadair", "floor1", "floor2", "lowband", "dropout", "cliff_mid", "noise_burst"):
        if name not in syn: continue
        bad = padded(name)
        for cure in (0, 1, 2, 4, 99):            # never bad / cured by the 1st, 2nd, 4th rollback / never cured
            sims.append((f"{name}_cure{cure}", bad, padded("clean_head"), cure, []))
        for cure in (1, 3, 99):                  # with the floor limits raised, so that the take's own floor is not what fires first
            sims.append((f"{name}_hifloor_cure{cure}", bad, padded("clean_head"), cure, ["--floor", "-45,-50"]))
    for cure in (0, 1, 3, 7, 99): sims.append((f"leadin_cure{cure}", syn["leadin"], quiet_open, cure, []))
    for cure in (1, 3, 99): sims.append((f"leadin_off_cure{cure}", syn["leadin"], quiet_open, cure, ["--lead", "off"]))
    for cure in (1, 3, 6, 99): sims.append((f"nospeech_cure{cure}", murmur_long, quiet_open, cure, []))
    if "cliff_end" in syn:
        for cure in (1, 2, 99): sims.append((f"cliff_end_cure{cure}", syn["cliff_end"], clean, cure, []))
    for name in ("floor1", "music"):             # raised limits, and one guard switched off
        sims.append((f"{name}_floor_raised", padded(name), padded("clean_head"), 99, ["--floor", "-45,-50"]))
        sims.append((f"{name}_no_floor_guard", padded(name), padded("clean_head"), 99, ["--guards", "lowband,deadair,music,lead,speech,click,dropout,endcliff"]))
    made = []
    for name, bad, good, cure, extra in sims:
        pre = os.path.join(out, "ses_" + name)
        r = subprocess.run([cli, "live", bad, good, "--session", pre, "--cure-after", str(cure), "--seed", "508107", *extra], capture_output=True, text=True)
        if r.returncode != 0: raise RuntimeError(f"guard_cli live {name}: {r.stderr.strip()}")
        made.append(pre)
    return made


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--cli"); ap.add_argument("--base"); ap.add_argument("--sessions", nargs="*", default=[])
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    sims = make_sims(a.out, a.cli, a.base) if a.base and a.cli else []
    real = [p[:-4] for g in a.sessions for p in sorted(glob.glob(g if g.endswith(".txt") else g + ".txt"))]
    rows = []
    for kind, pre in [("sim", p) for p in sims] + [("engine", p) for p in real]:
        r = replay(pre); r["source"] = kind; rows.append(r)
        print(f"  {'ok  ' if r['ok'] else 'DIFF'} {kind:<6} {r['session']:<34} ticks {r['ticks']:5d} restores {len(r['restores']):2d} holds {r['holds']} status {r.get('status')} gave_up {r.get('gave_up')} stopped {r.get('stopped')}"
              + ("" if r["ok"] else f"\n       FIRST DIFFERENCE: {json.dumps(r['first_difference'])[:900]}"), flush=True)
    bad = [r for r in rows if not r["ok"]]
    whys = {}
    for r in rows:
        for x in r["restores"]: whys[x["why"].split(" ")[0]] = whys.get(x["why"].split(" ")[0], 0) + 1
    cover = {"restores": sum(len(r["restores"]) for r in rows), "by_rule": whys, "sessions_with_no_rollback": sum(not r["restores"] for r in rows),
             "gave_up": sum(bool(r.get("gave_up")) for r in rows), "stopped": sum(bool(r.get("stopped")) for r in rows), "end_cliff_holds": sum(r["holds"] for r in rows),
             "status": {s: sum(r.get("status") == s for r in rows) for s in ("clean", "unresolved", "error")}}
    need = ["floor", "floors", "low", "dead", "click", "dropout", "end", "music", "pure", "lead-in:", "no"]
    missing = [k for k in need if not whys.get(k)]
    checks = {"every command and every report equal": {"pass": bool(rows) and not bad, "sessions": len(rows), "differ": len(bad), "ticks": sum(r["ticks"] for r in rows)}}
    if sims:   # the two coverage checks are claims about the SIMULATED corpus (built to reach every rule and budget); a set of engine sessions reaches what its takes happen to contain
        checks["every rule caused a rollback in some session"] = {"pass": not missing, "missing": missing, "by_rule": whys}
        checks["the budgets were reached"] = {"pass": cover["gave_up"] > 0 and cover["stopped"] > 0 and cover["end_cliff_holds"] > 0 and cover["status"]["clean"] > 0 and cover["status"]["error"] > 0, **cover}
    else: print("coverage of this set (reported, not a check):", json.dumps(cover))
    json.dump({"checks": checks, "sessions": rows}, open(os.path.join(a.out, "g3a_result.json"), "w"), indent=1)
    for k, c in checks.items(): print(("PASS " if c["pass"] else "FAIL ") + k, {x: y for x, y in c.items() if x != "pass"})
    n = sum(c["pass"] for c in checks.values()); print(f"test_g3a: {n} of {len(checks)}")
    return 0 if n == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
