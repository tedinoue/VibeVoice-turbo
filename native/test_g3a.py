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


def header(line):
    h = line.split(" ", 8); assert h[0] == "H", line
    m = h[7].split("+")
    return dict(seed=int(h[1]), back=float(h[2]), save_every=int(h[3]), f1=float(h[4]), f2=float(h[5]), lead=h[6], mode=m[0], heal="heal" in m[1:], split="split" in m[1:],
                guards=tuple(g for g in h[8].split(",") if g != "-"))


def replay(prefix):
    """-> dict(ok, ticks, restores, first_difference, report_same, ...)
    A session with a HEAL (chunk G4) has two watchers, as examples/serve.py has: BatchWatch(1, heal=True) up to the heal command
    (T kind 4), then Watch(seed + 101, inject=the carried state), set up from the log's second H line. The J line between them is
    the join as the engine made it: kept samples, net steps, and the seed of the stream the take continues on. What the loop hook and
    serve.py do between the two is done here: the audio cut to the heal point, the fresh stream, the carried state (its chunks,
    step and net step count), the heal call's steps 0 and 1, and at the end serve.py's merge of the two reports."""
    lines = [l.rstrip("\n") for l in open(prefix + ".txt")]
    audio = np.fromfile(prefix + ".f32", dtype=np.float32)
    H = header(lines[0])
    R.Watch.SAVE_EVERY = H["save_every"]
    FL = {"applied": "fixed", "limit_db": [H["f1"], H["f2"]], "fixed_db": list(R.FLOOR_FIXED), "margin_db": None, "voices": []}
    LL = R.lead_limits([], limit="off") if H["lead"] == "off" else dict(R.lead_limits([], limit="strict"), limit_db=float(H["lead"]))
    log = []
    W = R.BatchWatch(1, mode=H["mode"], seed=H["seed"], back=H["back"], heal=H["heal"], split=H["split"], guards=H["guards"], floors=[FL], leads=[LL], log=lambda m: log.append(m))
    G = [Gen()]; chunks = []; fin = torch.zeros(1, dtype=torch.bool); at = 0
    Hw = None; st = None; rep_first = None; join = 0.0; pending = None; pending_stream = None   # the heal: its watcher, the carried state, the first report
    res = {"session": os.path.basename(prefix), "ticks": 0, "restores": [], "cliff_calls": 0, "holds": 0, "first_difference": None, "report_same": None, "kinds": [],
           "heal": None}
    keys = ("status", "rollbacks", "redone_s", "gave_up", "stopped", "error", "music_tries", "music_left", "lead_tries", "lead_left")
    iss = lambda r: [(x["t0"], x["t1"], x["rule"]) for x in r["issues"]]
    same_rep = lambda c, r: all(c.get(k) == r.get(k) for k in keys) and iss(c) == iss(r) and c["floor"]["fires"] == r["floor"]["fires"] and c["lead"]["fires"] == r["lead"]["fires"]
    events = lambda: (Hw.events if Hw is not None else W.rows[0].events)

    def differ(what, cpp, py, i):
        if res["first_difference"] is None: res["first_difference"] = {"line": i + 1, "what": what, "cpp": cpp, "python": py, "python_log_tail": log[-4:]}

    for i, l in enumerate(lines[1:], 1):
        p = l.split(" ", 1)
        if p[0] == "A":
            n = int(p[1].split()[1]); chunks.append(torch.from_numpy(audio[at: at + n].copy())); at += n
        elif p[0] == "E":
            step, v = (int(x) for x in p[1].split()); res["cliff_calls"] += 1; res["holds"] += v
            got = bool(Hw.end_cliff(chunks) if Hw is not None else W.end_cliff(0, chunks))
            if got != bool(v): differ("end_cliff", v, got, i); break
        elif p[0] == "T":
            f = p[1].split(); step, kind, snapstep, keep, fresh = int(f[0]), int(f[1]), int(f[2]), int(f[3]), int(f[4]); res["ticks"] += 1
            cmd = Hw.tick(step, chunks) if Hw is not None else W.tick(step, [chunks], fin)
            if cmd == "save":
                py = (1, -1, 0, 0); (Hw if Hw is not None else W).push(dict(step=step, nch=len(chunks), nchs=[len(chunks)]))
            elif cmd is None: py = (0, -1, 0, 0)
            elif isinstance(cmd, tuple) and cmd[0] == "stop": py = (3, -1, 0, 0)
            elif isinstance(cmd, tuple) and cmd[0] == "inject": differ(f"tick at step {step}", [kind, snapstep, keep, fresh], "inject (out of place)", i); break
            else:
                S, kp = cmd[0], bool(cmd[1]); healing = len(cmd) > 2 and cmd[2] is not None
                del chunks[S["nchs"][0]:]                      # the loop hook: the row's audio back to the snapshot
                G[0].seed = None; (Hw if Hw is not None else W).after_restore(G, S, kp)     # and a fresh stream unless the stream is kept
                py = (4 if healing else 2, S["step"], int(kp), 0 if kp else G[0].seed)
                ev = events()
                res["restores"].append({"at": step, "to": S["step"], "kept": kp, "heal": healing, "phase": 2 if Hw is not None else 1, "why": (ev[-1][1] if ev else "")[:60], "what": (ev[-1][2] if ev else "")[:50]})
                if healing:   # the hook's carry-out: this exact state leaves the call (healq), and the row is ended in it
                    if Hw is not None: differ(f"tick at step {step}", [kind, snapstep, keep, fresh], "a second heal", i); break
                    pending = dict(step=S["step"], chunks=list(chunks), net=S["step"] - S.get("redone", 0))
                    # the stream the take goes on with: kept (0); the row's fresh draw, carried out in the state (gst); or, with nothing
                    # carried, the heal call's own generator (serve.py: row_seed + 101)
                    pending_stream = 0 if kp else (G[0].seed if pending["chunks"] else H["seed"] + 101)
            if py != (kind, snapstep, keep, fresh): differ(f"tick at step {step}", [kind, snapstep, keep, fresh], list(py), i); break
        elif p[0] == "J":   # the join, as the engine saw it: kept samples, net steps
            nb, net, stream = (int(x) for x in p[1].split())
            if pending is None: differ("join without a heal command", [nb, net, stream], None, i); break
            mine = [sum(int(c.numel()) for c in pending["chunks"]), pending["net"], pending_stream]
            if mine != [nb, net, stream]: differ("join (kept samples, net steps, stream seed)", [nb, net, stream], mine, i); break
        elif p[0] == "H":   # the heal watcher's settings; serve.py: Watch(mode="live", seed=row_seed + 101, back=0.5, inject=st, guards=G, floor=FL, lead=LL)
            H2 = header(l)
            want = dict(H, seed=H["seed"] + 101, heal=False, split=False)
            if H2 != want: differ("heal watcher settings", H2, want, i); break
            if pending is None: differ("a second header without a heal command", l, None, i); break
            st = pending; join = sum(int(c.numel()) for c in st["chunks"]) / SR
            rep_first = json.loads(json.dumps(W.rows[0].report()))   # serve.py reads the batch's report before the heal call (a copy: the issue list is live)
            first_issues = [dict(x) for x in W.rows[0].issues]
            Hw = R.Watch(mode=H2["mode"], seed=H2["seed"], back=H2["back"], inject=st, guards=H2["guards"], floor=FL, lead=LL, log=lambda m: log.append("[heal] " + m))
            res["heal"] = {"join_s": round(join, 2), "fresh": not st["chunks"], "carried_step": st["step"], "net": st["net"]}
            if st["chunks"]:   # the heal call's step 0 (its own prefill and first frame, thrown away) and step 1 (the carried state loaded)
                c0 = Hw.tick(0, []); c1 = Hw.tick(1, [])
                if c0 is not None or not (isinstance(c1, tuple) and c1[0] == "inject"): differ("heal call steps 0 and 1", "none, inject", [repr(c0)[:40], repr(c1)[:40]], i); break
                chunks[:] = list(st["chunks"])
            else: chunks[:] = []
        elif p[0] == "R":
            c = json.loads(p[1])
            if Hw is None:
                r = W.rows[0].report(); same = same_rep(c, r)
            else:   # serve.py lines 305-309
                hr = Hw.report(); isx = [x for x in first_issues if x["t0"] < join] + hr["issues"]
                r = dict(hr, status="error" if hr.get("error") else ("unresolved" if isx else "clean"), issues=isx, join_s=round(join, 2), batch=rep_first)
                same = same_rep(c, r) and c.get("join_s") == r["join_s"] and isinstance(c.get("batch"), dict) and same_rep(c["batch"], rep_first)
                res["heal"]["rollbacks_after"] = hr["rollbacks"]; res["heal"]["gave_up_after"] = bool(hr["gave_up"]); res["heal"]["issues_before_join"] = len(isx) - len(hr["issues"])
            res["report_same"] = same; res["status"] = r["status"]; res["rollbacks"] = r["rollbacks"]; res["issues"] = len(r["issues"]); res["gave_up"] = bool(r["gave_up"]); res["stopped"] = bool(r["stopped"])
            if not same: differ("report", {k: c.get(k) for k in keys} | {"issues": c["issues"], "join_s": c.get("join_s"), "batch": c.get("batch")}, {k: r.get(k) for k in keys} | {"issues": r["issues"], "join_s": r.get("join_s"), "batch": r.get("batch")}, i)
    res["kinds"] = sorted({e[2].split(" ")[0] + ":" + e[1].split(" ")[0] for e in W.rows[0].events + (Hw.events if Hw is not None else [])})
    if pending is not None and Hw is None: differ("a heal command with no heal watcher after it", None, None, len(lines))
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
    # Chunk G4, the heal switch on. The same defects: cured before any heal, by the heal's own stream, by a rollback after it, never.
    # An early defect, whose deepest retry point is the take's start (a heal from 0.0: a fresh take). A flagged opening with a
    # later defect (the heal point moves to the start). Noise under most of a take (rollbacks that redo much: the redo budget).
    hname = lambda n: put("early_" + n, np.concatenate([head[: SR], sf.read(syn[n], dtype="float32")[0][len(head):], head, head]))   # the defect 1 s into the take
    flagged = put("flagged_click", np.concatenate([sf.read(syn["leadin"], dtype="float32")[0][: int(0.32 * SR)], sf.read(padded("click"), dtype="float32")[0]]))
    x = np.concatenate([head, head, head]); x[: 38 * SR] += (rng.standard_normal(38 * SR) * 10 ** (-52 / 20)).astype(np.float32); noisy = put("noisy_38s", x)
    for name in ("click", "tone", "music", "chord", "deadair", "floor1", "floor2", "lowband", "dropout", "cliff_mid"):
        if name not in syn: continue
        for cure in (2, 3, 4, 5, 7, 99): sims.append((f"heal_{name}_cure{cure}", padded(name), padded("clean_head"), cure, ["--heal"]))
        for cure in (4, 99): sims.append((f"heal_{name}_hifloor_cure{cure}", padded(name), padded("clean_head"), cure, ["--heal", "--floor", "-45,-50"]))
    for name in ("click", "tone", "music", "lowband"):
        for cure in (3, 4, 6, 99): sims.append((f"heal_early_{name}_cure{cure}", hname(name), padded("clean_head"), cure, ["--heal", "--floor", "-45,-50"]))
    for cure in (9, 10, 11, 17, 99): sims.append((f"heal_flagged_click_cure{cure}", flagged, quiet_open, cure, ["--heal", "--floor", "-45,-50"]))
    for cure in (2, 3, 4, 6, 99): sims.append((f"heal_noisy_cure{cure}", noisy, padded("clean_head"), cure, ["--heal"]))
    for cure in (1, 7, 99): sims.append((f"heal_leadin_cure{cure}", syn["leadin"], quiet_open, cure, ["--heal"]))
    for cure in (1, 6, 99): sims.append((f"heal_nospeech_cure{cure}", murmur_long, quiet_open, cure, ["--heal"]))
    if "cliff_end" in syn:                       # a take that ends on a cliff, heal on: the end-cliff hold before and after a heal
        for cure in (2, 4, 5, 99): sims.append((f"heal_cliff_end_cure{cure}", syn["cliff_end"], clean, cure, ["--heal"]))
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
        hl = r.get("heal"); r["heal_route"] = next((x["what"].split(",")[0] for x in r["restores"] if x.get("heal")), None)
        print(f"  {'ok  ' if r['ok'] else 'DIFF'} {kind:<6} {r['session']:<38} ticks {r['ticks']:5d} restores {len(r['restores']):2d} holds {r['holds']} status {r.get('status')} gave_up {r.get('gave_up')} stopped {r.get('stopped')}"
              + (f" | {r['heal_route']} join {hl['join_s']} s, then {hl.get('rollbacks_after')} rollbacks" if hl else "")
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
        # chunk G4: every way into a heal, and every way out of one
        hs = [r for r in rows if r.get("heal")]; routes = {}
        for r in hs: routes[r["heal_route"]] = routes.get(r["heal_route"], 0) + 1
        hc = {"sessions_with_heal_on": sum("heal_" in r["session"] for r in rows), "healed": len(hs), "by_route": routes, "carried": sum(not r["heal"]["fresh"] for r in hs), "from_0.0": sum(r["heal"]["fresh"] for r in hs),
              "clean_after": sum(r.get("status") == "clean" for r in hs), "rollbacks_after": sum((r["heal"].get("rollbacks_after") or 0) > 0 for r in hs),
              "gave_up_after": sum(bool(r["heal"].get("gave_up_after")) for r in hs), "issues_kept_from_before_the_join": sum((r["heal"].get("issues_before_join") or 0) > 0 for r in hs),
              "heal_on_but_no_heal_needed": sum("heal_" in r["session"] and not r.get("heal") for r in rows),
              "end_cliff_holds_in_healed_sessions": sum(r["holds"] for r in hs), "stopped_after_heal": sum(bool(r.get("stopped")) for r in hs)}
        want = ["HEAL: carried out at", "HEAL: music", "HEAL: redo budget spent"]
        hc["routes_missing"] = [w for w in want if not any((k or "").startswith(w) for k in routes)]
        checks["heals: every route in, carried and from 0.0, cured and not"] = {"pass": not hc["routes_missing"] and hc["carried"] > 0 and hc["from_0.0"] > 0 and hc["clean_after"] > 0 and hc["rollbacks_after"] > 0 and hc["gave_up_after"] > 0 and hc["heal_on_but_no_heal_needed"] > 0, **hc}
    else: print("coverage of this set (reported, not a check):", json.dumps(cover))
    json.dump({"checks": checks, "sessions": rows}, open(os.path.join(a.out, "g3a_result.json"), "w"), indent=1)
    for k, c in checks.items(): print(("PASS " if c["pass"] else "FAIL ") + k, {x: y for x, y in c.items() if x != "pass"})
    n = sum(c["pass"] for c in checks.values()); print(f"test_g3a: {n} of {len(checks)}")
    return 0 if n == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
