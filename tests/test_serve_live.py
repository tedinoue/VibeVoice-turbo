#!/usr/bin/env python
"""test_serve_live.py: examples/serve.py's render_batch on a real model, driven directly (no HTTP), for the result loop and the sync count.

  B  batch      two jobs in one call, twice (the second call hits the voice cache): the result keys and values, the wavs (md5, so two trees
                can be compared), the cache MISS/HIT counts.
  N  no audio   upstream returns None in speech_outputs for a row with no audio chunks. This test makes the model's generate return None for
                one row (a wrapper around the generate that render_batch calls) and checks that render_batch still returns a result for
                every row; the row's result has an "error" text, "out": None and "audio_s": 0.0 and no file is written for it, and the other
                row is saved and reported as usual. Case N1: row 1 has none and a file already sits at its path (--stale remove, the default: it must be gone; --stale keep, for a tree that leaves it: it must be left as it was);
                case N2: row 0 has none, its path is fresh (no file must appear; heal is off for it, because a healed row is rendered again alone and its audio replaces the injected None).
  S  syncs      torch.cuda.set_sync_debug_mode("warn") around one render_batch call (guards off, then on): the number of synchronizing calls,
                per Python source line, and the number of decode steps (calls of vv_fast.row_multinomial). Two trees are compared by running
                this on each: the same seeds give the same steps.
Run:  python tests/test_serve_live.py OUT --model PATH --voices-dir DIR --tree ROOT_OF_TREE_UNDER_TEST
Writes OUT/live.json; a check that is true on the tree prints PASS, else FAIL (the raw facts are printed either way).
"""
import argparse, collections, hashlib, json, os, sys, time, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--model", required=True); ap.add_argument("--voices-dir", required=True)
ap.add_argument("--tree", default=os.path.dirname(HERE)); ap.add_argument("--parts", nargs="+", default=["B", "N", "S"])
ap.add_argument("--stale", choices=["keep", "remove"], default="remove", help="what a no-audio row does to a file already at its out path: remove (what serve.py does; the default) or keep (to run this test against a tree that leaves the file)")
a = ap.parse_args(); OUT = os.path.abspath(a.out); os.makedirs(OUT, exist_ok=True)
from serve_harness import load_serve
ns = load_serve(a.tree, a.model, OUT, a.voices_dir)
import torch
vv_fast, vv_rollback = ns["vv_fast"], ns["vv_rollback"]
R = {"tree": a.tree}; checks = {}
def log(*x): print(time.strftime("%H:%M:%S"), *x, flush=True)
def check(k, ok, d=""): checks[k] = bool(ok); print(f"{'PASS' if ok else 'FAIL'} {k}: {d}", flush=True)
def md5(p): return hashlib.md5(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None
def jobs(tag, n=2, **kw):
    T = ["Speaker 1: The lighthouse on the north point has no keeper now, but the lamp still turns every night.",
         "Speaker 1: Rain fell on the harbour all morning, and the boats stayed tied up along the quay."]
    V = ["en-Carter_man.wav", "en-Alice_woman.wav"]
    js = [{"text": T[i], "speakers": [V[i]], "out": f"{tag}_{i}.wav", "seed": 1234 + i} for i in range(n)]
    js[0].update(kw); return ns["confine"](ns["request_jobs"]("/batch", {"jobs": js}))
def strip(r): return {k: v for k, v in r.items() if k not in ("render_s", "guard")}

# a counter around row_multinomial (pass-through)
CALLS = [0]; _orig = vv_fast.row_multinomial
def counting(p, g): CALLS[0] += 1; return _orig(p, g)
vv_fast.row_multinomial = counting

# the injection: make the generate render_batch calls return None for one row of its first 2-row call
INJ = [None]
def wrap(fn):
    def w(*args, **kw):
        out = fn(*args, **kw)
        if INJ[0] is not None and len(out.speech_outputs) == 2:
            so = list(out.speech_outputs); so[INJ[0]] = None; out.speech_outputs = so; INJ[0] = None
        return out
    return w
ns["MERGED"] = wrap(ns["MERGED"]); ns["GUARDED"] = wrap(ns["GUARDED"])

vc = ns["vv_voicecache"]
if "B" in a.parts:
    for rep in (1, 2):
        s0 = dict(vc.STATS); res = ns["render_batch"](jobs(f"B{rep}"))
        R[f"B{rep}"] = {"results": [strip(r) for r in res], "md5": [md5(os.path.join(OUT, f"B{rep}_{i}.wav")) for i in range(2)],
                        "stats_delta": {k: vc.STATS[k] - s0[k] for k in s0}}
        log(f"B{rep}", json.dumps(R[f"B{rep}"]))
    for rep in (1, 2):
        rs = R[f"B{rep}"]["results"]
        check(f"B{rep}a two results with keys turns, words, audio_s, out, tail, capped, seed", len(rs) == 2 and all({"turns", "words", "audio_s", "out", "tail", "capped", "seed"} <= set(r) and "error" not in r for r in rs), str([sorted(r) for r in rs][:1]))
        check(f"B{rep}b out names the job's file and audio_s > 0", all(r["out"] == f"B{rep}_{i}.wav" and r["audio_s"] > 0 for i, r in enumerate(rs)), str([(r["out"], r["audio_s"]) for r in rs]))
    check("B3 second call (cache warm) writes the same wavs as the first", R["B1"]["md5"] == R["B2"]["md5"], f"{R['B1']['md5']} vs {R['B2']['md5']}")

if "N" in a.parts:
    # N1: row 1 has no audio; a file already at its path
    sent = os.path.join(OUT, "N1_1.wav"); open(sent, "wb").write(b"SENTINEL"); m0 = md5(sent)
    INJ[0] = 1; err = None; res = None
    try: res = ns["render_batch"](jobs("N1"))
    except Exception as e: err = f"{type(e).__name__}: {e}"
    R["N1"] = {"exception": err, "results": None if res is None else [strip(r) for r in res], "row0_md5": md5(os.path.join(OUT, "N1_0.wav")), "row1_md5_before": m0, "row1_md5_after": md5(sent)}
    log("N1", json.dumps(R["N1"]))
    check("N1a the call returns (no exception)", err is None, str(err))
    check("N1b a result for every row (2)", res is not None and len(res) == 2, "" if res is None else str(len(res)))
    if res is not None and len(res) == 2:
        r0, r1 = res
        check("N1c row 1: error text, out None, audio_s 0.0", isinstance(r1.get("error"), str) and r1["error"] and r1["out"] is None and r1["audio_s"] == 0.0, str(strip(r1)))
        if a.stale == "keep": check("N1d row 1: the file already at its path is untouched", md5(sent) == m0, f"{m0} -> {md5(sent)}")
        else: check("N1d row 1: the file already at its path is removed", not os.path.exists(sent), f"{m0} -> {md5(sent)}")
        check("N1e row 0 saved and reported as usual (no error key, out set, audio_s > 0, wav exists)", "error" not in r0 and r0["out"] == "N1_0.wav" and r0["audio_s"] > 0 and os.path.exists(os.path.join(OUT, "N1_0.wav")) and os.path.getsize(os.path.join(OUT, "N1_0.wav")) > 1000, str(strip(r0)))
    # N2: row 0 has no audio, fresh path
    INJ[0] = 0; err = None; res = None
    try: res = ns["render_batch"](jobs("N2", heal=False))   # heal off: a healed row is re-rendered alone and its audio replaced after generate
    except Exception as e: err = f"{type(e).__name__}: {e}"
    R["N2"] = {"exception": err, "results": None if res is None else [strip(r) for r in res], "files": sorted(f for f in os.listdir(OUT) if f.startswith("N2_"))}
    log("N2", json.dumps(R["N2"]))
    check("N2a the call returns (no exception)", err is None, str(err))
    if res is not None and len(res) == 2:
        r0, r1 = res
        check("N2b row 0: error text, out None, audio_s 0.0, no file written", isinstance(r0.get("error"), str) and r0["error"] and r0["out"] is None and r0["audio_s"] == 0.0 and not os.path.exists(os.path.join(OUT, "N2_0.wav")), str(strip(r0)) + f" files {R['N2']['files']}")
        check("N2c row 1 saved and reported as usual", "error" not in r1 and r1["out"] == "N2_1.wav" and r1["audio_s"] > 0 and os.path.exists(os.path.join(OUT, "N2_1.wav")), str(strip(r1)))
    else: check("N2b a result for every row (2)", False, "")

if "N" in a.parts and a.stale == "remove":
    # N3: row 1 has no audio and its path cannot be removed (a directory sits there): all results returned, the error text says so
    os.makedirs(os.path.join(OUT, "N3_1.wav"), exist_ok=True); INJ[0] = 1; err = None; res = None
    try: res = ns["render_batch"](jobs("N3", heal=False))
    except Exception as e: err = f"{type(e).__name__}: {e}"
    R["N3"] = {"exception": err, "results": None if res is None else [strip(r) for r in res]}; log("N3", json.dumps(R["N3"]))
    check("N3 older file cannot be removed (OSError): the call returns both results; row 1 error says so; row 0 saved", err is None and res is not None and len(res) == 2 and "could not be removed" in str(res[1].get("error", "")) and res[1]["out"] is None and res[1]["audio_s"] == 0.0 and res[0]["audio_s"] > 0 and os.path.exists(os.path.join(OUT, "N3_0.wav")), str(err or res[1]))

if "S" in a.parts:
    for name, kw in (("guards_off", {"autocorrect": False}), ("guards_on", {"autocorrect": True, "heal": False})):
        js = jobs(f"S_{name}", **kw); counts = collections.Counter(); CALLS[0] = 0
        torch.cuda.synchronize(); torch.cuda.set_sync_debug_mode("warn")
        with warnings.catch_warnings(record=True) as W:
            warnings.simplefilter("always"); res = ns["render_batch"](js)
        torch.cuda.set_sync_debug_mode(0)
        for w in W:
            if "synchroniz" in str(w.message).lower(): counts[(os.path.basename(w.filename), w.lineno)] += 1
        total = sum(counts.values()); steps = CALLS[0]
        R[f"S_{name}"] = {"total_syncs": total, "steps": steps, "per_step": round(total / max(steps, 1), 3), "md5": [md5(os.path.join(OUT, f"S_{name}_{i}.wav")) for i in range(2)],
                          "by_line": sorted(([f"{f}:{l}", c] for (f, l), c in counts.items()), key=lambda x: -x[1])[:25], "other_warnings": sum(1 for w in W if "synchroniz" not in str(w.message).lower())}
        log(f"S_{name}", json.dumps(R[f"S_{name}"]))
json.dump(R, open(os.path.join(OUT, "live.json"), "w"), indent=1)
bad = [k for k, v in checks.items() if not v]; print(f"\n{len(checks) - len(bad)} PASS, {len(bad)} FAIL of {len(checks)} checks", flush=True)
if bad: print("FAILED: " + "; ".join(bad))
