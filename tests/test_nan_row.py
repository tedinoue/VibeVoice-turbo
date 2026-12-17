#!/usr/bin/env python
"""test_nan_row.py: a row whose token probabilities are not a distribution, inside a real batched generate call (examples/serve.py's render_batch).

row_multinomial is wrapped so that, from the call number STEP on, the probabilities of row ROW are NaN. Two jobs of very different length are
rendered in one call (row 0 short, row 1 long), so row 0 is finished long before row 1.
  base       one normal render of the pair (seeded), the reference wavs.
  unfinished NaN in row 1 from call STEP1 (row 1 is running): the new tree must raise RuntimeError naming the row and the step.
             (The old tree has no such check: expect a CUDA device-side assert or garbage. Run it in its own process: --cases unfinished.)
  after      the same process renders the pair again: the wavs must equal the base wavs (the error left nothing behind). Skipped when the
             process cannot run it (a CUDA error is sticky).
  finished   NaN in row 0 from call STEP0 = well after row 0's own last frame: no error, and the wavs equal the base wavs.
Run:  python tests/test_nan_row.py OUT --model PATH --voices-dir DIR --tree ROOT [--guards 0|1] [--cases base unfinished after finished]
"""
import argparse, hashlib, json, os, re, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--model", required=True); ap.add_argument("--voices-dir", required=True)
ap.add_argument("--tree", default=os.path.dirname(HERE)); ap.add_argument("--guards", type=int, default=1)
ap.add_argument("--cases", nargs="+", default=["base", "unfinished", "after", "finished"]); ap.add_argument("--step1", type=int, default=12)
a = ap.parse_args(); OUT = os.path.abspath(a.out); os.makedirs(OUT, exist_ok=True)
from serve_harness import load_serve
ns = load_serve(a.tree, a.model, OUT, a.voices_dir)
import torch
vv_fast = ns["vv_fast"]; R = {"tree": a.tree, "guards": a.guards}; checks = {}
def log(*x): print(time.strftime("%H:%M:%S"), *x, flush=True)
def check(k, ok, d=""): checks[k] = bool(ok); print(f"{'PASS' if ok else 'FAIL'} {k}: {d}", flush=True)
def md5(p): return hashlib.md5(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None
def jobs(tag):
    js = [{"text": "Speaker 1: Thank you.", "speakers": ["en-Carter_man.wav"], "out": f"{tag}_0.wav", "seed": 1234, "autocorrect": bool(a.guards), "heal": False},
          {"text": "Speaker 1: Rain fell on the harbour all morning, and the boats stayed tied up along the quay while the fishermen mended their nets and talked about the weather.",
           "speakers": ["en-Alice_woman.wav"], "out": f"{tag}_1.wav", "seed": 1235}]
    return ns["confine"](ns["request_jobs"]("/batch", {"jobs": js}))
CALLS = [0]; INJ = {"row": None, "from": None, "fired": 0}; _orig = vv_fast.row_multinomial
def wrapped(probs, gens):
    CALLS[0] += 1
    if INJ["row"] is not None and CALLS[0] >= INJ["from"]:
        probs = probs.clone(); probs[INJ["row"]] = float("nan"); INJ["fired"] += 1
    return _orig(probs, gens)
vv_fast.row_multinomial = wrapped
def render(tag):
    CALLS[0] = 0; INJ["fired"] = 0; err = None; res = None
    try: res = ns["render_batch"](jobs(tag)); torch.cuda.synchronize()
    except BaseException as e: err = f"{type(e).__name__}: {str(e)[:400]}"
    return res, err, CALLS[0]
def mem(tag): print(f"MEM after {tag}: allocated {torch.cuda.memory_allocated()/2**30:.3f} GiB, reserved {torch.cuda.memory_reserved()/2**30:.3f} GiB", flush=True)
def wavs(tag): return [md5(os.path.join(OUT, f"{tag}_{i}.wav")) for i in range(2)]

base = None
if "base" in a.cases or "after" in a.cases or "finished" in a.cases:
    INJ["row"] = None; res, err, n = render("base"); base = wavs("base")
    R["base"] = {"error": err, "calls": n, "audio_s": [r["audio_s"] for r in res] if res else None, "md5": base}; log("base", json.dumps(R["base"]))
    mem("base render")
    check("base render ok", err is None and res and all(r["audio_s"] > 0 for r in res), str(err))
    f0 = int(res[0]["audio_s"] * 24000 / 3200) if res else 0; f1 = int(res[1]["audio_s"] * 24000 / 3200) if res else 0
    check("setup: row 1 runs at least 40 steps longer than row 0 (row 0 is finished while row 1 runs)", f1 >= f0 + 40, f"frames row0 {f0} row1 {f1}")
if "unfinished" in a.cases:
    INJ.update(row=1, **{"from": a.step1}); res, err, n = render("unf")
    R["unfinished"] = {"error": err, "calls_made": n, "nan_calls": INJ["fired"], "result_returned": res is not None}; log("unfinished", json.dumps(R["unfinished"]))
    m = re.search(r"row\(s\) \[(.*?)\].*step (\d+)", err or "")
    check("unfinished: RuntimeError raised, naming row 1 and a step", err is not None and err.startswith("RuntimeError") and m is not None and m.group(1).strip() == "1", str(err))
    if m: R["unfinished"]["named_step"] = int(m.group(2)); log(f"error names step {m.group(2)}; NaN injected from sampler call {a.step1}")
    mem("the error"); INJ["row"] = None
if "after" in a.cases:
    try: torch.cuda.synchronize(); alive = True
    except Exception as e: alive = False; log("CUDA not usable after the error:", e)
    if alive:
        res, err, n = render("after"); w = wavs("after")
        R["after"] = {"error": err, "md5": w}; log("after", json.dumps(R["after"]))
        check("after: the same process renders the pair again, wavs identical to the base wavs", err is None and w == base, f"{err} {w} vs {base}")
        mem("the re-render")
    else: check("after: the same process renders the pair again", False, "CUDA unusable after the error")
if "finished" in a.cases:
    f0 = int(json.load(open(os.path.join(OUT, "base.json")))["f0"]) if False else None
    base_a = R["base"]["audio_s"]; step0 = int(base_a[0] * 24000 / 3200) + 25
    INJ.update(row=0, **{"from": step0}); res, err, n = render("fin")
    R["finished"] = {"error": err, "nan_from_call": step0, "nan_calls": INJ["fired"], "calls": n, "md5": wavs("fin")}; log("finished", json.dumps(R["finished"]))
    check("finished: NaN injected into row 0 after it finished (NaN calls > 0)", INJ["fired"] > 0, f"{INJ['fired']} calls of {n}")
    check("finished: no error", err is None, str(err))
    check("finished: wavs identical to the base wavs", err is None and wavs("fin") == base, f"{wavs('fin')} vs {base}")
    mem("the finished-row case"); INJ["row"] = None
json.dump(R, open(os.path.join(OUT, "nan.json"), "w"), indent=1)
bad = [k for k, v in checks.items() if not v]; print(f"\n{len(checks) - len(bad)} PASS, {len(bad)} FAIL of {len(checks)} checks", flush=True)
if bad: print("FAILED: " + "; ".join(bad))
