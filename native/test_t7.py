#!/usr/bin/env python
"""test_t7.py: chunk T7, turboc's resident mode (`turboc serve`) against the one-shot program. No Python renderer involved.
  1. the one-shot program renders test_t6's five scripts (one process each);
  2. `turboc serve` is started once; the five scripts are rendered through POST /render in order, then in reverse order,
     then the first again: every wav must be BYTE-IDENTICAL to the one-shot wav of that script and seed, whatever came before;
  3. bad requests get an error answer (and the right status) and the next render is still byte-identical: a missing voice,
     a voice outside --voices-dir, an output outside --out-dir, a 16 kHz voice, a body that is not JSON, the wrong content
     type, the AST guard asked for (not in this build), a "heal" that is not true or false, an unknown path;
  4. GPU memory after the last request equals GPU memory after the first full round (nvidia-smi);
  5. time per call: the resident engine's "render_s" against the one-shot program's whole process;
  6. the guards through the server (TurboC-2): each script with "autocorrect": true and "heal": true = the one-shot program's
     wav with --guards live --heal, with a guard report; and the unguarded render after them is still byte-identical.
Run:  python native/test_t7.py OUT --model-dir DIR --tokenizer-dir DIR --turboc PATH --voices-dir DIR [--port 8031]
      (OUT/t6/cases.json from test_t6's ref step must exist; needs the GPU free)"""
import json, os, subprocess, sys, time, urllib.request, urllib.error, hashlib
OUT = os.path.abspath(sys.argv[1]); T6 = os.path.join(OUT, "t6"); T7 = os.path.join(OUT, "t7"); os.makedirs(T7, exist_ok=True)
def opt(name, default=None): return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default
TB, MOD, TOK, VD, PORT = opt("--turboc"), opt("--model-dir"), opt("--tokenizer-dir"), os.path.abspath(opt("--voices-dir")), int(opt("--port", "8031"))
CASES = json.load(open(os.path.join(T6, "cases.json")))["cases"]; checks = {}; R = {}
def check(k, ok, d=""): checks[k] = bool(ok); print(f"{'PASS' if ok else 'FAIL'} {k}: {d}", flush=True)
def md5(p): return hashlib.md5(open(p, "rb").read()).hexdigest()
def smi(): return int(subprocess.run(["/usr/lib/wsl/lib/nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip().split("\n")[0])
# 1. one-shot
one = {}
for c in CASES:
    sp = os.path.join(T7, c["name"] + ".script.txt"); open(sp, "w", encoding="utf-8").write(c["text"]); o = os.path.join(T7, c["name"] + "_oneshot.wav")
    cmd = [TB, "--model", MOD, "--tokenizer", TOK, "--script", sp, "--out", o, "--seed", str(c["seed"]), "--quiet"]
    for v in c["voices"]: cmd += ["--voice", os.path.join(VD, v)]
    t = time.time(); r = subprocess.run(cmd, capture_output=True, text=True); w = time.time() - t
    one[c["name"]] = {"rc": r.returncode, "md5": md5(o) if os.path.exists(o) else None, "process_s": round(w, 2), "info": json.loads(r.stdout.strip().split("\n")[-1]) if r.stdout.strip() else {}, "err": r.stderr.strip()[-300:]}
    print("one-shot", c["name"], json.dumps(one[c["name"]]), flush=True)
check("1 the one-shot program renders every script", all(v["rc"] == 0 and v["md5"] for v in one.values()), "")
oneg = {}
for c in CASES:   # the same, guards live with heal: what check 6 compares the served guarded renders with
    sp = os.path.join(T7, c["name"] + ".script.txt"); o = os.path.join(T7, c["name"] + "_oneshot_guard.wav")
    cmd = [TB, "--model", MOD, "--tokenizer", TOK, "--script", sp, "--out", o, "--seed", str(c["seed"]), "--quiet", "--guards", "live", "--heal"]
    for v in c["voices"]: cmd += ["--voice", os.path.join(VD, v)]
    r = subprocess.run(cmd, capture_output=True, text=True); info = json.loads(r.stdout.strip().split("\n")[-1]) if r.stdout.strip() else {}
    oneg[c["name"]] = {"rc": r.returncode, "md5": md5(o) if os.path.exists(o) else None, "rollbacks": info.get("rollbacks"), "healed": info.get("healed"), "status": (info.get("guard") or {}).get("status")}
    print("one-shot guarded", c["name"], json.dumps(oneg[c["name"]]), flush=True)
# 2. resident
od = os.path.join(T7, "served"); os.makedirs(od, exist_ok=True); log = open(os.path.join(T7, "serve.log"), "w")
srv = subprocess.Popen([TB, "serve", "--model", MOD, "--tokenizer", TOK, "--voices-dir", VD, "--out-dir", od, "--port", str(PORT)], stdout=log, stderr=subprocess.STDOUT)
def call(path, body=None, ctype="application/json", raw=None):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data, headers={"Content-Type": ctype} if data is not None else {})
    try:
        with urllib.request.urlopen(req, timeout=600) as r: return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        b = e.read().decode()
        try: return e.code, json.loads(b)
        except Exception: return e.code, {"raw": b[:200]}
try:
    up = False
    for _ in range(120):
        if srv.poll() is not None: break
        try:
            if call("/health")[0] == 200: up = True; break
        except Exception: time.sleep(0.5)
    check("2 the server came up", up, open(os.path.join(T7, "serve.log")).read()[-300:].replace("\n", " | "))
    if up:
        def render(c, tag):
            name = f"{c['name']}_{tag}.wav"; t = time.time()
            st, res = call("/render", {"text": c["text"], "speakers": c["voices"], "out": name, "seed": c["seed"]}); w = time.time() - t; p = os.path.join(od, name)
            return {"case": c["name"], "status": st, "res": res, "http_s": round(w, 3), "md5": md5(p) if os.path.exists(p) else None, "same": os.path.exists(p) and md5(p) == one[c["name"]]["md5"]}
        runs = []; mem = {}
        for c in CASES: runs.append(render(c, "a"))
        mem["after_first_round"] = smi()
        for c in reversed(CASES): runs.append(render(c, "b"))
        runs.append(render(CASES[0], "c")); R["runs"] = runs
        for r in runs: print("served", json.dumps(r), flush=True)
        check("2 every resident render is byte-identical to the one-shot render", all(r["status"] == 200 and r["same"] for r in runs), f"{sum(1 for r in runs if r['same'])} of {len(runs)} identical (five scripts in order, in reverse order, the first again)")
        check("2 voices are encoded once", sum(r["res"].get("voices_encoded", 0) for r in runs) == len({v for c in CASES for v in c["voices"]}), f"{sum(r['res'].get('voices_encoded', 0) for r in runs)} encodings for {len({v for c in CASES for v in c['voices']})} distinct voices over {len(runs)} renders")
        # 3. bad requests
        c0 = CASES[0]; good = {"text": c0["text"], "speakers": c0["voices"], "out": "bad.wav", "seed": c0["seed"]}; B = []
        def bad(label, want, **kw):
            st, res = call("/render", **kw) if "raw" in kw or "ctype" in kw else call(kw.pop("path", "/render"), kw.get("body"))
            B.append({"what": label, "status": st, "want": want, "error": str(res.get("error", res))[:140]}); print("bad", json.dumps(B[-1]), flush=True)
        bad("missing voice", 400, body=dict(good, speakers=["no_such_voice.wav"]))
        bad("voice outside the voices directory", 403, body=dict(good, speakers=["/etc/hostname"]))
        bad("voice by ..", 403, body=dict(good, speakers=["../" * 16 + "etc/hostname"]))
        bad("output outside the out directory", 403, body=dict(good, out="/tmp/turboc_escape.wav"))
        bad("output by ..", 403, body=dict(good, out="../escape.wav"))
        bad("16 kHz voice", 400, body=dict(good, speakers=["en-Alice_woman.wav"]))
        bad("too few voices", 400, body=dict(good, text="Speaker 1: One.\nSpeaker 2: Two."))
        bad("no speaker lines", 400, body=dict(good, text="just some words"))
        bad("the AST guard asked for", 400, body=dict(good, autocorrect=True, ast=True))
        bad("heal is not true or false", 400, body=dict(good, autocorrect=True, heal="yes"))
        bad("temperature out of range", 400, body=dict(good, temperature=0))
        bad("body is not JSON", 400, raw=b"{not json", ctype="application/json")
        bad("body is a list", 400, body=[1, 2])
        bad("wrong content type", 415, raw=json.dumps(good).encode(), ctype="text/plain")
        bad("unknown path", 404, path="/batch", body=good)
        R["bad"] = B
        check("3 bad requests are answered with an error", all(b["status"] == b["want"] for b in B), "; ".join(f"{b['what']}: {b['status']}" + ("" if b["status"] == b["want"] else f" (wanted {b['want']})") for b in B))
        check("3 nothing was written outside the out directory", not os.path.exists("/tmp/turboc_escape.wav") and not os.path.exists(os.path.join(T7, "escape.wav")) and not os.path.exists(os.path.join(od, "bad.wav")), "")
        after = render(CASES[1], "d"); R["after_bad"] = after
        check("3 the render after the bad requests is byte-identical", after["status"] == 200 and after["same"], json.dumps(after["res"])[:200])
        # 6. the guards through the server
        GR = []
        for c in CASES:
            name = f"{c['name']}_guard.wav"; st, res = call("/render", {"text": c["text"], "speakers": c["voices"], "out": name, "seed": c["seed"], "autocorrect": True, "heal": True}); p = os.path.join(od, name)
            g = res.get("guard") if isinstance(res, dict) else None
            GR.append({"case": c["name"], "status": st, "md5": md5(p) if os.path.exists(p) else None, "same": os.path.exists(p) and md5(p) == oneg[c["name"]]["md5"], "report": isinstance(g, dict) and "status" in g,
                       "rollbacks": res.get("rollbacks"), "healed": res.get("healed"), "guard_status": g.get("status") if isinstance(g, dict) else None})
            print("served guarded", json.dumps(GR[-1]), flush=True)
        R["guarded"] = GR
        check("6 a guarded render through the server = the one-shot guarded render, with a report", all(x["status"] == 200 and x["same"] and x["report"] and x["healed"] in (True, False) for x in GR),
              f"{sum(1 for x in GR if x['same'])} of {len(GR)} identical; rollbacks {[x['rollbacks'] for x in GR]}, healed {[x['healed'] for x in GR]}")
        afterg = render(CASES[0], "e"); R["after_guarded"] = afterg
        check("6 the unguarded render after the guarded ones is byte-identical", afterg["status"] == 200 and afterg["same"], json.dumps(afterg["res"])[:160])
        mem["after_last"] = smi(); R["mem"] = mem
        check("4 GPU memory does not grow", abs(mem["after_last"] - mem["after_first_round"]) <= 64, f"{mem['after_first_round']} MiB after the first round, {mem['after_last']} MiB after {len(runs) + len(B) + 1} requests")
        st, h = call("/health"); R["health"] = h
        rr = {c["name"]: [r for r in runs if r["case"] == c["name"]] for c in CASES}
        print("TIME per script, seconds: one-shot whole process / resident first call / resident later calls (render_s), for audio of: " + "; ".join(
            f"{n}: {one[n]['process_s']} / {v[0]['res'].get('render_s')} / {', '.join(str(x['res'].get('render_s')) for x in v[1:])} for {v[0]['res'].get('audio_s')} s" for n, v in rr.items()), flush=True)
finally:
    srv.terminate()
    try: srv.wait(timeout=20)
    except Exception: srv.kill()
    time.sleep(2); R["mem_after_exit"] = smi(); print("INFO GPU memory after the server exits:", R["mem_after_exit"], "MiB", flush=True)
R["oneshot"] = one; json.dump({"checks": checks, "R": R}, open(os.path.join(T7, "t7_result.json"), "w"), indent=1)
bad_ = [k for k, v in checks.items() if not v]; print(f"{len(checks) - len(bad_)} PASS, {len(bad_)} FAIL of {len(checks)}"); sys.exit(1 if bad_ else 0)
