#!/usr/bin/env python
"""test_serve_requests.py: the request handling of examples/serve.py, with no model and no GPU.

serve.py loads a model when it is imported, so this test takes the request-handling code out of its source (functions, the handler
class H and the constants, with `ast`), runs that code in a namespace with a stub renderer, and drives the handler over a real
HTTP socket on 127.0.0.1. The stub renderer calls the real parse() on every job and returns without rendering.

  L  limits       a body over MAX_BODY is refused (413) without being read; a bad or negative Content-Length, a body shorter
                  than its Content-Length and invalid JSON are 400; more than settings.MAX_JOBS jobs is 400; a stalled
                  connection is dropped; priority is an integer from -1000 to 1000.
  R  routing and  POST goes only to /render and /batch (404 elsewhere; a query string is ignored); "jobs" must be a non-empty
     shape        list of objects; a speaker index outside 1..len(speakers) is 400; "guards_off", "names", "text" and "seed"
                  have to be the right type; temperature, top_p and cfg have to be in range (temperature and top_p are not
                  checked with do_sample false, where they are unused).
  E  errors       an internal error returns a fixed 500 body and the detail goes to the log; a script file's content is not
                  sent back in an error; a null byte in a path is 403; the script file is read inside a `with`.
  H  host/token   bound to a loopback address, a request whose Host is not a loopback name is 403 (GET too); a request with a
                  loopback Host, or with none, passes; bound elsewhere the Host is not checked; --token and VV_TOKEN.
  P  parse        parse() returns what the version with the regexes returned: the test texts of this directory, the README's
                  examples and generated scripts (trailing commas, repeated spaces, colons, empty turns, Speaker 0, unicode);
                  each linear rule against its regex over every string of a small alphabet; a speaker number outside the
                  voices is now refused (the old code took Speaker 0 as the LAST voice and raised IndexError for a number
                  past the end). Timing at 16,000 spaces in one turn.
  N  no audio    render_batch's result loop (and save_row, where serve.py has it) is taken out of serve.py with `ast` and run with a stub
                  processor: a batch whose row 1 (or row 0, or every row) has no audio (None, which is what upstream returns for a row with no audio
                  chunks; also an empty tensor) still returns one result per row; that row's result has an "error" text, "out" None and
                  "audio_s" 0.0, and no file is written for it; the other rows are written and reported as before (same keys and values as the
                  version before the fix: the loop of that version is run on the same rows for the keys and values of a row with audio).
Run:  python tests/test_serve_requests.py
"""
import ast, http.client, importlib.util, io, itertools, json, os, random, re, socket, sys, tempfile, threading, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
SRC = open(os.path.join(ROOT, "examples", "serve.py"), encoding="utf-8").read(); TREE = ast.parse(SRC)

checks = {}
def check(k, ok, d=""):
    checks[k] = ok; print(f"{'PASS' if ok else 'FAIL'} {k}: {d}", flush=True)

# ---- the request-handling code of serve.py, without its model
FUNCS = {"gated", "confined", "confine", "_label", "_drop_tags", "_colons", "_commas", "parse", "_num", "check_job", "request_jobs",
         "request_priority", "is_loopback", "host_header_ok", "lead_setting"}
CLASSES = {"Refused", "Bad", "H"}
ASSIGNS = {"LAB", "FLAG", "_SPEAKER_N", "_NAME", "_WS", "MAX_BODY", "MAX_TEXT", "SOCKET_TIMEOUT", "GATE"}
SKIP_IMPORTS = {"torch", "settings", "vibevoice", "vibevoice_turbo"}
body, found = [], set()
for n in TREE.body:
    if isinstance(n, (ast.Import, ast.ImportFrom)):
        mods = [n.module] if isinstance(n, ast.ImportFrom) else [x.name for x in n.names]
        if not any(m.split(".")[0] in SKIP_IMPORTS for m in mods): body.append(n)
    elif isinstance(n, ast.FunctionDef) and n.name in FUNCS: body.append(n); found.add(n.name)
    elif isinstance(n, ast.ClassDef) and n.name in CLASSES: body.append(n); found.add(n.name)
    elif isinstance(n, ast.Assign):
        ids = {t.id for t in n.targets if isinstance(t, ast.Name)} | {e.id for t in n.targets if isinstance(t, ast.Tuple) for e in t.elts}
        if ids & ASSIGNS: body.append(n); found |= ids & ASSIGNS
missing = (FUNCS | CLASSES | ASSIGNS) - found
if missing: sys.exit(f"serve.py no longer defines {sorted(missing)}: update this test's extraction lists")

spec = importlib.util.spec_from_file_location("serve_settings", os.path.join(ROOT, "examples", "settings.py"))
settings = importlib.util.module_from_spec(spec); spec.loader.exec_module(settings)

tmp = tempfile.mkdtemp(); OUT, VOI, INN = (os.path.join(tmp, d) for d in ("out", "voices", "in"))
for d in (OUT, VOI, INN): os.makedirs(d)
with open(os.path.join(INN, "secret.txt"), "w") as f: f.write("API_KEY=abc123xyz\nsecond line\n")
with open(os.path.join(INN, "ok.txt"), "w") as f: f.write("Speaker 1: hello there\nSpeaker 2: and you\n")
with open(os.path.join(INN, "latin1.txt"), "wb") as f: f.write(b"Speaker 1: caf\xe9\n")
for v in ("a.wav", "b.wav"): open(os.path.join(VOI, v), "wb").write(b"RIFF")

class A: token = None; host = "127.0.0.1"; model = "stub"
class VR:
    @staticmethod
    def lead_mode(x):
        if x in ("strict", "off", True, False) or (isinstance(x, (int, float)) and not isinstance(x, bool)): return x
        raise ValueError(f"lead_limit {x!r} is not one of strict, off, a number")
RENDERED = []; BOOM = [False]
def render_batch(jobs):
    if BOOM[0]: raise RuntimeError("secret detail: key=hunter2")
    RENDERED.append(len(jobs)); P = [parse(j) for j in jobs]; return [{"ok": True, "turns": p[2]} for p in P]
def render(job): return render_batch([job])[0]
def quiet_print(*a, file=None, **k):   # the handler prints each result to stdout; only what it sends to a file (stderr) is kept
    if file is not None: print(*a, file=file, **k)
ns = dict(print=quiet_print, OUT_DIR=os.path.realpath(OUT), VOICES_DIR=os.path.realpath(VOI), IN_DIR=os.path.realpath(INN), a=A, vv_rollback=VR, settings=settings,
          render_batch=render_batch, render=render)
exec(compile(ast.Module(body=body, type_ignores=[]), "serve_extract", "exec"), ns)
parse, H = ns["parse"], ns["H"]; MAXB, MAXT = ns["MAX_BODY"], ns["MAX_TEXT"]

# ---- a real server on a random loopback port
from http.server import ThreadingHTTPServer
H.timeout = 1                                        # the stall test below; the shipped value is SOCKET_TIMEOUT
srv = ThreadingHTTPServer(("127.0.0.1", 0), H); PORT = srv.server_address[1]
threading.Thread(target=srv.serve_forever, daemon=True).start()
GOOD = {"out": "a.wav", "speakers": ["a.wav", "b.wav"], "text": "Speaker 1: hi there"}

def req(method, path, body=None, headers=None, raw=None, host=None):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=8); h = {"Content-Type": "application/json"}; h.update(headers or {})
    if method == "GET": h.pop("Content-Type")
    c.putrequest(method, path, skip_host=True); c.putheader("Host", host or f"127.0.0.1:{PORT}")
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    for k, v in h.items(): c.putheader(k, v)
    if data is not None: c.putheader("Content-Length", str(len(data)))
    c.endheaders(data)
    r = c.getresponse(); b = r.read().decode(); c.close(); return r.status, b
def post(path, body, **kw): return req("POST", path, body, **kw)
def j(**kw): return dict(GOOD, **kw)
def batch(jobs, **kw): return post("/batch", dict({"jobs": jobs}, **kw))
def status(r): return r[0]
def hdr_only(lines):
    """Send raw header lines (no body) and return the response status, or None if the server closed without one."""
    s = socket.create_connection(("127.0.0.1", PORT), timeout=6)
    try:
        s.sendall(("POST /render HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n" + "".join(l + "\r\n" for l in lines) + "\r\n").encode())
        d = s.recv(300).decode(errors="replace"); return int(d.split()[1]) if d.startswith("HTTP/") else None
    except OSError: return None
    finally: s.close()

# ---- L: limits
t0 = time.time(); st = hdr_only([f"Content-Length: {MAXB + 1}"])
check("L1 body over MAX_BODY: 413 without reading it", st == 413 and time.time() - t0 < 2, f"status {st} in {time.time()-t0:.2f}s (MAX_BODY {MAXB})")
check("L2 Content-Length -1: 400", hdr_only(["Content-Length: -1"]) == 400, "")
check("L3 Content-Length 'abc': 400", hdr_only(["Content-Length: abc"]) == 400, "")
s = socket.create_connection(("127.0.0.1", PORT), timeout=6)
s.sendall(b"POST /render HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: 100\r\n\r\n{}"); s.shutdown(socket.SHUT_WR)
d = s.recv(300).decode(errors="replace"); s.close()
check("L4 body shorter than Content-Length: 400", d.startswith("HTTP/") and d.split()[1] == "400", d[:20])
check("L5 invalid JSON: 400", status(post("/render", None, raw=b"{not json")) == 400, "")
check("L6 deeply nested JSON: 400, not a crash", status(post("/render", None, raw=b"[" * 200000)) == 400, "")
check("L7 body is a list, not an object: 403 as before", status(post("/render", None, raw=b"[1]")) == 403, "")
check("L8 more than settings.MAX_JOBS jobs: 400", status(batch([GOOD] * (settings.MAX_JOBS + 1))) == 400, f"MAX_JOBS {settings.MAX_JOBS}")
RENDERED.clear(); r = batch([GOOD] * settings.MAX_JOBS)
check("L9 exactly MAX_JOBS jobs: 200, one batch", status(r) == 200 and RENDERED == [settings.MAX_JOBS], f"{r[0]} {RENDERED}")
s = socket.create_connection(("127.0.0.1", PORT), timeout=6); t0 = time.time()
s.sendall(b"POST /render HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: 100\r\n\r\n{}")   # promised 100 bytes, sent 2, stays open
try: d = s.recv(300)
except socket.timeout: d = None
s.close()
check("L10 a stalled connection is dropped (no hang)", d is not None and time.time() - t0 < 5, f"closed after {time.time()-t0:.1f}s with timeout {H.timeout}s")
for pv, code in ((7, 200), ("3", 200), (-1000, 200), (1000, 200), ("x", 400), (10 ** 9, 400), (-10 ** 9, 400), (True, 400), (None, 400), (1e999, 400), ([1], 400)):
    check(f"L11 priority {pv!r}: {code}", status(post("/render", dict(GOOD, priority=pv))) == code, "")

# ---- R: routing and shape
for p, code in (("/health", 404), ("/anything/else", 404), ("/", 404), ("/render/", 404), ("/batch/x", 404), ("/render", 200), ("/render?x=1", 200)):
    RENDERED.clear(); r = post(p, GOOD)
    check(f"R1 POST {p}: {code}", status(r) == code and (code == 200 or not RENDERED), f"{r[0]}")
check("R2 POST /batch?x=1 is a batch", status(post("/batch?x=1", {"jobs": [GOOD]})) == 200, "")
for name, b in (("missing", {}), ("empty", {"jobs": []}), ("string", {"jobs": "abc"}), ("number", {"jobs": 5}), ("dict", {"jobs": {"a": 1}}),
                ("[1]", {"jobs": [1]}), ("[good, 5]", {"jobs": [GOOD, 5]}), ("[null]", {"jobs": [None]}), ("[[]]", {"jobs": [[]]})):
    check(f"R3 /batch jobs {name}: 400", status(post("/batch", b)) == 400, "")
check("R4 /render with {}: 403 as before", status(post("/render", {})) == 403, "")
for nm, spk, txt in (("Speaker 0", 0, "Speaker 0: hi"), ("Speaker 3 of 2 voices", 3, "Speaker 3: hi"), ("Speaker 999", 999, "Speaker 999: hi"),
                     ("a 5000-digit number", None, "Speaker " + "9" * 5000 + ": hi"), ("names past the voices", None, "A: x\nB: y\nC: z")):
    r = post("/render", j(text=txt, names=["A", "B", "C"]) if "names" in nm else j(text=txt))
    check(f"R5 {nm}: 400", status(r) == 400, r[1][:70])
check("R5 Speaker 2 of 2 voices: 200", status(post("/render", j(text="Speaker 2: hi"))) == 200, "")
check("R5 names map to voices 1..k: 200", status(post("/render", j(text="A: x\nB: y", names=["A", "B"]))) == 200, "")
for key, val, code in (("guards_off", "floor,ast", 400), ("guards_off", ["floor", "ast"], 200), ("guards_off", [], 200), ("guards_off", [1], 400), ("guards_off", {"a": 1}, 400),
                       ("names", "A", 400), ("names", [1], 400), ("names", ["A"], 200), ("text", 5, 400), ("text", ["Speaker 1: x"], 400),
                       ("seed", "x", 400), ("seed", True, 400), ("seed", 1.5, 400), ("seed", 5.0, 200), ("seed", float("inf"), 400), ("seed", "12", 400), ("seed", -1, 200), ("seed", 12345, 200), ("seed", 2 ** 70, 400)):
    check(f"R6 {key}={val!r}: {code}", status(post("/render", j(**{key: val}))) == code, "")
for key, val, extra, code in (("temperature", 0, {}, 400), ("temperature", -1, {}, 400), ("temperature", 0.8, {}, 200), ("temperature", 5, {}, 200), ("temperature", 5.1, {}, 400),
                              ("temperature", "0.8", {}, 400), ("temperature", True, {}, 400), ("temperature", 0, {"do_sample": False}, 200), ("temperature", None, {}, 200),
                              ("top_p", 0, {}, 400), ("top_p", 1.5, {}, 400), ("top_p", 0.95, {}, 200), ("top_p", 1, {}, 200), ("top_p", 1.5, {"do_sample": False}, 200),
                              ("cfg", -1, {}, 400), ("cfg", 1e9, {}, 400), ("cfg", 10 ** 400, {}, 400), ("cfg", "x", {}, 400), ("cfg", True, {}, 400), ("cfg", 1.3, {}, 200), ("cfg", 0, {}, 200)):
    check(f"R7 {key}={val!r} {extra or ''}: {code}", status(post("/render", j(**{key: val}, **extra))) == code, "")
for raw, nm in ((b'{"out":"a.wav","speakers":["a.wav"],"text":"Speaker 1: x","temperature":NaN}', "NaN"), (b'{"out":"a.wav","speakers":["a.wav"],"text":"Speaker 1: x","cfg":Infinity}', "Infinity")):
    check(f"R7 JSON {nm}: 400", status(post("/render", None, raw=raw)) == 400, "")
check("R8 sampling numbers are read from the first job only (a bad one in job 2 renders as before)",
      status(batch([GOOD, dict(GOOD, temperature="bad", guards_off="x")])) == 200, "")
check("R9 batch-level guards_off string: 400", status(batch([GOOD], guards_off="floor")) == 400, "")
check("R10 a bad lead_limit: 400 with its message", (lambda r: r[0] == 400 and "lead_limit" in r[1])(post("/render", j(lead_limit="bogus"))), "")

# ---- a pipeline-shaped batch (a book pipeline's adapter): script files, names S1..S4, extra fields the server ignores
for k in range(8):
    with open(os.path.join(INN, f"seg{k}.txt"), "w") as f: f.write("S1: Hello there, friend.\nS2: And you, as well:\nS3: Quiet now.\nS4: Yes,\n")
def pipeline_job(k, nspk):
    return {"script": f"seg{k}.txt", "names": ["S1", "S2", "S3", "S4"][:max(nspk, 1)] if nspk < 4 else ["S1", "S2", "S3", "S4"], "speakers": ["a.wav", "b.wav", "a.wav", "b.wav"][:nspk],
            "out": f"seg{k}.wav", "seed": 529139 + k, "voices": ["narrator", "x"], "fx": [["reverb", "0.2"], ["gain", "-3"]], "system_prompt": "ignored by the server"}
for pr in (5, 6):
    for go in (None, ["gap"], ["gap", "floor", "ast"]):
        pb = {"jobs": [pipeline_job(k, 4) for k in range(8)], "autocorrect": True, "heal": True, "priority": pr, "unknown_top_level": {"a": 1}}
        if go is not None: pb["guards_off"] = go
        RENDERED.clear(); r = post("/batch", pb)
        check(f"Q1 pipeline batch of 8 (priority {pr}, guards_off {go}): 200, one batch of 8, unknown fields ignored", r[0] == 200 and RENDERED == [8], f"{r[0]} {RENDERED} {r[1][:80]}")
for nspk in (1, 2, 3):
    pb = {"jobs": [dict(pipeline_job(k, nspk), script="seg0.txt", names=["S1"]) for k in range(8)], "autocorrect": True, "heal": True, "priority": 5}
    # a script that uses only S1 with 1 to 3 voices
    with open(os.path.join(INN, "seg0.txt"), "w") as f: f.write("S1: Hello there, friend.\n")
    check(f"Q2 pipeline batch, {nspk} voice(s) and names [S1]: 200", status(post("/batch", pb)) == 200, "")
check("Q3 the shipped settings are inside the number ranges (7 steps, cfg 1.3, temperature 0.8, top_p 0.95, priority 5)",
      status(post("/render", j(cfg=settings.CFG, temperature=settings.TEMPERATURE, top_p=settings.TOP_P, priority=5))) == 200 and 1 <= settings.STEPS <= 200, "")
check("Q4 sensible user changes stay valid (cfg 3, temperature 1.2, top_p 0.5, priority 0 and 100)",
      all(status(post("/render", j(**kw))) == 200 for kw in ({"cfg": 3}, {"temperature": 1.2}, {"top_p": 0.5}, {"priority": 0}, {"priority": 100})), "")
check("Q5 the jobs-per-batch cap default is at least 16", settings.MAX_JOBS >= 16, f"MAX_JOBS {settings.MAX_JOBS}")

# ---- E: errors
BOOM[0] = True; old_err = sys.stderr; sys.stderr = io.StringIO(); r = post("/render", GOOD); logged = sys.stderr.getvalue(); sys.stderr = old_err; BOOM[0] = False
check("E1 an internal error: 500 with a fixed body", r[0] == 500 and "secret detail" not in r[1] and "RuntimeError" not in r[1] and json.loads(r[1]).get("error"), r[1])
check("E2 the detail is in the server's log", "secret detail" in logged and "Traceback" in logged, f"{len(logged)} chars logged")
r = post("/render", dict(GOOD, text=None, script="secret.txt"))
check("E3 a script's content is not sent back (text before any label): 400, no content", r[0] == 400 and "API_KEY" not in r[1] and "abc123" not in r[1], r[1])
check("E4 a script inside --in-dir renders", status(post("/render", dict(GOOD, text=None, script="ok.txt"))) == 200, "")
check("E5 a missing script file: 400", status(post("/render", dict(GOOD, text=None, script="nope.txt"))) == 400, "")
check("E6 a script that is not UTF-8: 400", status(post("/render", dict(GOOD, text=None, script="latin1.txt"))) == 400, "")
check("E7 a script outside --in-dir: 403", status(post("/render", dict(GOOD, text=None, script="../voices/a.wav"))) == 403, "")
for key, val in (("out", "foo\x00.wav"), ("speakers", ["a\x00.wav"]), ("script", "a\x00.txt")):
    r = post("/render", dict(GOOD, **{key: val}, **({"text": None} if key == "script" else {})))
    check(f"E8 null byte in {key}: 403", r[0] == 403, r[1][:60])
fn = next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == "parse")
opens = [c for c in ast.walk(fn) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id == "open"]
in_with = [c for w in ast.walk(fn) if isinstance(w, ast.With) for it in w.items for c in ast.walk(it.context_expr) if c in opens]
check("E9 parse() reads the script inside a `with`", len(opens) == 1 and len(in_with) == 1, f"{len(opens)} open() call(s), {len(in_with)} in a with")

# ---- H: Host header and token
def hostreq(host, path="/render", method="POST"):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=8); c.putrequest(method, path, skip_host=True)
    if host is not None: c.putheader("Host", host)
    data = json.dumps(GOOD).encode()
    if method == "POST": c.putheader("Content-Type", "application/json"); c.putheader("Content-Length", str(len(data)))
    c.endheaders(data if method == "POST" else None); r = c.getresponse(); r.read(); c.close(); return r.status
for h, code in ((f"localhost:{PORT}", 200), (f"127.0.0.1:{PORT}", 200), ("127.0.0.1", 200), (f"[::1]:{PORT}", 200), ("127.0.0.2:80", 200), ("LOCALHOST", 200),
                (f"attacker.example:{PORT}", 403), ("attacker.example", 403), (f"127.0.0.1.attacker.example:{PORT}", 403), ("localhost.attacker.example", 403),
                ("", 403), ("[", 403), ("0.0.0.0:8000", 403), ("10.0.0.5", 403), (None, 200)):
    check(f"H1 bound to loopback, POST with Host {h!r}: {code}", hostreq(h) == code, "")
check("H2 GET with a foreign Host: 403", hostreq("attacker.example", "/health", "GET") == 403, "")
check("H2 GET with a loopback Host: 200", hostreq("localhost", "/health", "GET") == 200, "")
A.host = "0.0.0.0"
check("H3 bound to 0.0.0.0: the Host is not checked", hostreq("attacker.example") == 200, ""); A.host = "127.0.0.1"
A.token = "s3cret"
check("H4 token set, none sent: 401", status(post("/render", GOOD)) == 401, "")
check("H4 token set, right token: 200", status(post("/render", GOOD, headers={"Authorization": "Bearer s3cret"})) == 200, "")
check("H4 token set, wrong token: 401", status(post("/render", GOOD, headers={"Authorization": "Bearer nope"})) == 401, "")
check("H4 token set, bad Host and right token: 403", status(post("/render", GOOD, headers={"Authorization": "Bearer s3cret"}, host="attacker.example")) == 403, "")
A.token = None
# the argument handling, run as serve.py runs it (the model-free statements from `ap = argparse...` to the --steps check)
i0 = next(k for k, n in enumerate(TREE.body) if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "ap")
i1 = next(k for k, n in enumerate(TREE.body) if isinstance(n, ast.If) and "a.steps" in ast.unparse(n))   # the statements after parse_args: a.token, the --steps range
argsrc = ast.Module(body=TREE.body[i0:i1 + 1], type_ignores=[])
def run_args(argv, env):
    old = (sys.argv, dict(os.environ), sys.stderr); sys.argv = ["serve.py", "--out-dir", OUT, "--voices-dir", VOI] + argv
    os.environ.pop("VV_TOKEN", None); os.environ.update(env); sys.stderr = io.StringIO()   # argparse prints its usage to stderr on an error
    try:
        g = dict(argparse=__import__("argparse"), os=os, settings=settings, vv_fast=type("F", (), {"WEIGHT_MODES": ("auto", "standard", "best")}))
        exec(compile(argsrc, "serve_args", "exec"), g); return g["a"].token
    except SystemExit as e: return f"exit {e.code}"
    finally: sys.argv = old[0]; os.environ.clear(); os.environ.update(old[1]); sys.stderr = old[2]
check("H5 no token anywhere: None", run_args([], {}) is None, "")
check("H5 VV_TOKEN alone is the token", run_args([], {"VV_TOKEN": "fromenv"}) == "fromenv", "")
check("H5 --token alone is the token", run_args(["--token", "fromarg"], {}) == "fromarg", "")
check("H5 --token wins over VV_TOKEN", run_args(["--token", "fromarg"], {"VV_TOKEN": "fromenv"}) == "fromarg", "")
check("H5 an empty VV_TOKEN is no token", run_args([], {"VV_TOKEN": ""}) is None, "")
check("H6 --steps outside 1..200 stops the start", all(str(run_args(["--steps", s], {})).startswith("exit") for s in ("0", "-3", "201")) and run_args(["--steps", "7"], {}) is None, "")

# ---- P: parse equals the version with the regexes
def ref_parse(job):
    """examples/serve.py's parse() as it was with regexes (the rules are the same lines; the checks on speaker numbers are left out)."""
    names = {n.upper(): str(i + 1) for i, n in enumerate(job.get("names") or [])}; spk = job["speakers"]; turns = []
    if job.get("text") is not None: lines = job["text"].splitlines()
    else:
        with open(job["_script"], encoding="utf-8") as f: lines = f.read().split("\n")   # the old code iterated the file: split on \n
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or re.fullmatch(r"\[[^\]]*\]", line): continue
        m = ns["LAB"].match(line)
        if m and (m.group(1) or m.group(2).upper() in names): turns.append([m.group(1) or names[m.group(2).upper()], m.group(3)])
        elif turns: turns[-1][1] += " " + line
        else: raise ValueError("text before any speaker label")
    for t in turns: t[1] = re.sub(r"\[[^\]]*\]\s*", "", t[1]).replace("’", "'")
    for t in turns: t[1] = re.sub(r"(?<!\d)\s*:+\s*|\s*:+\s*(?!\d)", " - ", re.sub(r"\s*:+\s*$", "", t[1].strip()))
    for t in turns: t[1] = re.sub(r"(?<=[?!…—-])\s*,+\s*$", "", t[1].strip())
    for t in turns: t[1] = re.sub(r"[\s.]*,+\s*$", ".", t[1])
    turns = [t for t in turns if re.search(r"\w", t[1])]; order = sorted({n for n, _ in turns}, key=int)
    voices = [spk[int(n) - 1] for n in order]; renum = {n: str(i + 1) for i, n in enumerate(order)}
    full = "\n".join(f"Speaker {renum[n]}: {t.strip()}" for n, t in turns)
    return full, voices, len(turns)

SPK = [f"/v/{c}.wav" for c in "abcdefghij"]
def compare(job):
    """('same' | 'speaker number refused' | 'both refuse' | description of the difference)"""
    job = dict(job, speakers=SPK[:job.get("k", 3)]); job.pop("k", None)
    try: old = ref_parse(dict(job))
    except ValueError: old = "refused"
    except IndexError: old = "index"
    try: new = parse(dict(job))
    except ns["Bad"]: new = "refused"
    if old == new: return "both refuse" if old == "refused" else "same"
    if new == "refused" and old == "index": return "speaker number refused"
    if new == "refused":   # the old code took Speaker 0 (or 00...) as the last voice, index -1, and ran
        zero = any(int(x) == 0 for x in re.findall(r"(?i)speaker\s+(\d+)\s*:", job.get("text") or ""))
        return "speaker number refused" if zero else f"new refuses, old gave {old!r}"
    return f"old {old!r} new {new!r}"

corpus = []
common = importlib.util.spec_from_file_location("common", os.path.join(HERE, "common.py")); cm = importlib.util.module_from_spec(common)
sys.path.insert(0, HERE); common.loader.exec_module(cm)
for nm in ("SHORT", "MED", "DIALOG"):
    if hasattr(cm, nm): corpus.append((f"tests/common.py {nm}", getattr(cm, nm)))
with open(os.path.join(HERE, "sample_jobs.json")) as f:
    for k, jb in enumerate(json.load(f)): corpus.append((f"tests/sample_jobs.json #{k}", jb.get("text", "")))
for fn_ in sorted(os.listdir(HERE)):   # every script-looking string in the other tests
    if fn_.endswith(".py") and fn_ != os.path.basename(__file__):
        for lit in re.findall(r'"(Speaker \d+:[^"\n]{0,400})"', open(os.path.join(HERE, fn_), encoding="utf-8").read()): corpus.append((f"tests/{fn_}", lit))
readme = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
for k, m in enumerate(re.finditer(r"Speaker \d+:[^\n\"']*", readme)): corpus.append((f"README #{k}", m.group(0)))
for k, m in enumerate(re.finditer(r'"text":\s*"((?:[^"\\]|\\.)*)"', readme)): corpus.append((f"README json text #{k}", json.loads('"' + m.group(1) + '"')))
check("P0 a corpus was found in tests/ and the README", len(corpus) >= 20, f"{len(corpus)} texts")
bad = [(nm, r) for nm, t in corpus for r in [compare({"text": t, "k": 3})] if r not in ("same", "both refuse", "speaker number refused")]
check("P1 tests/ and README texts: same result as the regex version", not bad, f"{len(corpus)} texts, differences: {bad[:3]}")

rnd = random.Random(7)
PIECES = ["Speaker 1:", "Speaker 2:", "Speaker 3:", "Speaker 0:", "Speaker  2 :", "SPEAKER 1:", "Ann:", "Bob :", "Ann Lee:", "hello", "hello,", "hello ,", "Really?,", "Really? ,", "Wait —,", "etc.,", "etc. ,", "so...,,", ",", ",,", " , ", "a:b", "3:00", "3 :00", "3: 00", "2:1", "Note:", "Note :", ": x", "x :", "x::", "x : :", "[stage]", "text [aside] more", "[a][b]", "[open", "close]", "# comment", "", "  ", "\t", "ünï: cödé", "日本語、です,", "é:ß", "’quoted’", "x" * 3, "9", "9 : 9", "9:", ":9", "ſpeaker 1:", "Kelvin: x", "٣:٤", "a : b", "a b", "a\x0bb", "end,　", "A , B,", " . , ", ". ,", ",.", ".,", "—,", "- ,", "…,", "?!,", "a ?,", "a ? ,", "a!\t,\t"]
SEPS = [" ", "  ", "", "\n", " \n", "\n\n", "  \n  ", "\r\n", "\t", "\n# note\n", "\n[tag]\n"]
gen = []
for _ in range(4000):
    n = rnd.randint(1, 7); gen.append(rnd.choice(["Speaker 1:", "Speaker 2:", "Ann:"]) + " " + "".join(rnd.choice(PIECES) + rnd.choice(SEPS) for _ in range(n)))   # a label first, so most reach the rules
res = {}
for t in gen:
    for names in (None, ["Ann", "Bob"]):
        r = compare({"text": t, "names": names, "k": rnd.randint(1, 4)}); res[r.split(",")[0][:60]] = res.get(r.split(",")[0][:60], 0) + 1
diffs = {k: v for k, v in res.items() if k not in ("same", "both refuse", "speaker number refused")}
check("P2 4000 generated scripts x 2 (with and without names): same result as the regex version", not diffs, f"{sum(res.values())} compared: " + ", ".join(f"{k} {v}" for k, v in sorted(res.items()) if k in ("same", "both refuse", "speaker number refused")) + (f"; DIFFERENCES {list(diffs.items())[:3]}" if diffs else ""))
sc = {k: compare({"text": t, "k": 3}) for k, t in (("Speaker 0", "Speaker 0: hi"), ("past end", "Speaker 4: hi"), ("in range", "Speaker 3: hi"))}
check("P3 speaker numbers: in range same, 0 and past the end refused", sc == {"Speaker 0": "speaker number refused", "past end": "speaker number refused", "in range": "same"}, str(sc))

# each linear rule against its regex, over every string of a small alphabet and over single characters of every kind
C1 = lambda t: re.sub(r"(?<=[?!…—-])\s*,+\s*$", "", t.strip()); C2 = lambda t: re.sub(r"[\s.]*,+\s*$", ".", t)
REF = {"_colons": lambda t: re.sub(r"(?<!\d)\s*:+\s*|\s*:+\s*(?!\d)", " - ", re.sub(r"\s*:+\s*$", "", t.strip())),
       "_commas": lambda t: C2(C1(t.strip())), "_drop_tags": lambda t: re.sub(r"\[[^\]]*\]\s*", "", t)}
ALPHA = {"_colons": [" ", ":", "3", "a", "\t", " ", "٣"], "_commas": [" ", ",", ".", "a", "?", "—", "-", "\t", "…"], "_drop_tags": [" ", "[", "]", "a", "\n", "\t"]}
LEN = {"_colons": 7, "_commas": 6, "_drop_tags": 7}
for fnm in ("_colons", "_commas", "_drop_tags"):
    f = ns[fnm]; n = 0; badx = []
    for L in range(LEN[fnm] + 1):
        for tup in itertools.product(ALPHA[fnm], repeat=L):
            t = "".join(tup); n += 1
            if f(t) != REF[fnm](t): badx.append(t)
            if len(badx) >= 3: break
    check(f"P4 {fnm}: every string of length <= {LEN[fnm]} over {len(ALPHA[fnm])} characters", not badx, f"{n} strings, first differences: {[(t, f(t), REF[fnm](t)) for t in badx[:2]]}")
LABEL_ALPHA = ["S", "p", " ", ":", "1", "x", "\t", "_", "ſ", "K", "٣", "é"]
n = 0; badx = []
for L in range(7):
    for tup in itertools.product(LABEL_ALPHA, repeat=L):
        t = "".join(tup).strip(); n += 1; m = ns["LAB"].match(t); new = ns["_label"](t)
        if (None if m is None else (m.group(1), m.group(2), m.group(3))) != new: badx.append(t)
check("P4 _label: every string of length <= 6 over 12 characters equals LAB.match", not badx, f"{n} strings, first differences {badx[:3]}")
n = 0; badx = []
for pre in ("Speaker", "speaker", "SPEAKER", "ſpeaker", "Ann", "A", "Ann Lee", "Speaker 1", "Speaker x"):
    for gap in ("", " ", "  ", "\t", " \t ", " ", "　"):
        for suf in (":", ": ", ":x", ": x: y", "  :  z", ":\t", "::", " :: "):
            for mid in ("", " 1", "1", " 12", " ٣", "  7  "):
                t = (pre + mid + gap + suf).strip(); n += 1; m = ns["LAB"].match(t); new = ns["_label"](t)
                if (None if m is None else (m.group(1), m.group(2), m.group(3))) != new: badx.append(t)
check("P4 _label: label shapes (Speaker N, names, Unicode spaces and digits)", not badx, f"{n} strings, first differences {badx[:3]}")
n = 0; badc = []
for cp in range(0x110000):
    ch = chr(cp)
    if (re.match(r"\s", ch) is not None) != ch.isspace() or (re.match(r"\d", ch) is not None) != ch.isdecimal(): badc.append(hex(cp))
check("P5 the linear rules rely on str.isspace() == \\s and str.isdecimal() == \\d: true for every code point", not badc, f"first differences {badc[:3]}")

# timing at 16,000 spaces in one turn, and the same at 200,000 characters (MAX_TEXT)
for N in (16000, 100000):
    job = {"text": "Speaker 1: a" + " " * N + "b", "speakers": ["s"]}; t0 = time.time(); out = parse(job); dt = time.time() - t0
    check(f"P6 parse() of one turn with {N} spaces", dt < 2.0 and out[2] == 1, f"{dt:.3f} s (the regex version took 9.8 s at 16,000)")
for nm, txt in (("colons", "Speaker 1: " + "a : " * 40000), ("commas", "Speaker 1: " + "a, " * 60000 + ","), ("brackets", "Speaker 1: " + "[" * 150000),
                ("labels", "Speaker 1: x\n" + "a" + " " * 100000), ("many short lines", "Speaker 1: x\n" + "y\n" * 90000)):
    t0 = time.time(); parse({"text": txt, "speakers": ["s"]}); dt = time.time() - t0
    check(f"P7 parse() of a {len(txt)}-character script of {nm}", dt < 3.0, f"{dt:.3f} s")
check("P8 a script over MAX_TEXT characters: 400; one of exactly MAX_TEXT: 200",
      status(post("/render", dict(GOOD, text="Speaker 1: " + "a" * MAXT))) == 400 and status(post("/render", dict(GOOD, text="Speaker 1: " + "a" * (MAXT - 11)))) == 200, f"MAX_TEXT {MAXT}")

# ---- N: a row with no audio (the result loop of render_batch, extracted with ast; a stub processor writes a file per saved row)
class Aud:   # a stand-in for the audio tensor of a row: .shape[-1] samples (also .numel())
    def __init__(self, n): self.shape = (n,); self._n = n
    def numel(self): return self._n
class StubProc:
    saved = []
    def save_audio(self, sp, output_path=None):
        if sp is None: raise AttributeError("'NoneType' object has no attribute 'shape'")   # what the real processor's save_audio does with None
        with open(output_path, "wb") as f: f.write(b"RIFFstub")
        self.saved.append(output_path)
_rb = next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == "render_batch")
_loop = next(n for n in ast.walk(_rb) if isinstance(n, ast.For) and "zip(jobs, P, sps)" in ast.unparse(n.iter))
_fn = ast.FunctionDef(name="result_loop", args=ast.arguments(posonlyargs=[], args=[ast.arg(x) for x in ("jobs", "P", "sps", "gen_s", "heal_s", "ac", "rep", "tl", "capped", "row_seed", "rows_on", "seed")], kwonlyargs=[], kw_defaults=[], defaults=[]),
                      body=[ast.parse("res = []").body[0], _loop, ast.parse("return res").body[0]], decorator_list=[])
_ns = dict(os=os, proc=StubProc(), print=quiet_print, settings=settings)
_sr = next((n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == "save_row"), None)
_mod = ast.Module([n for n in (_sr, _fn) if n is not None], type_ignores=[]); ast.fix_missing_locations(_mod)
exec(compile(_mod, "serve_result_loop", "exec"), _ns)
def run_loop(auds, tag):
    jobs = [{"out": f"{tag}_{i}.wav", "_out": os.path.join(OUT, f"{tag}_{i}.wav")} for i in range(len(auds))]
    P = [(f"Speaker 1: row {i} words here", ["v"], 1) for i in range(len(auds))]; n = len(auds)
    res = _ns["result_loop"](jobs, P, auds, 1.0, [0.0] * n, False, [None] * n, [{"held": 0}] * n, [False] * n, list(range(5, 5 + n)), True, 99)
    return jobs, res
def exists(tag, i): return os.path.exists(os.path.join(OUT, f"{tag}_{i}.wav"))
KEYS = {"turns", "words", "render_s", "audio_s", "out", "tail", "capped", "seed"}
jobs_, res = run_loop([Aud(48000), Aud(72000)], "n0")
print("N0 results JSON:", json.dumps(res), flush=True)
check("N0 rows with audio: result keys and values as before the fix", [set(r) for r in res] == [KEYS, KEYS] and [(r["audio_s"], r["out"], r["seed"], r["turns"], r["words"], r["render_s"]) for r in res] == [(2.0, "n0_0.wav", 5, 1, 6, 1.0), (3.0, "n0_1.wav", 6, 1, 6, 1.0)] and exists("n0", 0) and exists("n0", 1), str(res))
try: jobs_, res = run_loop([Aud(48000), None], "n1"); err = None
except Exception as e: res, err = None, f"{type(e).__name__}: {e}"
check("N1 a batch whose row 1 has no audio (None) returns normally", err is None, str(err))
if res is not None:
    check("N1 one result per row", len(res) == 2, str(len(res)))
    check("N1 row 1: \"error\" text, \"out\" None, \"audio_s\" 0.0", isinstance(res[1].get("error"), str) and res[1]["error"] and res[1]["out"] is None and res[1]["audio_s"] == 0.0, str(res[1]))
    check("N1 row 1: no file written", not exists("n1", 1), "")
    check("N1 row 0: written, same keys and values as a row with audio (no \"error\" key)", set(res[0]) == KEYS and res[0]["audio_s"] == 2.0 and res[0]["out"] == "n1_0.wav" and exists("n1", 0), str(res[0]))
    check("N1 row 1 keeps its other fields (turns, words, seed, tail, capped)", all(k in res[1] for k in ("turns", "words", "tail", "capped", "seed")) and res[1]["seed"] == 6, str(res[1]))
try: jobs_, res = run_loop([None, Aud(24000)], "n2"); err = None
except Exception as e: res, err = None, f"{type(e).__name__}: {e}"
check("N2 row 0 has no audio: returns normally; row 0 error and no file; row 1 written", err is None and res is not None and len(res) == 2 and bool(res[0].get("error")) and res[0]["out"] is None and res[0]["audio_s"] == 0.0 and not exists("n2", 0) and res[1]["out"] == "n2_1.wav" and exists("n2", 1), str(err or res))
try: jobs_, res = run_loop([None, None, Aud(24000)], "n3"); err = None
except Exception as e: res, err = None, f"{type(e).__name__}: {e}"
check("N3 two of three rows have no audio: three results, the third written", err is None and res is not None and len(res) == 3 and [bool(r.get("error")) for r in res] == [True, True, False] and not exists("n3", 0) and not exists("n3", 1) and exists("n3", 2), str(err or res))
try: jobs_, res = run_loop([Aud(0), Aud(24000)], "n4"); err = None
except Exception as e: res, err = None, f"{type(e).__name__}: {e}"
check("N4 an empty tensor (0 samples) is treated as no audio, no file", err is None and res is not None and bool(res[0].get("error")) and res[0]["audio_s"] == 0.0 and res[0]["out"] is None and not exists("n4", 0) and exists("n4", 1), str(err or res))

# N5/N6: a file already at the no-audio job's "out" path (it is removed; if the removal fails with an OSError the call still returns every result, and the error text says so)
def run_loop_stale(auds, tag, stale):
    jobs = [{"out": f"{tag}_{i}.wav", "_out": os.path.join(OUT, f"{tag}_{i}.wav")} for i in range(len(auds))]
    for i in stale:
        if os.path.exists(jobs[i]["_out"]) and os.path.isdir(jobs[i]["_out"]): continue
        with open(jobs[i]["_out"], "wb") as f: f.write(b"OLDTAKE")
    n = len(auds); P = [(f"Speaker 1: row {i} words here", ["v"], 1) for i in range(n)]
    return jobs, _ns["result_loop"](jobs, P, auds, 1.0, [0.0] * n, False, [None] * n, [{"held": 0}] * n, [False] * n, list(range(5, 5 + n)), True, 99)
try: jobs_, res = run_loop_stale([Aud(24000), None], "n5", [1]); err = None
except Exception as e: res, err = None, f"{type(e).__name__}: {e}"
check("N5 no-audio row 1 with an older file at its path: the older file is removed, row 1 has the error and out None, row 0 is written", err is None and res is not None and not exists("n5", 1) and bool(res[1].get("error")) and res[1]["out"] is None and exists("n5", 0), str(err or res[1]))
os.makedirs(os.path.join(OUT, "n6_1.wav"), exist_ok=True)   # a path that cannot be removed with os.remove (a directory): an OSError that is not FileNotFoundError
try: jobs_, res = run_loop_stale([Aud(24000), None, Aud(24000)], "n6", [1]); err = None
except Exception as e: res, err = None, f"{type(e).__name__}: {e}"
check("N6 the older file cannot be removed (OSError): all 3 results returned, row 1's error says the older file could not be removed, the other rows written", err is None and res is not None and len(res) == 3 and "could not be removed" in str(res[1].get("error", "")) and res[1]["out"] is None and res[1]["audio_s"] == 0.0 and exists("n6", 0) and exists("n6", 2), str(err or res[1]))

srv.shutdown()
fails = [k for k, v in checks.items() if not v]
print(f"\n{len(checks) - len(fails)} PASS, {len(fails)} FAIL of {len(checks)} checks", flush=True)
if fails: print("FAILED: " + "; ".join(fails)); sys.exit(1)
