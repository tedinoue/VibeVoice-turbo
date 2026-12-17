#!/usr/bin/env python
"""serve.py: an example HTTP render server for VibeVoice with the VibeVoice-turbo speedups and the live rollback guard.

The model stays loaded in one process, so a render does not pay the model load. One generate call at a time (one model,
one GPU stream); waiting requests go lowest "priority" first, then in arrival order. A call already running is never interrupted.

  python examples/serve.py --out-dir DIR --voices-dir DIR [--in-dir DIR] [--token SECRET] [--host 127.0.0.1] [--port 8000]
                           [--model vibevoice/VibeVoice-7B] [--steps 7]

POST /render  {"script": path or "text": str, "names": [...], "speakers": [wav per speaker, in order], "out": path, "seed": 1234}
  -> {"turns", "words", "render_s", "audio_s", "out", "guard", "tail", "capped", "seed"}, plus "error" when the model produced no
  audio (then "out" is null and "audio_s" 0.0; see /batch). The HTTP status is 200 in both cases: check "error".
POST /batch   {"jobs": [job, ...], "priority": 5, "autocorrect": bool, "heal": bool, "ast": bool, "guards_off": [...], "voice_floor": bool, "lead_limit": "strict" | "off" | dB}
  -> [result, ...]: all jobs in ONE generate call. One cfg and sampling setting per batch (the first job's); with row seeds on
  (settings.ROW_SEEDS) each job keeps its own seed. A job the model produced no audio for gets its own result with an "error"
  text, "out": null and "audio_s": 0.0; no file is written for it, and a file already at its "out" path is removed, so an older take
  cannot be read as this one. The other jobs of the batch are saved and returned as usual. Check "error" in each result.
GET  /health

Script: one turn per line, "Speaker N: text" or, with "names", "NAME: text" (names map to speakers 1..k in order). A line without
a label continues the turn above; blank lines, '#' lines and bare [tag] lines are skipped; [tags] inside a line are dropped.
Decoding and guard defaults live in settings.py. Each result's "guard" is the rollback guard's report:
{"status": "clean" | "unresolved" | "error", "issues": [{t0, t1, rule, fixed}], ...}. The engine never re-rolls by itself:
the caller decides what to do with an unresolved or stopped take.

VV_DET=1 turns on PyTorch's deterministic mode (a seed then repeats a take bit for bit at the same batch shape; slower).
Needs upstream `vibevoice` installed; this file puts the repository root on sys.path to import `vibevoice_turbo`.

Safety. The request names files on the server, so the server confines them:
  - "out" is written only inside --out-dir (required); "speakers" wavs are read only inside --voices-dir (required);
    "script" is read only inside --in-dir (without --in-dir, send "text").
    A relative path is taken relative to that directory; a path that resolves outside it (.., an absolute path elsewhere,
    a symlink out) is refused with 403.
  - A POST must have Content-Type: application/json (else 415). A web page cannot send that cross-site without a CORS
    preflight, which this server never answers, so a page open in your browser cannot drive it. Bound to a loopback address,
    the server also refuses (403) a request whose Host header is not a loopback name, so a page cannot reach it through
    a DNS name that it re-points at 127.0.0.1.
  - --token SECRET (or the environment variable VV_TOKEN, which keeps it out of the process list): every request must then
    carry the header "Authorization: Bearer SECRET" (else 401).
  - Limits: a body over MAX_BODY bytes is refused (413); a batch over settings.MAX_JOBS jobs, a script over MAX_TEXT characters, a job
    of the wrong shape and a number out of range are refused (400) with a short message before anything runs; a connection that
    stalls for SOCKET_TIMEOUT seconds is dropped; POST goes only to /render and /batch (else 404). An internal error returns a
    fixed 500 body; its detail goes to the server's own log.
  - It binds to 127.0.0.1 by default. It is an example, not a hardened service: do not expose it to an untrusted network.
"""
import argparse, hmac, ipaddress, json, math, os, re, socket, sys, time, threading, traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit
if os.environ.get("VV_DET") == "1": os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # before torch is imported
import torch
if os.environ.get("VV_DET") == "1":
    torch.use_deterministic_algorithms(True, warn_only=True); torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    print("VV_DET=1: deterministic algorithms on", flush=True)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from vibevoice.modular.modeling_vibevoice_inference import VibeVoiceForConditionalGenerationInference
from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor
from vibevoice_turbo import vv_fast, vv_voicecache, vv_rollback
import settings

ap = argparse.ArgumentParser(description="VibeVoice-turbo example render server")
ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--model", default=os.environ.get("VV_MODEL", "vibevoice/VibeVoice-7B"))
ap.add_argument("--steps", type=int, default=settings.STEPS)
ap.add_argument("--out-dir", required=True, help="directory that every job's \"out\" path must resolve inside")
ap.add_argument("--voices-dir", required=True, help="directory that every \"speakers\" wav path must resolve inside")
ap.add_argument("--in-dir", help="directory that every job's \"script\" path must resolve inside (default: \"script\" is refused)")
ap.add_argument("--weights", default=settings.WEIGHTS, choices=vv_fast.WEIGHT_MODES, help="weight precision: auto (standard where the GPU can run it, else best), standard (8-bit FP8 for the LLM and the diffusion-head trunk, Triton; frees the bf16 weights; needs compute capability 8.9 or newer) or best (bf16); default: settings.WEIGHTS")
ap.add_argument("--token", help="if set, every request must send the header 'Authorization: Bearer TOKEN' (the environment variable VV_TOKEN does the same and keeps the token out of the process list)")
a = ap.parse_args()
a.token = a.token or os.environ.get("VV_TOKEN") or None
if not 1 <= a.steps <= 200: ap.error("--steps must be between 1 and 200")
if a.weights == "standard" and not vv_fast.w8_supported()[0]:   # fail before the model loads
    sys.exit(f"--weights standard: standard weights cannot run here (they need an NVIDIA GPU with FP8 e4m3 support in Triton, compute capability 8.9 or newer): {vv_fast.w8_supported()[1]}. Use --weights best (settings.WEIGHTS = \"best\") to run in bf16.")
OUT_DIR = os.path.realpath(a.out_dir); VOICES_DIR = os.path.realpath(a.voices_dir); IN_DIR = os.path.realpath(a.in_dir) if a.in_dir else None
os.makedirs(OUT_DIR, exist_ok=True)
if IN_DIR and not os.path.isdir(IN_DIR): sys.exit(f"--in-dir {a.in_dir}: not a directory")
if not os.path.isdir(VOICES_DIR): sys.exit(f"--voices-dir {a.voices_dir}: not a directory")
t0 = time.time(); proc = VibeVoiceProcessor.from_pretrained(a.model)
model = VibeVoiceForConditionalGenerationInference.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
model.eval(); model.set_ddpm_inference_steps(num_steps=a.steps); print(f"loaded in {time.time()-t0:.0f}s", flush=True)
# The five speedups (each can be left out on its own; see README): few-row LM head, voice cache (run the converter
# `python -m vibevoice_turbo.vv_voicecache build VOICE_DIR` first; a miss encodes live and saves), GQA-folded attention,
# merged CFG pass with the preallocated KV slab.
vv_fast.few_row_head(model, proc.tokenizer); vv_voicecache.install(model)
vv_fast.gqa_attention(True); vv_fast.merged_pass(model, slab=True)
# Two more that change the output in the last bits (bf16 rounding; tests/test_bundle.py, tests/lever_check.py): fused RMSNorm and fused
# q/k/v + gate/up projections. Each gives a different take of the same line; settings.FUSED_NORMS / FUSE_PROJECTIONS (off by default).
# WEIGHTS (default "auto"): "standard" = 8-bit FP8 weights for the LLM and the diffusion-head trunk where the GPU can run them, else "best" = bf16; standard gives a different take of the same line.
if settings.FUSED_NORMS: vv_fast.fused_norms(model)
if settings.FUSE_PROJECTIONS: vv_fast.fuse_projections(model)
wmode, n4, wwhy = vv_fast.weights(model, a.weights); torch.cuda.empty_cache()
if a.weights == "auto": print(f"weights auto: {wmode} ({wwhy})", flush=True)
_cnt = lambda m: sum(1 for x in m.modules() if hasattr(x, "w_fp8"))
print(f"weights {wmode}: {n4} linears changed (LLM {_cnt(model.model.language_model)}, diffusion head {_cnt(model.model.prediction_head)}); "
      f"GPU memory allocated {torch.cuda.memory_allocated()/2**30:.2f} GiB", flush=True)
# The rollback-capable generate is installed next to the plain merged one; each call picks one (guards on or off).
MERGED = model.generate; vv_rollback.install(model); GUARDED = model.generate; model.generate = MERGED; vv_rollback.Watch.SAVE_EVERY = 2
vv_rollback.AST_DTYPE = getattr(torch, settings.AST_DTYPE); vv_rollback.Watch.AST_EVERY_S = settings.AST_EVERY

GATE, WAIT, BUSY, SEQ = threading.Condition(), [], [False], [0]
import heapq
def gated(prio, fn):
    with GATE:
        SEQ[0] += 1; me = (prio, SEQ[0]); heapq.heappush(WAIT, me)
        while BUSY[0] or WAIT[0] != me: GATE.wait()
        heapq.heappop(WAIT); BUSY[0] = True
    try: return fn()
    finally:
        with GATE: BUSY[0] = False; GATE.notify_all()

FLAG = {"out": "--out-dir", "script": "--in-dir", "speakers": "--voices-dir"}

class Refused(Exception): pass   # a request the server will not serve (bad path): HTTP 403
class Bad(Exception): pass       # a request of the wrong shape or with a value out of range: HTTP 400; the message is sent back and never quotes the request's text

MAX_BODY = 8 << 20        # bytes of request body
MAX_TEXT = 200_000        # characters of script text per job
SOCKET_TIMEOUT = 60       # seconds a connection may stall while its request is read

def confined(path, root, what):
    """The real path of `path` (relative paths are relative to root) if it lies inside root, else Refused."""
    if root is None: raise Refused(f'"{what}" paths are not accepted: start the server with --in-dir, or send "text"')
    if not isinstance(path, str) or not path: raise Refused(f'"{what}" must be a non-empty path')
    if "\x00" in path: raise Refused(f'"{what}" path must not contain a null byte')
    p = os.path.realpath(os.path.join(root, path))
    if p == root or os.path.commonpath([p, root]) != root:
        raise Refused(f'"{what}" path must resolve to a file inside {FLAG[what]}: {path}')
    return p

def confine(jobs):
    """Resolve every job's file paths before anything runs: "_out" (write), "_script" and "speakers" (read)."""
    for j in jobs:
        if not isinstance(j, dict): raise Refused("each job must be a JSON object")
        j["_out"] = confined(j.get("out"), OUT_DIR, "out")
        sp = j.get("speakers")
        if not isinstance(sp, list) or not sp: raise Refused('"speakers" must be a non-empty list of wav paths')
        j["speakers"] = [confined(v, VOICES_DIR, "speakers") for v in sp]
        if j.get("text") is None: j["_script"] = confined(j.get("script"), IN_DIR, "script")
    return jobs

LAB = re.compile(r"^(?:Speaker\s+(\d+)|([A-Za-z][A-Za-z0-9_ ]*?))\s*:\s*(.*)$", re.I)   # the label rule; _label() applies it in linear time

# The script rules below are linear scans, not regexes: a long run of spaces in one line made the label rule, the [tag] rule and the
# colon and comma rules take time quadratic in the run. Each function returns what the regex named in its docstring returns
# (tests/test_serve_requests.py compares them with those regexes).
_SPEAKER_N = re.compile(r"Speaker\s+(\d+)\s*", re.I); _NAME = re.compile(r"[A-Za-z][A-Za-z0-9_ ]*", re.I); _WS = re.compile(r"\s*")

def _label(line):
    """LAB.match(line) as (speaker digits or None, name or None, text after the colon), or None. The colon is the line's first colon."""
    k = line.find(":")
    if k < 0: return None
    head = line[:k]; m = _SPEAKER_N.fullmatch(head)
    if m: return m.group(1), None, line[k + 1:].lstrip()
    core = head.rstrip()
    return (None, core, line[k + 1:].lstrip()) if _NAME.fullmatch(core) else None

def _drop_tags(t):
    r"""re.sub(r"\[[^\]]*\]\s*", "", t)"""
    out = []; i = 0
    while True:
        a = t.find("[", i)
        if a < 0: break
        b = t.find("]", a + 1)
        if b < 0: break
        out.append(t[i:a]); i = _WS.match(t, b + 1).end()
    out.append(t[i:]); return "".join(out)

def _colons(t):
    r"""re.sub(r"(?<!\d)\s*:+\s*|\s*:+\s*(?!\d)", " - ", re.sub(r"\s*:+\s*$", "", t.strip()))"""
    t = t.strip(); n = len(t); j = n
    while j > 0 and t[j - 1] == ":": j -= 1
    if j < n: t = t[:j].rstrip(); n = len(t)
    out = []; last = 0
    for run in re.finditer(r"[\s:]+", t):   # a match is made of whitespace and colons only, so it lies inside one such run
        s, e = run.span(); ws = [e] * (e - s + 1); col = [e] * (e - s + 1)   # ws[i], col[i]: the first index from s+i that is not whitespace / not a colon
        for i in range(e - s - 1, -1, -1):
            ws[i] = ws[i + 1] if t[s + i].isspace() else s + i; col[i] = col[i + 1] if t[s + i] == ":" else s + i
        p = s
        while p < e:
            q = ws[p - s]
            if q >= e or t[q] != ":": p += 1; continue
            c = col[q - s]; w = ws[c - s]   # p..q whitespace, q..c colons, c..w whitespace
            if not (p > 0 and t[p - 1].isdecimal()): end = w                  # not after a digit: the first alternative takes all of it
            elif not (w < n and t[w].isdecimal()): end = w                    # after a digit, not before one: the second alternative takes all of it
            elif w > c: end = w - 1                                           # before a digit: \s* gives back one whitespace character,
            elif c - q >= 2: end = c - 1                                      # or, with none to give back, :+ gives back one colon
            else: p += 1; continue                                            # a lone colon between digits stays
            out.append(t[last:p]); out.append(" - "); last = p = end
    out.append(t[last:]); return "".join(out)

def _commas(t):
    r"""re.sub(r"[\s.]*,+\s*$", ".", re.sub(r"(?<=[?!…—-])\s*,+\s*$", "", t.strip()))"""
    t = t.strip(); s = t.rstrip(",")
    if len(s) < len(t) and s.rstrip()[-1:] in tuple("?!…—-"): t = s.rstrip()   # after ? ! … — or - (an interruption) the final comma is just dropped
    if not t.endswith(","): return t
    j = len(t.rstrip(","))                                                    # else a final comma is spoken as a period: "etc.," -> "etc."
    while j > 0 and (t[j - 1].isspace() or t[j - 1] == "."): j -= 1
    return t[:j] + "."

def parse(job):
    """Script -> (VibeVoice text with Speaker 1..k in speaker-number order, the voice wav per speaker, number of turns)."""
    names = {n.upper(): str(i + 1) for i, n in enumerate(job.get("names") or [])}; spk = job["speakers"]; turns = []
    if job.get("text") is not None: text = job["text"]
    else:
        try:
            with open(job["_script"], encoding="utf-8") as f: text = f.read(MAX_TEXT + 1)
        except UnicodeDecodeError: raise Bad("the script is not valid UTF-8") from None
        except OSError: raise Bad("the script file could not be read") from None
    if len(text) > MAX_TEXT: raise Bad(f"the script is longer than {MAX_TEXT} characters")
    for n, raw in enumerate(text.splitlines() if job.get("text") is not None else text.split("\n"), 1):   # a file splits on \n only (as iterating it did)
        line = raw.strip()
        if not line or line.startswith("#") or re.fullmatch(r"\[[^\]]*\]", line): continue
        m = _label(line)
        if m and (m[0] or m[1].upper() in names): turns.append([m[0] or names[m[1].upper()], [m[2]]])
        elif turns: turns[-1][1].append(line)
        else: raise Bad(f"text before any speaker label (line {n})")
    for t in turns: t[1] = _commas(_colons(_drop_tags(" ".join(t[1])).replace("’", "'")))
    # VibeVoice reads "Word:" inside a line as a speaker label and switches voice. Only the "Speaker N:" labels written below keep
    # a colon: inside a line it becomes " - ", at the end of a line it is dropped; a colon between digits (3:00, 2:1) stays.
    # A line that ended in a comma was followed by about 50 s of babble. A final comma is spoken as a period; after ? ! … — or -
    # (an interruption) the comma is just dropped.
    turns = [t for t in turns if re.search(r"\w", t[1])]; num = {n: int(n) if len(n) < 9 else 10 ** 9 for n, _ in turns}; order = sorted(num, key=num.get)
    for n in order:
        if not 1 <= num[n] <= len(spk): raise Bad(f"speaker {num[n] if num[n] < 10 ** 9 else 'number'} has no voice: \"speakers\" has {len(spk)}")
    voices = [spk[int(n) - 1] for n in order]; renum = {n: str(i + 1) for i, n in enumerate(order)}
    full = "\n".join(f"Speaker {renum[n]}: {t.strip()}" for n, t in turns)
    return full, voices, len(turns)

def render(job): return render_batch([job])[0]

def save_row(job, sp):
    """Write one row's audio to its job's path. Returns (audio seconds, the result's "out", error text or None). A row the model
    produced no audio for (upstream returns None for it) is not written: its result carries the error, and the batch goes on.
    A file already at that path (inside --out-dir) is removed: the caller asked for it to be replaced, and left in place it
    would be read as this render by a caller that opens its "out" path without checking "error"."""
    if sp is None or sp.numel() == 0:
        stale = ""
        try: os.remove(job["_out"])
        except FileNotFoundError: pass
        except OSError: stale = "; an older file at that path could not be removed"
        return 0.0, None, "no audio: the model produced no speech for this job; nothing was written" + stale
    os.makedirs(os.path.dirname(job["_out"]), exist_ok=True); proc.save_audio(sp, output_path=job["_out"])
    return round(sp.shape[-1] / 24000, 1), job["out"], None

def render_batch(jobs):
    """Several scripts in one generate call; each output trimmed to its own length by the processor."""
    P = [parse(j) for j in jobs]; job = jobs[0]
    if job.get("seed") is not None: torch.manual_seed(job["seed"]); torch.cuda.manual_seed_all(job["seed"])
    inputs = proc(text=[f for f, _, _ in P], voice_samples=[v for _, v, _ in P], padding=True, return_tensors="pt", return_attention_mask=True)
    inputs = {k: (v.to("cuda") if torch.is_tensor(v) else v) for k, v in inputs.items()}
    seed = job.get("seed") if job.get("seed") is not None else int.from_bytes(os.urandom(3), "big") % 900000 + 100000  # random unless pinned
    ac = bool(job.get("autocorrect", settings.AUTOCORRECT)); heal = ac and bool(job.get("heal", settings.HEAL))
    samp = {"do_sample": False} if job.get("do_sample") is False else {"do_sample": True, "temperature": job.get("temperature", settings.TEMPERATURE), "top_p": job.get("top_p", settings.TOP_P)}
    print(f"decoding: {samp} cfg {job.get('cfg', settings.CFG)} seed {seed} jobs {len(jobs)} guards {ac} heal {heal}", flush=True)
    # Per-row random streams: each row draws its sampling, diffusion and voice noise from its own generator, seeded from its job's
    # seed (else the call's), so a job's take does not depend on its batch-mates. row_seeds false = the shared global stream.
    row_seed = [int(j["seed"]) if j.get("seed") is not None else seed for j in jobs]
    for r in range(1, len(row_seed)):   # the same seed twice in one call (best-of-N takes of one line): later rows get seed+1, +2, ...
        while row_seed[r] in row_seed[:r]: row_seed[r] += 1   # so they differ; each row's result carries the seed it actually used
    rows_on = bool(job.get("row_seeds", settings.ROW_SEEDS))
    def gen(inp, watch, seeds, vrows):  # one generate call; a watcher only when the guards are on, and always cleared after
        if job.get("seed") is not None or watch is not None: torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        vv_rollback._RB[0] = watch; model.generate = MERGED if watch is None else GUARDED
        if rows_on:
            vv_fast._ROWGEN[0] = [torch.Generator(device="cuda").manual_seed(x) for x in seeds]; vv_fast._VOICE_ROWS[0] = vrows
        try:
            return model.generate(**inp, max_new_tokens=None, cfg_scale=job.get("cfg", settings.CFG), tokenizer=proc.tokenizer,
                                  generation_config=samp, verbose=False, is_prefill=True, max_length_times=settings.STEP_TIMES)
        finally: vv_rollback._RB[0] = None; model.generate = MERGED; vv_fast._ROWGEN[0] = None; vv_fast._VOICE_ROWS[0] = None
    t1 = time.time()
    G = vv_rollback.DEFAULT_GUARDS + (("ast",) if job.get("ast", settings.AST) else ())
    G = tuple(g for g in G if g not in (job["guards_off"] if job.get("guards_off") is not None else settings.GUARDS_OFF))
    # Per-voice floor limit (settings.VOICE_FLOOR; a call's "voice_floor": false restores the fixed -60 / -70): each row's floor guard
    # limits come from its own reference clips, the loudest clip floor + margin (vv_rollback.floor_limits); it is in each report.
    vfl = bool(job.get("voice_floor", settings.VOICE_FLOOR)); FL = [vv_rollback.floor_limits(p[1], on=vfl) for p in P]
    # Lead-in limit (settings.LEAD_LIMIT; a call's "lead_limit"): "strict" = the fixed -50, a margin in dB = each row's limit from its own
    # reference clips' loudest breath-like sound + margin, "off" = no retake for a quiet sound before the first word (vv_rollback.lead_limits).
    LL = [vv_rollback.lead_limits(p[1], limit=lead_setting(job)) for p in P]
    W = vv_rollback.BatchWatch(len(jobs), mode="live", seed=seed, back=0.5, heal=heal, guards=G, floors=FL, leads=LL) if ac else None
    if W:
        for r, w in enumerate(W.rows): w.seed = row_seed[r]   # a row's rollback reseeds follow its own job's seed
    out = gen(inputs, W, row_seed, [r for r, p in enumerate(P) for _ in p[1]])
    sps = list(out.speech_outputs); torch.cuda.synchronize(); gen_s = time.time() - t1
    # vv_fast flags every row the loop ran out on (upstream ends a take at max_length_times x its prompt without saying so)
    capped = [bool(x) for x in out.reach_max_step_sample.tolist()] if getattr(out, "reach_max_step_sample", None) is not None else [False] * len(jobs)
    # Per row: the speech_end frames vv_fast's tail hold turned into speech, and whether it hit a cap. A take still ending at speech
    # level with 0 holds ended some other way (eos, length, a guard stop); one at the cap may want a bigger cap.
    def tails(log, rows):
        out = []
        for r in rows:
            st = sorted(s_ for s_, r_ in log if r_ == r); run = best = 0
            for i, s_ in enumerate(st): run = run + 1 if i and s_ == st[i - 1] + 1 else 1; best = max(best, run)
            out.append({"held": len(st), "max_run": best, "cap": bool(vv_fast._TAIL[0]) and (best >= vv_fast._TAIL[0] or len(st) >= 3 * vv_fast._TAIL[0])})
        return out
    tl = tails(list(vv_fast._TAIL_LOG), range(len(jobs)))
    rep = [W.rows[r].report() if W else None for r in range(len(jobs))]; heal_s = [0.0] * len(jobs)
    for r in sorted(W.healq) if W and heal else []:  # heal: the row continues alone, at batch 1, from the state carried out of the batch
        st = W.healq[r]; join = sum(c.shape[-1] for c in st["chunks"]) / 24000; t2 = time.time()
        one = proc(text=[P[r][0]], voice_samples=[P[r][1]], padding=True, return_tensors="pt", return_attention_mask=True)
        Hw = vv_rollback.Watch(mode="live", seed=row_seed[r] + 101, back=0.5, inject=st, guards=G, floor=FL[r], lead=LL[r], log=lambda m, r=r: print(f"[heal {r}] {m}", flush=True))
        ho = gen({k: (v.to("cuda") if torch.is_tensor(v) else v) for k, v in one.items()}, Hw, [row_seed[r] + 101], [0] * len(P[r][1]))   # a heal from 0.0 s must not redraw the failed take
        sps[r] = ho.speech_outputs[0]; torch.cuda.synchronize()
        if getattr(ho, "reach_max_step_sample", None) is not None: capped[r] = bool(ho.reach_max_step_sample[0])
        hr = Hw.report(); heal_s[r] = round(time.time() - t2, 1)
        tl[r] = dict(tails(list(vv_fast._TAIL_LOG), [0])[0], healed=True)  # the row's audio after the heal is this call's
        iss = [i for i in W.rows[r].issues if i["t0"] < join] + hr["issues"]
        # a heal's hard error stays 'error' (overwriting it with clean/unresolved would make a caller re-roll a bug)
        rep[r] = dict(hr, status="error" if hr.get("error") else ("unresolved" if iss else "clean"), issues=iss, join_s=round(join, 2), batch=rep[r], heal_s=heal_s[r])
    res = []
    for r, (j, (full, _, nt), sp) in enumerate(zip(jobs, P, sps)):
        secs, outp, err = save_row(j, sp)   # a row with no audio is reported in its own result; it does not fail the batch
        if err: print(f"NO AUDIO: row {r} ({j['out']}): {err}", flush=True)
        res.append({"turns": nt, "words": len(full.split()), "render_s": round(gen_s + sum(heal_s), 1), "audio_s": secs, "out": outp}
                   | ({"error": err} if err else {}) | ({"guard": rep[r]} if ac else {}) | {"tail": tl[r], "capped": capped[r], "seed": row_seed[r] if rows_on else seed})
    if any(capped): print("STEP CAP: rows " + ", ".join(str(r) for r, c in enumerate(capped) if c) + f" ran out of steps ({settings.STEP_TIMES}x prompt); their takes may be cut short", flush=True)
    print("tail hold: " + " ".join(f"row{r} held {t['held']} run {t['max_run']}" + (" CAP" if t["cap"] else "") for r, t in enumerate(tl)), flush=True)
    # On a unified-memory GPU, GPU memory is system RAM: the caching allocator's held batch peak is RAM no other process can have.
    # Give it back after each call (re-allocation costs milliseconds against tens of seconds of render); the line below shows a leak.
    torch.cuda.empty_cache()
    try: print(f"mem: rss {int(open('/proc/self/statm').read().split()[1]) * os.sysconf('SC_PAGE_SIZE') / 2**30:.1f} GB, cuda reserved {torch.cuda.memory_reserved() / 2**30:.1f} GB", flush=True)
    except Exception: pass
    return res

def lead_setting(job):
    """A call's lead-in limit setting: its "lead_limit", else the older "voice_lead" (false: strict, true: the default margin), else settings."""
    if job.get("lead_limit") is not None: return job["lead_limit"]
    if job.get("voice_lead") is not None: return bool(job["voice_lead"])
    return settings.LEAD_LIMIT


def _num(x, lo, hi, what, open_lo=False):
    """x as a float in [lo, hi] (lo excluded with open_lo): a JSON number, not a bool, string, NaN or infinity."""
    if isinstance(x, bool) or not isinstance(x, (int, float)) or (isinstance(x, float) and not math.isfinite(x)) or not (x > lo if open_lo else x >= lo) or not x <= hi:
        raise Bad(f'"{what}" must be a number {"above" if open_lo else "from"} {lo:g} to {hi:g}')
    return x

def check_job(j, first):
    """Refuse a job of the wrong shape or with a number out of range (Bad), before anything runs. Only the keys render_batch reads from the
    first job (sampling, cfg, guards_off) are checked there; the keys each job has of its own are checked in every job."""
    if j.get("text") is not None and not isinstance(j["text"], str): raise Bad('"text" must be a string')
    nm = j.get("names")
    if nm is not None and not (isinstance(nm, list) and all(isinstance(n, str) for n in nm)): raise Bad('"names" must be a list of strings')
    sd = j.get("seed")
    if sd is not None and (isinstance(sd, bool) or not (isinstance(sd, int) or (isinstance(sd, float) and sd.is_integer())) or not -2 ** 63 <= sd < 2 ** 64): raise Bad('"seed" must be an integer')
    if not first: return
    if j.get("do_sample") is not False:   # the sampling numbers are unused with do_sample false
        if j.get("temperature") is not None: _num(j["temperature"], 0, 5, "temperature", open_lo=True)
        if j.get("top_p") is not None: _num(j["top_p"], 0, 1, "top_p", open_lo=True)
    if j.get("cfg") is not None: _num(j["cfg"], 0, 20, "cfg")
    go = j.get("guards_off")
    if go is not None and not (isinstance(go, list) and all(isinstance(g, str) for g in go)): raise Bad('"guards_off" must be a list of strings')

def request_jobs(path, body):
    """The job list of a /render or /batch request body (a dict), checked. The per-call keys of a batch go onto its first job."""
    if path == "/batch":
        jobs = body.get("jobs")
        if not isinstance(jobs, list) or not jobs: raise Bad('"jobs" must be a non-empty list of job objects')
        if len(jobs) > settings.MAX_JOBS: raise Bad(f"a batch holds at most {settings.MAX_JOBS} jobs")
        if not all(isinstance(j, dict) for j in jobs): raise Bad("each job must be a JSON object")
        jobs[0].update({k: body[k] for k in ("autocorrect", "heal", "ast", "guards_off", "voice_floor", "voice_lead", "lead_limit") if k in body})  # per call, read from the first job like seed and cfg
    else: jobs = [body]
    for r, j in enumerate(jobs): check_job(j, r == 0)
    return jobs

def request_priority(body):
    """The queue priority (lowest first): an integer, as int() reads it, from -1000 to 1000."""
    v = body.get("priority", 5)
    try:
        if isinstance(v, bool): raise ValueError
        v = int(v)
    except (TypeError, ValueError, OverflowError): raise Bad('"priority" must be an integer') from None
    if not -1000 <= v <= 1000: raise Bad('"priority" must be from -1000 to 1000')
    return v

def is_loopback(name):
    """True for localhost and any loopback address (127.0.0.0/8, ::1)."""
    if name is None: return False
    if name.lower() == "localhost": return True
    try: return ipaddress.ip_address(name).is_loopback
    except ValueError: return False

def host_header_ok(value):
    """A Host header that names a loopback host (any port); a request without one (HTTP/1.0) passes: no browser sends that."""
    if value is None: return True
    try: return is_loopback(urlsplit("//" + value.strip()).hostname)
    except ValueError: return False


class H(BaseHTTPRequestHandler):
    timeout = SOCKET_TIMEOUT   # a connection that stalls while its request is read is dropped
    def _send(self, code, obj):
        b = json.dumps(obj).encode(); self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def _authorized(self):
        if is_loopback(a.host) and not host_header_ok(self.headers.get("Host")):   # DNS rebinding: a page can re-point its own name at 127.0.0.1, but cannot change the Host it sends
            self._send(403, {"error": "this server answers only to a loopback Host (localhost, 127.0.0.1, [::1])"}); return False
        if a.token is None: return True
        if hmac.compare_digest(self.headers.get("Authorization", "").encode(), f"Bearer {a.token}".encode()): return True
        self._send(401, {"error": "missing or wrong 'Authorization: Bearer' token"}); return False
    def do_GET(self):
        if not self._authorized(): return
        self._send(200, {"ok": True, "model": a.model, "busy": BUSY[0], "waiting": sorted(WAIT)})
    def do_POST(self):
        if not self._authorized(): return
        path = urlsplit(self.path).path
        if path not in ("/render", "/batch"): return self._send(404, {"error": "POST goes to /render or /batch"})
        if self.headers.get_content_type() != "application/json":
            return self._send(415, {"error": "Content-Type must be application/json"})
        try:
            try: n = int(self.headers.get("Content-Length") or 0)
            except ValueError: raise Bad("Content-Length is not a number") from None
            if n < 0: raise Bad("Content-Length is negative")
            if n > MAX_BODY: return self._send(413, {"error": f"the request body is over {MAX_BODY} bytes"})
            raw = self.rfile.read(n)
            if len(raw) < n: raise Bad("the request body is shorter than its Content-Length")
            try: job = json.loads(raw or b"{}")
            except (ValueError, RecursionError): raise Bad("the request body is not valid JSON") from None
            if not isinstance(job, dict): raise Refused("the request body must be a JSON object")
            jobs = confine(request_jobs(path, job))   # refuse a bad shape or path before the queue and the GPU
            try: vv_rollback.lead_mode(lead_setting(jobs[0]))   # a bad lead_limit is a 400 here, not a 500 after the queue
            except ValueError as e: return self._send(400, {"error": str(e)})
            res = gated(request_priority(job), lambda: render_batch(jobs) if path == "/batch" else render(jobs[0]))
            print(json.dumps(res), flush=True); self._send(200, res)
        except Refused as e: self._send(403, {"error": str(e)})
        except Bad as e: self._send(400, {"error": str(e)})
        except (TimeoutError, socket.timeout): self.close_connection = True   # the client stalled mid-request
        except Exception:
            print("request failed:\n" + traceback.format_exc(), file=sys.stderr, flush=True)   # the detail stays in the server's log
            self._send(500, {"error": "internal error; see the server log"})
    def log_message(self, *x): pass

vv_rollback.lead_mode(settings.LEAD_LIMIT)   # a bad default stops the server at start, not at the first call
print(f"listening on {a.host}:{a.port}; out {OUT_DIR}; in {IN_DIR or '(none: send text)'}; token {'on' if a.token else 'off'}", flush=True)
ThreadingHTTPServer((a.host, a.port), H).serve_forever()
