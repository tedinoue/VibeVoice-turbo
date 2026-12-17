#!/usr/bin/env python
"""test_voicecache_tok.py: the voice cache's key and entries (vv_voicecache) against the tokenizer weights and the loaded checkpoint.

Needs a GPU and one checkpoint. A second tokenizer is made by changing ONE encoder weight of a copy of the loaded one (a real second
checkpoint is not needed to show that the key follows the weights). Voice rows are fed to model._process_speech_inputs exactly as generate
does (processor output, .to(bf16)).  --phase:
  main   (own cache dir)  a  tokenizer A makes an entry (MISS); tokenizer B (one weight changed) gets a different key and a MISS on its
                          first use of the same voice, from the same cache dir and with the in-memory table cleared (as a new process);
                          back on A it hits A's entry; B hits its own. The two saved means differ.
                          f  index.json written by build names the tokenizer and model of each entry.
                          d  the entry's "model" is the checkpoint loaded (model.config._name_or_path, not the $VV_MODEL default) and
                          its "tok" is tok_fingerprint(); the fingerprint is written to fp_main.json.
                          b  the converter (build(), its own tokenizer load) and install() + a render-style call agree on the key: after
                          build, every voice is a HIT with 0 misses. Negative control: entries built with tokenizer B are a MISS for A.
  write  (shared cache dir, run on the tree that wrote it first, e.g. the old tree) install + process each voice: entries are made.
  read   (the same cache dir, run on the tree under test) first use of each voice is a MISS and encodes again, the other tree's files are
                          left as they are, new files are added (with "tok"), and a second pass hits them (0 misses). Writes fp_read.json
                          and, given --ref-fp, checks the fingerprint equals the other process's.
Run:  python tests/test_voicecache_tok.py OUT --model ID --voices V1.wav V2.wav [V3.wav V4.wav] --phase main|write|read [--cache DIR] [--ref-fp FILE]
"""
import argparse, copy, glob, hashlib, io, json, os, sys, time, contextlib
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, ROOT)
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--model", required=True); ap.add_argument("--voices", nargs="+", required=True)
ap.add_argument("--phase", choices=["main", "write", "read"], default="main"); ap.add_argument("--cache"); ap.add_argument("--ref-fp")
a = ap.parse_args(); OUT = os.path.abspath(a.out); os.makedirs(OUT, exist_ok=True)
CACHE = os.path.abspath(a.cache or os.path.join(OUT, "cache")); os.environ["VV_VOICECACHE"] = CACHE
os.environ.pop("VV_MODEL", None); os.environ.pop("VV_VOICECACHE_LIVE", None)   # the module default MODEL (vibevoice/VibeVoice-7B) stays in force for the install path
import torch
from vibevoice.modular.modeling_vibevoice_inference import VibeVoiceForConditionalGenerationInference
from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor
from vibevoice_turbo import vv_voicecache as vc
checks = {}; R = {"tree": ROOT, "phase": a.phase}
def log(*x): print(time.strftime("%H:%M:%S"), *x, flush=True)
def check(k, ok, d=""): checks[k] = bool(ok); print(f"{'PASS' if ok else 'FAIL'} {k}: {d}", flush=True)
def md5(p): return hashlib.md5(open(p, "rb").read()).hexdigest()
def files(): return sorted(os.path.basename(p) for p in glob.glob(os.path.join(vc.CACHE, "*.pt")))
def entry(f): return torch.load(os.path.join(vc.CACHE, f), map_location="cpu", weights_only=True)
fpf = getattr(vc, "tok_fingerprint", None)
log("module", vc.__file__, "CACHE", vc.CACHE, "MODEL default", vc.MODEL, "has tok_fingerprint:", fpf is not None)
proc = VibeVoiceProcessor.from_pretrained(a.model)
model = VibeVoiceForConditionalGenerationInference.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"); model.eval()
loaded_name = str(model.config._name_or_path); log("loaded", a.model, "config._name_or_path =", loaded_name)
tokA = model.model.acoustic_tokenizer
def feed(v):
    inp = proc(text=["Speaker 1: Hello there."], voice_samples=[[v]], padding=True, return_tensors="pt", return_attention_mask=True)
    return inp["speech_tensors"].to("cuda").to(model.dtype), inp["speech_masks"]
FEED = {v: feed(v) for v in a.voices}
def use(v, tag=""):
    """One voice through model._process_speech_inputs with an empty in-memory table (as in a new process). -> (stats delta, new files, printed MISS lines)"""
    vc._mem.clear(); s0 = dict(vc.STATS); f0 = set(files()); buf = io.StringIO()
    with contextlib.redirect_stdout(buf): model._process_speech_inputs(*FEED[v])
    d = {k: vc.STATS[k] - s0[k] for k in s0}; new = sorted(set(files()) - f0)
    log(f"use {os.path.basename(v)} {tag}: {d} new {new}", buf.getvalue().strip()[:120]); return d, new

if a.phase == "main":
    V = a.voices[0]
    vc.install(model); fpA = fpf(tokA) if fpf else None; R["fpA"] = fpA
    d, newA = use(V, "tokenizer A, first use")
    check("C1a-0 A: first use is a MISS and makes one entry", d["miss"] == 1 and d["hit"] == 0 and len(newA) == 1, f"{d} {newA}")
    kA = newA[0] if newA else None
    # tokenizer B: one weight of one encoder tensor changed
    tokB = copy.deepcopy(tokA); name = next(n for n, p in tokB.encoder.named_parameters() if p.dim() >= 2)
    p = dict(tokB.encoder.named_parameters())[name]; before = float(p.data.view(-1)[0]); p.data.view(-1)[0] = p.data.view(-1)[0] * 1.5 + 0.25
    R["changed_weight"] = {"name": name, "before": before, "after": float(p.data.view(-1)[0])}; log("tokenizer B differs from A in one weight:", R["changed_weight"])
    check("C1a-1 B really differs from A in exactly one element", sum(int((x != y).sum()) for x, y in zip(tokA.encoder.state_dict().values(), tokB.encoder.state_dict().values())) == 1, str(R["changed_weight"]))
    fpB = fpf(tokB) if fpf else None; R["fpB"] = fpB
    if fpf: check("C1a-2 the two tokenizers have different fingerprints", fpA != fpB, f"{fpA} vs {fpB}")
    model.model.acoustic_tokenizer = tokB; vc.install(model)
    d, newB = use(V, "tokenizer B, same voice, same cache dir")
    check("C1a-3 B's first use of the voice is a MISS (A's entry is not served to B)", d["miss"] == 1 and d["hit"] == 0, f"{d}")
    check("C1a-4 B's entry is a different file from A's", len(newB) == 1 and newB[0] != kA, f"A {kA} B {newB}")
    if newB and kA:
        eA, eB = entry(kA), entry(newB[0])
        check("C1a-5 the two saved means differ (so serving A's to B would have been wrong)", not torch.equal(eA["mean"], eB["mean"]), f"max |A-B| {float((eA['mean'].float()-eB['mean'].float()).abs().max()):.4f}")
    model.model.acoustic_tokenizer = tokA; vc.install(model)
    d, n2 = use(V, "back on A")
    check("C1a-6 back on A: a HIT, nothing new written", d["hit"] == 1 and d["miss"] == 0 and not n2, f"{d} {n2}")
    model.model.acoustic_tokenizer = tokB; vc.install(model)
    d, n2 = use(V, "B again")
    check("C1a-7 B again: a HIT on B's own entry", d["hit"] == 1 and d["miss"] == 0 and not n2, f"{d} {n2}")
    model.model.acoustic_tokenizer = tokA; vc.install(model)
    # d: entry fields
    if kA:
        eA = entry(kA); R["entryA"] = {k: v for k, v in eA.items() if k != "mean"}; log("entry A fields:", R["entryA"])
        check("C1d-1 entry 'model' is the checkpoint that was loaded (not the $VV_MODEL default)", eA.get("model") == loaded_name and eA.get("model") != vc.MODEL, f"entry {eA.get('model')!r}, loaded {loaded_name!r}, module default {vc.MODEL!r}")
        check("C1d-2 entry 'tok' is the tokenizer fingerprint", fpA is not None and eA.get("tok") == fpA, f"entry {eA.get('tok')!r}, fingerprint {fpA!r}")
    json.dump({"fp": fpA, "pid": os.getpid()}, open(os.path.join(OUT, "fp_main.json"), "w"))
    # b: the converter and install() agree on the key
    CB = os.path.join(OUT, "cache_build"); vc.CACHE = CB; vc.MODEL = a.model; vc._mem.clear(); vc.STATS.update(hit=0, miss=0, live=0)
    t = time.time(); built = vc.build(a.voices, proc=proc); R["built"] = {os.path.basename(k): v for k, v in built.items()}; log("build", R["built"], f"{time.time()-t:.1f}s")
    check("C1b-0 build() made an entry per voice", all(v["status"] == "built" for v in built.values()) and len(built) == len(a.voices), str({os.path.basename(k): v["status"] for k, v in built.items()}))
    fb = set(files()); h = m = 0
    for v in a.voices:
        d, new = use(v, "after build"); h += d["hit"]; m += d["miss"]
        check(f"C1b-1 {os.path.basename(v)}: a HIT on the converter's key, no new file", d["hit"] == 1 and d["miss"] == 0 and not new and built[v]["key"] + ".pt" in fb, f"{d} {new} converter key {built[v]['key']}")
    check("C1b-2 all voices: 0 misses", m == 0 and h == len(a.voices), f"hits {h} misses {m}")
    e = entry(built[a.voices[0]]["key"] + ".pt"); R["build_entry"] = {k: v for k, v in e.items() if k != "mean"}
    check("C1d-3 converter entry: 'model' is $VV_MODEL as set, 'tok' is the fingerprint of the converter's own tokenizer load, equal to the loaded model's", e.get("model") == a.model and fpA is not None and e.get("tok") == fpA, f"{R['build_entry']}")
    idx = json.load(open(os.path.join(CB, "index.json"))); R["index_entry"] = idx.get(a.voices[0])
    check("C1f every index.json entry written by build carries 'tok' (the fingerprint) and 'model'", all(idx[v].get("tok") == fpA and idx[v].get("model") == a.model for v in a.voices) and fpA is not None, str(R["index_entry"]))
    # negative control for b: entries built with tokenizer B are a MISS for A
    CN = os.path.join(OUT, "cache_neg"); vc.CACHE = CN; vc._mem.clear()
    vc.build([V], tok=tokB, proc=proc, model=a.model) if "model" in vc.build.__code__.co_varnames else None
    d, new = use(V, "negative control: entry built with B, rendered with A")
    if "model" in vc.build.__code__.co_varnames: check("C1b-3 (negative control) an entry the converter built with tokenizer B is a MISS for A", d["miss"] == 1 and d["hit"] == 0, f"{d}")
    else: print("SKIP C1b-3: build() has no 'model' argument on this tree", flush=True)
elif a.phase == "write":
    vc.install(model); R["fp"] = fpf(tokA) if fpf else None
    for v in a.voices: use(v, "write")
    R["files"] = {f: md5(os.path.join(vc.CACHE, f)) for f in files()}; R["entries"] = {f: {k: x for k, x in entry(f).items() if k != "mean"} for f in files()}; log("written", json.dumps(R["entries"]))
else:   # read
    before = {f: md5(os.path.join(vc.CACHE, f)) for f in files()}; R["before"] = before; log("files before:", len(before))
    vc.install(model); fp = fpf(tokA) if fpf else None; R["fp"] = fp
    miss = 0; made = []
    for v in a.voices:
        d, new = use(v, "first use here"); miss += d["miss"]; made += new
        check(f"C1c-1 {os.path.basename(v)}: first use is a MISS (encoded again), one new entry", d["miss"] == 1 and d["hit"] == 0 and len(new) == 1, f"{d} {new}")
    after = {f: md5(os.path.join(vc.CACHE, f)) for f in files()}
    check("C1c-2 the other tree's files are left as they were", all(after.get(f) == m for f, m in before.items()), f"{len(before)} files before, all unchanged: {all(after.get(f) == m for f, m in before.items())}")
    check("C1c-3 new files added: one per voice, none of them one of the old files", len(set(after) - set(before)) == len(a.voices) and not (set(made) & set(before)), f"added {len(set(after) - set(before))}")
    h = 0
    for v in a.voices: d, new = use(v, "second use"); h += d["hit"]; miss += d["miss"]
    check("C1c-4 second pass: all HIT, no new miss", h == len(a.voices) and miss == len(a.voices), f"hits {h}")
    if made: R["new_entry"] = {k: x for k, x in entry(made[0]).items() if k != "mean"}; log("new entry fields:", R["new_entry"]); check("C1c-5 new entries carry 'tok'", all("tok" in entry(f) for f in made), "")
    if a.ref_fp and fp:
        ref = json.load(open(a.ref_fp))["fp"]; check("C1d-4 the fingerprint is the same in a separate process", fp == ref, f"{fp} vs {ref}")
    json.dump({"fp": fp, "pid": os.getpid()}, open(os.path.join(OUT, "fp_read.json"), "w"))
json.dump(R, open(os.path.join(OUT, f"voicecache_{a.phase}.json"), "w"), indent=1, default=str)
bad = [k for k, v in checks.items() if not v]; print(f"\n{len(checks) - len(bad)} PASS, {len(bad)} FAIL of {len(checks)} checks", flush=True)
if bad: print("FAILED: " + "; ".join(bad))
