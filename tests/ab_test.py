#!/usr/bin/env python
"""ab_test.py: controlled A/B of upstream VibeVoice vs the speedups, on a frozen jobs file.
Same jobs, one generate call (batch = number of jobs), 7 steps, seed 1234, greedy, cfg 1.3; run it on an idle GPU.
Mode upstream = VibeVoice as shipped. Mode all3 = few-row head + voice cache + merged pass (test_kv.py measures the other two on top).
Per job: audio seconds and words per minute. Per call: wall, s per audio second.
TIMING runs carry no profiler at all (a profiler changes execution times). A separate PROFILED run per mode records
two windows, early and late, counted in diffusion steps (semantic_connector calls, one per step in both modes): GPU busy
fraction and time by category. Its wall time is never used as a speed number.
The tail hold is off unless --tail-hold (upstream has none; with it on, the modes render different amounts of audio).
Run:  python tests/ab_test.py OUT --jobs tests/sample_jobs.json [--model PATH]
"""
import json, os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
args = common.parse_args(__doc__.splitlines()[0], jobs=True, voices=0)
JOBS, OUT = args.jobs, args.out
os.environ.setdefault("VV_VOICECACHE", os.path.join(OUT, "cache"))
import torch
from torch.profiler import profile, schedule, ProfilerActivity
from torch.autograd import DeviceType
from vibevoice.modular.modeling_vibevoice_inference import VibeVoiceForConditionalGenerationInference
from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor
from vibevoice_turbo import vv_fast, vv_voicecache
if not args.tail_hold: vv_fast._TAIL[0] = 0

MODEL = args.model; WAIT, ACTIVE = 700, 40
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
jobs = common.load_jobs(JOBS)
proc = VibeVoiceProcessor.from_pretrained(MODEL)
model = VibeVoiceForConditionalGenerationInference.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
model.eval(); model.set_ddpm_inference_steps(num_steps=7); log("loaded")

def cat_of(name):
    n = name.lower()
    if any(k in n for k in ("gemm", "gemv", "aten::mm", "addmm", "cutlass", "nvjet", "xmma")): return "matmul"
    if any(k in n for k in ("attention", "fmha", "flash", "sdpa")): return "attention"
    if any(k in n for k in ("copy", "cat", "memcpy", "memset", "index", "repeat")): return "copy_cat"
    if "elementwise" in n or "reduce" in n: return "elementwise"
    return "other"

def window_ready(tag, store):
    def ready(p):
        ev = [e for e in p.events() if e.device_type == DeviceType.CUDA]
        iv = sorted((e.time_range.start, e.time_range.end) for e in ev)
        busy, cs, ce = 0, None, None
        for s, e in iv:
            if ce is None or s > ce:
                if ce is not None: busy += ce - cs
                cs, ce = s, e
            else: ce = max(ce, e)
        if ce is not None: busy += ce - cs
        span = (iv[-1][1] - iv[0][0]) if iv else 0
        cats = {}
        for e in ev: cats[cat_of(e.name)] = cats.get(cat_of(e.name), 0) + (e.time_range.end - e.time_range.start)
        tot = sum(cats.values()) or 1
        store.append({"window": len(store) + 1, "steps": ACTIVE, "ms_per_step": round(span / 1e3 / ACTIVE, 1),
                      "gpu_busy_frac": round(busy / span, 3) if span else None,
                      "share": {k: round(v / tot, 3) for k, v in sorted(cats.items(), key=lambda x: -x[1])}})
        try: tbl = p.key_averages().table(sort_by="self_device_time_total", row_limit=25)
        except Exception: tbl = p.key_averages().table(sort_by="self_cuda_time_total", row_limit=25)
        open(f"{OUT}/{tag}_window{len(store)}_ops.txt", "w").write(tbl)
    return ready

def mode(all3):
    vv_fast.unmerge(model); vv_fast.restore(model)
    if "_process_speech_inputs" in model.__dict__: del model._process_speech_inputs
    if all3:
        vv_fast.few_row_head(model, proc.tokenizer); os.environ["VV_VOICECACHE_LIVE"] = "0"; vv_voicecache.install(model); vv_fast.merged_pass(model)

def run(tag, profiled):
    inputs = proc(text=[t for _, t, _, _ in jobs], voice_samples=[v for _, _, v, _ in jobs], padding=True, return_tensors="pt", return_attention_mask=True)
    inputs = {k: (v.to("cuda") if torch.is_tensor(v) else v) for k, v in inputs.items()}
    store = []
    prof = None if not profiled else profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                   schedule=schedule(wait=WAIT, warmup=5, active=ACTIVE, repeat=2), on_trace_ready=window_ready(tag, store))
    hook = None
    if prof is not None:
        prof.start(); hook = model.model.semantic_connector.register_forward_pre_hook(lambda *a: prof.step())
    torch.manual_seed(1234); torch.cuda.manual_seed_all(1234); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t = time.time()
    try:
        out = model.generate(**inputs, max_new_tokens=None, cfg_scale=1.3, tokenizer=proc.tokenizer,
                             generation_config={"do_sample": False}, verbose=False, is_prefill=True)
        torch.cuda.synchronize(); wall = time.time() - t
    finally:
        if prof is not None:
            hook.remove(); prof.stop()
    segs = []
    for (name, full, _, nt), sp in zip(jobs, out.speech_outputs):
        a = sp.shape[-1] / 24000
        words = len(re.findall(r"[A-Za-z0-9']+", re.sub(r"Speaker \d+:", " ", full)))
        if not profiled: proc.save_audio(sp, output_path=f"{OUT}/{name}_{tag}.wav")
        segs.append({"seg": name, "turns": nt, "audio_s": round(a, 1), "words": words, "wpm": round(words / (a / 60), 1)})
    tot = sum(s["audio_s"] for s in segs)
    return {"wall_s": round(wall, 1), "audio_s": round(tot, 1), "s_per_audio_s": round(wall / tot, 3), "segments": segs,
            "windows": store, "reserved_peak_GB": round(torch.cuda.max_memory_reserved() / 2**30, 2)}

R = {"jobs": JOBS, "model": MODEL, "steps": 7, "batch": len(jobs), "tail_hold": bool(args.tail_hold)}
for tag, all3 in (("upstream", False), ("all3", True)):
    mode(all3); R[tag] = run(tag, False); mode(False)
    log(tag, "TIMING", json.dumps({k: v for k, v in R[tag].items() if k != "windows"}))
    json.dump(R, open(f"{OUT}/result.json", "w"), indent=1)
for tag, all3 in (("upstream", False), ("all3", True)):
    mode(all3); r = run(tag + "_prof", True); mode(False)
    R[tag]["windows"] = r["windows"]; R[tag]["profiled_wall_s_not_a_speed_number"] = r["wall_s"]
    log(tag, "WINDOWS", json.dumps(r["windows"]))
    json.dump(R, open(f"{OUT}/result.json", "w"), indent=1)
R["time_saved_pct"] = round(100 * (1 - R["all3"]["s_per_audio_s"] / R["upstream"]["s_per_audio_s"]), 1)
json.dump(R, open(f"{OUT}/result.json", "w"), indent=1)
log("DONE", R["time_saved_pct"])
