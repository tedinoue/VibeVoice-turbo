#!/usr/bin/env python
"""prof_vv.py: profile upstream VibeVoice generation (no speedups installed).
bf16, sdpa, 10 diffusion steps, cfg 1.3, greedy, default allocator. It measures:
  wall time vs. GPU-busy time (union of kernel intervals), kernel launches, sync calls,
  and allocator counters (allocations, real device allocs/frees, retries, fragmentation).
The profiled call's wall time is inflated by the profiler itself; the speed figures are the unprofiled b1/b4 runs.
Run:  python tests/prof_vv.py OUT --voice VOICE.wav [--model PATH]
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
args = common.parse_args(__doc__.splitlines()[0], voices=1)
import torch
from vibevoice.modular.modeling_vibevoice_inference import VibeVoiceForConditionalGenerationInference
from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor
from torch.profiler import profile, ProfilerActivity

OUT = args.out
MODEL = args.model; VOICE = args.voice
SHORT, MED = args.short, args.med
R = {"model": MODEL, "voice": VOICE, "torch": torch.__version__, "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")}

def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)

t0 = time.time(); proc = VibeVoiceProcessor.from_pretrained(MODEL)
model = VibeVoiceForConditionalGenerationInference.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
model.eval(); model.set_ddpm_inference_steps(num_steps=10); R["load_s"] = round(time.time() - t0, 1); log("loaded", R["load_s"])

def gen(texts):
    inputs = proc(text=texts, voice_samples=[[VOICE]] * len(texts), padding=True, return_tensors="pt", return_attention_mask=True)
    inputs = {k: (v.to("cuda") if torch.is_tensor(v) else v) for k, v in inputs.items()}
    torch.manual_seed(1234); torch.cuda.manual_seed_all(1234)
    torch.cuda.synchronize(); t = time.time()
    out = model.generate(**inputs, max_new_tokens=None, cfg_scale=1.3, tokenizer=proc.tokenizer,
                         generation_config={"do_sample": False}, verbose=False, is_prefill=True)
    torch.cuda.synchronize(); w = time.time() - t
    return w, [round(s.shape[-1] / 24000, 2) for s in out.speech_outputs]

KEYS = ["allocation.all.allocated", "allocation.all.freed", "num_device_alloc", "num_device_free",
        "num_alloc_retries", "num_ooms", "num_sync_all_streams"]
def mem():
    s = torch.cuda.memory_stats()
    return {k: s.get(k) for k in KEYS} | {"allocated_peak_GB": round(s.get("allocated_bytes.all.peak", 0) / 2**30, 2),
            "reserved_peak_GB": round(s.get("reserved_bytes.all.peak", 0) / 2**30, 2),
            "reserved_now_GB": round(s.get("reserved_bytes.all.current", 0) / 2**30, 2),
            "allocated_now_GB": round(s.get("allocated_bytes.all.current", 0) / 2**30, 2),
            "inactive_split_GB": round(s.get("inactive_split_bytes.all.current", 0) / 2**30, 3)}
def delta(a, b): return {k: (b[k] - a[k]) if isinstance(a.get(k), int) and isinstance(b.get(k), int) else b[k] for k in b}

log("warmup"); gen([SHORT])
for name, texts in [("b1_med", [MED]), ("b4_med", [MED] * 4)]:
    torch.cuda.reset_peak_memory_stats(); m0 = mem(); w, aud = gen(texts); m1 = mem()
    R[name] = {"wall_s": round(w, 1), "audio_s": aud, "rtf": round(w / sum(aud), 3), "mem": delta(m0, m1)}
    log(name, R[name]); json.dump(R, open(f"{OUT}/result.json", "w"), indent=1)

log("profiled b1_short")
torch.cuda.reset_peak_memory_stats(); m0 = mem()
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    w, aud = gen([SHORT])
m1 = mem()
from torch.autograd import DeviceType
iv = sorted((e.time_range.start, e.time_range.end) for e in prof.events() if e.device_type == DeviceType.CUDA)
busy, cs, ce = 0, None, None
for s, e in iv:
    if ce is None or s > ce:
        if ce is not None: busy += ce - cs
        cs, ce = s, e
    else: ce = max(ce, e)
if ce is not None: busy += ce - cs
span = (iv[-1][1] - iv[0][0]) if iv else 0
cpu = {}
for e in prof.events():
    if e.device_type == DeviceType.CPU and e.name.startswith("cuda"): cpu[e.name] = cpu.get(e.name, 0) + 1
frames = round(sum(aud) * 7.5)
R["prof_b1_short"] = {"wall_s_profiled": round(w, 1), "audio_s": aud, "speech_frames_est": frames, "gpu_kernel_events": len(iv),
    "gpu_busy_s": round(busy / 1e6, 2), "gpu_span_s": round(span / 1e6, 2), "gpu_busy_frac": round(busy / span, 3) if span else None,
    "cuda_runtime_calls": dict(sorted(cpu.items(), key=lambda x: -x[1])[:12]), "mem": delta(m0, m1)}
json.dump(R, open(f"{OUT}/result.json", "w"), indent=1)
ka = prof.key_averages()
try: tbl = ka.table(sort_by="self_device_time_total", row_limit=40)
except Exception: tbl = ka.table(sort_by="self_cuda_time_total", row_limit=40)
open(f"{OUT}/top_ops.txt", "w").write(tbl)
open(f"{OUT}/top_cpu.txt", "w").write(ka.table(sort_by="self_cpu_time_total", row_limit=40))
log("DONE", R["prof_b1_short"])
