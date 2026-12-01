#!/usr/bin/env python
"""test_kv.py: parity and speed test for GQA-folded attention + SlabCache (preallocated KV).
P (deterministic): base = few-row + cache + merged. Compare base+gqa vs base and base+gqa+slab vs base+gqa, in med,
  dialog and batch3_mixed (rows finish at different steps, which exercises crop/rollback and the in-place
  negative-cache edits on slab views). Report identical or max diff.
S (normal mode, the speed number, no profiler): the jobs file's scripts in one call (batch = number of jobs), 7 steps,
  seed 1234: base vs base+gqa vs base+gqa+slab. The KV gains grow with segment length: use long segments for this part.
The tail hold (part of the merged generate) is off unless --tail-hold: it renders frames upstream does not.
Run:  python tests/test_kv.py OUT --voices VOICE1.wav VOICE2.wav --jobs tests/sample_jobs.json [--model PATH] [--tail-hold]
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import json, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
args = common.parse_args(__doc__.splitlines()[0], jobs=True)
JOBS, OUT = args.jobs, args.out
os.environ.setdefault("VV_VOICECACHE", os.path.join(OUT, "cache"))
import torch
from vibevoice.modular.modeling_vibevoice_inference import VibeVoiceForConditionalGenerationInference
from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor
from vibevoice_turbo import vv_fast, vv_voicecache
if not args.tail_hold: vv_fast._TAIL[0] = 0

MODEL = args.model
V1, V2 = args.voices
SHORT, MED, DIALOG = args.short, args.med, args.dialog
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
proc = VibeVoiceProcessor.from_pretrained(MODEL)
model = VibeVoiceForConditionalGenerationInference.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
model.eval(); model.set_ddpm_inference_steps(num_steps=7); log("loaded")
vv_fast.few_row_head(model, proc.tokenizer); os.environ["VV_VOICECACHE_LIVE"] = "0"; vv_voicecache.install(model)

def mode(gqa, slab):
    vv_fast.gqa_attention(gqa); vv_fast.merged_pass(model, slab=slab)

def gen(texts, voices):
    inputs = proc(text=texts, voice_samples=voices, padding=True, return_tensors="pt", return_attention_mask=True)
    inputs = {k: (v.to("cuda") if torch.is_tensor(v) else v) for k, v in inputs.items()}
    torch.manual_seed(1234); torch.cuda.manual_seed_all(1234); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t = time.time()
    out = model.generate(**inputs, max_new_tokens=None, cfg_scale=1.3, tokenizer=proc.tokenizer,
                         generation_config={"do_sample": False}, verbose=False, is_prefill=True)
    torch.cuda.synchronize()
    return time.time() - t, [s.float().cpu().flatten() for s in out.speech_outputs]

def cmp(a, b):
    r = []
    for x, y in zip(a, b):
        n = min(len(x), len(y))
        r.append({"s": [round(len(x) / 24000, 2), round(len(y) / 24000, 2)], "identical": len(x) == len(y) and bool(torch.equal(x, y)),
                  "max_abs_diff": round(float((x[:n] - y[:n]).abs().max()), 4) if n else None})
    return r

R = {"model": MODEL, "voices": [V1, V2], "jobs": JOBS, "tail_hold": bool(args.tail_hold)}
torch.use_deterministic_algorithms(True, warn_only=True); torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
mode(False, False); gen([SHORT], [[V1]])
for name, (texts, voices) in {"med": ([MED], [[V1]]), "dialog": ([DIALOG], [[V1, V2]]),
                              "batch3_mixed": ([MED, DIALOG, SHORT], [[V1], [V1, V2], [V2]])}.items():
    mode(False, False); _, a0 = gen(texts, voices)
    mode(True, False); _, a1 = gen(texts, voices)
    mode(True, True); _, a2 = gen(texts, voices)
    mode(False, True); _, a3 = gen(texts, voices)
    R[f"P_{name}"] = {"gqa_vs_base": cmp(a0, a1), "slab_vs_gqa": cmp(a1, a2), "slab_only_vs_base": cmp(a0, a3)}
    log(f"P_{name}", json.dumps(R[f"P_{name}"])); json.dump(R, open(f"{OUT}/result.json", "w"), indent=1)

torch.use_deterministic_algorithms(False); torch.backends.cudnn.deterministic = False
P = common.load_jobs(JOBS)
texts, voices = [t for _, t, _, _ in P], [v for _, _, v, _ in P]
for tag, (gqa, slab) in (("base", (False, False)), ("gqa", (True, False)), ("gqa_slab", (True, True))):
    mode(gqa, slab); w, a = gen(texts, voices); s = sum(len(x) for x in a) / 24000
    R[f"S_{tag}"] = {"wall_s": round(w, 1), "audio_s": round(s, 1), "s_per_audio_s": round(w / s, 3),
                     "reserved_peak_GB": round(torch.cuda.max_memory_reserved() / 2**30, 2)}
    for (name, _, _, _), x in zip(P, a): proc.save_audio(x.view(1, -1), output_path=f"{OUT}/{name}_{tag}.wav")
    log(f"S_{tag}", R[f"S_{tag}"]); json.dump(R, open(f"{OUT}/result.json", "w"), indent=1)
b = R["S_base"]["s_per_audio_s"]
R["time_saved_pct_vs_base"] = {k: round(100 * (1 - R[f"S_{k}"]["s_per_audio_s"] / b), 1) for k in ("gqa", "gqa_slab")}
json.dump(R, open(f"{OUT}/result.json", "w"), indent=1)
log("DONE", R["time_saved_pct_vs_base"])
