#!/usr/bin/env python
"""test_merged2.py: bookkeeping proof for the merged CFG pass, and its speed at 7 diffusion steps. Deterministic mode.
A. Bookkeeping proof: merged loop with EXACT_DUAL (separate passes) must equal upstream bit for bit, in every case.
B. Speed at 7 diffusion steps: upstream vs all three (few-row + voice cache + merged), batch 1 and batch 4.
The tail hold (part of the merged generate) is off unless --tail-hold: with it on, part A is not expected to be bit-identical.
Run:  python tests/test_merged2.py OUT --voices VOICE1.wav VOICE2.wav [--model PATH]
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import json, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
args = common.parse_args(__doc__.splitlines()[0])
OUT = args.out
os.environ.setdefault("VV_VOICECACHE", os.path.join(OUT, "cache"))
import torch
torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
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
model.eval(); log("loaded")
def gen(texts, voices):
    inputs = proc(text=texts, voice_samples=voices, padding=True, return_tensors="pt", return_attention_mask=True)
    inputs = {k: (v.to("cuda") if torch.is_tensor(v) else v) for k, v in inputs.items()}
    torch.manual_seed(1234); torch.cuda.manual_seed_all(1234); torch.cuda.synchronize(); t = time.time()
    out = model.generate(**inputs, max_new_tokens=None, cfg_scale=1.3, tokenizer=proc.tokenizer,
                         generation_config={"do_sample": False}, verbose=False, is_prefill=True)
    torch.cuda.synchronize()
    return time.time() - t, [s.float().cpu().flatten() for s in out.speech_outputs]
def same(a, b): return [len(x) == len(y) and bool(torch.equal(x, y)) for x, y in zip(a, b)]
def mode(merged=False, fewrow=False, cache=False):
    vv_fast.unmerge(model); vv_fast.restore(model)
    if "_process_speech_inputs" in model.__dict__: del model._process_speech_inputs
    if merged: vv_fast.merged_pass(model)
    if fewrow: vv_fast.few_row_head(model, proc.tokenizer)
    if cache: os.environ["VV_VOICECACHE_LIVE"] = "0"; vv_voicecache.install(model)
R = {"model": MODEL, "voices": [V1, V2], "tail_hold": bool(args.tail_hold)}
model.set_ddpm_inference_steps(num_steps=10)
gen([SHORT], [[V1]])
CASES = {"med": ([MED], [[V1]]), "dialog": ([DIALOG], [[V1, V2]]), "batch3_mixed": ([MED, DIALOG, SHORT], [[V1], [V1, V2], [V2]])}
for name, (texts, voices) in CASES.items():
    mode(); _, a0 = gen(texts, voices)
    mode(merged=True); vv_fast.EXACT_DUAL = True; _, a1 = gen(texts, voices); vv_fast.EXACT_DUAL = False; mode()
    R[f"A_{name}"] = {"exact_dual_identical_to_upstream": same(a0, a1), "audio_s": [round(len(x) / 24000, 2) for x in a0]}
    log(f"A_{name}", R[f"A_{name}"]); json.dump(R, open(f"{OUT}/result.json", "w"), indent=1)
model.set_ddpm_inference_steps(num_steps=7)
for name, (texts, voices) in {"b1_med": ([MED], [[V1]]), "b1_dialog": ([DIALOG], [[V1, V2]]),
                              "b4_mixed": ([MED, DIALOG, MED, DIALOG], [[V1], [V1, V2], [V2], [V2, V1]])}.items():
    mode(); w0, a0 = gen(texts, voices)
    mode(merged=True, fewrow=True, cache=True); w3, a3 = gen(texts, voices); mode()
    s0 = sum(len(x) for x in a0) / 24000; s3 = sum(len(x) for x in a3) / 24000
    R[f"B7_{name}"] = {"s_per_audio_s": {"upstream": round(w0 / s0, 3), "all3": round(w3 / s3, 3)},
                       "time_saved_pct": round(100 * (1 - (w3 / s3) / (w0 / s0)), 1), "audio_s": [round(s0, 1), round(s3, 1)]}
    for i, (x, y) in enumerate(zip(a0, a3)):
        proc.save_audio(x.view(1, -1), output_path=f"{OUT}/{name}_{i}_upstream_s7.wav"); proc.save_audio(y.view(1, -1), output_path=f"{OUT}/{name}_{i}_all3_s7.wav")
    log(f"B7_{name}", R[f"B7_{name}"]); json.dump(R, open(f"{OUT}/result.json", "w"), indent=1)
log("DONE")
