#!/usr/bin/env python
"""test_merged.py: parity test for vv_fast.merged_pass (merged CFG pass). Deterministic mode.
1. Anchors: merged_pass builds (each upstream edit found exactly once).
2. Step parity: on every merged step, the merged hidden states vs upstream's two separate forwards from the
   SAME state (DEBUG_STEPS). Expect bf16-level differences only: the batched GEMMs (M=2B vs M=B) may round
   differently; nothing else differs.
3. End to end, upstream vs merged: audio length, max sample diff, merged repeatable, wall per audio second.
   Then all three (few-row + cache + merged) vs upstream. WAVs written for listening.
The tail hold (part of the merged generate) is off unless --tail-hold: it renders frames upstream does not.
Run:  python tests/test_merged.py OUT --voices VOICE1.wav VOICE2.wav [--model PATH]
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
CASES = {"med": ([MED], [[V1]]), "dialog": ([DIALOG], [[V1, V2]]), "batch2": ([MED, DIALOG], [[V1], [V1, V2]])}
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)

proc = VibeVoiceProcessor.from_pretrained(MODEL)
model = VibeVoiceForConditionalGenerationInference.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
model.eval(); model.set_ddpm_inference_steps(num_steps=10); log("loaded")

def gen(texts, voices):
    inputs = proc(text=texts, voice_samples=voices, padding=True, return_tensors="pt", return_attention_mask=True)
    inputs = {k: (v.to("cuda") if torch.is_tensor(v) else v) for k, v in inputs.items()}
    torch.manual_seed(1234); torch.cuda.manual_seed_all(1234); torch.cuda.synchronize(); t = time.time()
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

def mode(merged=False, fewrow=False, cache=False):
    vv_fast.unmerge(model); vv_fast.restore(model)
    if "_process_speech_inputs" in model.__dict__: del model._process_speech_inputs
    if merged: vv_fast.merged_pass(model)
    if fewrow: vv_fast.few_row_head(model, proc.tokenizer)
    if cache: os.environ["VV_VOICECACHE_LIVE"] = "0"; vv_voicecache.install(model)

R = {"model": MODEL, "voices": [V1, V2], "tail_hold": bool(args.tail_hold)}
mode(merged=True); R["anchors"] = "ok"; mode()
gen([SHORT], [[V1]])  # warmup

# 2. step parity on the short case
mode(merged=True); vv_fast.DEBUG_STEPS = []
gen([SHORT], [[V1]])
d = vv_fast.DEBUG_STEPS; vv_fast.DEBUG_STEPS = None; mode()
R["step_parity"] = {"merged_steps": len(d), "max_dpos": max(x[0] for x in d), "max_dneg": max(x[1] for x in d),
                    "median_dpos": sorted(x[0] for x in d)[len(d) // 2], "hidden_scale": max(x[2] for x in d),
                    "steps_exact": sum(1 for x in d if x[0] == 0 and x[1] == 0)}
log("step_parity", R["step_parity"]); json.dump(R, open(f"{OUT}/result.json", "w"), indent=1)

# 3. end to end
for name, (texts, voices) in CASES.items():
    mode(); w0, a0 = gen(texts, voices)
    mode(merged=True); w1, a1 = gen(texts, voices); w1b, a1b = gen(texts, voices)
    mode(merged=True, fewrow=True, cache=True); w3, a3 = gen(texts, voices)
    mode()
    sec = lambda a: sum(len(x) for x in a) / 24000
    R[name] = {"merged_vs_upstream": cmp(a0, a1), "merged_repeatable": cmp(a1, a1b), "all3_vs_upstream": cmp(a0, a3),
               "s_per_audio_s": {"upstream": round(w0 / sec(a0), 3), "merged": round(w1 / sec(a1), 3), "merged2": round(w1b / sec(a1b), 3),
                                 "all3": round(w3 / sec(a3), 3)},
               "wall": {"upstream": round(w0, 1), "merged": round(w1, 1), "all3": round(w3, 1)}}
    for i, (x, y, z) in enumerate(zip(a0, a1, a3)):
        proc.save_audio(x.view(1, -1), output_path=f"{OUT}/{name}{i}_upstream.wav")
        proc.save_audio(y.view(1, -1), output_path=f"{OUT}/{name}{i}_merged.wav")
        proc.save_audio(z.view(1, -1), output_path=f"{OUT}/{name}{i}_all3.wav")
    log(name, json.dumps(R[name])); json.dump(R, open(f"{OUT}/result.json", "w"), indent=1)
log("DONE")
