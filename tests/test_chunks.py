#!/usr/bin/env python
"""test_chunks.py: deterministic-mode parity tests for the few-row LM head and the voice cache.

Few-row head PASS: few-row head output == base (bit-identical expected: same hidden states, same choices).
Voice cache PASS: cache-hit output == each-voice-alone live encode, bit-identical, in every case (and == upstream
  for a single voice); the converter's standalone tokenizer encodes == the in-model tokenizer; misses are 0 after build.
Cases: 1 voice, 2 voices, and batch 2 with voices of different lengths (padding).
Run:  python tests/test_chunks.py OUT --voices VOICE1.wav VOICE2.wav [--model PATH]
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import json, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
args = common.parse_args(__doc__.splitlines()[0])
OUT = args.out
os.environ["VV_VOICECACHE"] = os.path.join(OUT, "cache")
os.environ["VV_MODEL"] = args.model
import torch
torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
from vibevoice.modular.modeling_vibevoice_inference import VibeVoiceForConditionalGenerationInference
from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor
from vibevoice_turbo import vv_fast, vv_voicecache

MODEL = args.model
V1, V2 = args.voices
SHORT, MED, DIALOG = args.short, args.med, args.dialog
CASES = {"one_voice": ([SHORT], [[V1]]), "two_voices": ([DIALOG], [[V1, V2]]),
         "batch2_padded": ([MED, DIALOG], [[V1], [V1, V2]])}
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
        r.append({"len": [len(x), len(y)], "identical": len(x) == len(y) and bool(torch.equal(x, y)),
                  "max_abs_diff": round(float((x[:n] - y[:n]).abs().max()), 6) if n else None})
    return r

def set_mode(fewrow, cache):
    """cache: None = upstream encode, "live" = each voice alone, live (reference), "cache" = cache lookup."""
    vv_fast.few_row_head(model, proc.tokenizer) if fewrow else vv_fast.restore(model)
    if "_process_speech_inputs" in model.__dict__: del model._process_speech_inputs
    if cache:
        os.environ["VV_VOICECACHE_LIVE"] = "1" if cache == "live" else "0"; vv_voicecache.install(model)

R = {"model": MODEL, "voices": [V1, V2]}
# converter: standalone tokenizer vs the in-model one, on both voices
t = time.time(); tok = vv_voicecache._load_tokenizer(); R["converter_tokenizer_load_s"] = round(time.time() - t, 1)
t = time.time(); built = vv_voicecache.build([V1, V2], tok=tok, proc=proc); R["converter_build_s"] = round(time.time() - t, 2)
R["converter"] = built
for p, v in built.items():
    m_cache = torch.load(vv_voicecache._path(v["key"]))["mean"]
    wav = proc.audio_normalizer(proc.audio_processor._load_audio_from_path(p))
    row = torch.tensor(wav, dtype=torch.float32).to(torch.bfloat16); n = v["frames"]
    m_model = vv_voicecache.encode_one(model.model.acoustic_tokenizer, row, "cuda", torch.bfloat16).cpu()
    R.setdefault("standalone_vs_model_encoder", {})[p] = bool(torch.equal(m_cache, m_model))
del tok; torch.cuda.empty_cache()
# live encode cost per request (one voice, as upstream does on every request)
x = torch.tensor(proc.audio_normalizer(proc.audio_processor._load_audio_from_path(V1)), dtype=torch.float32).to("cuda", torch.bfloat16).view(1, 1, -1)
torch.cuda.synchronize(); t = time.time()
for _ in range(3): model.model.acoustic_tokenizer.encode(x)
torch.cuda.synchronize(); R["live_encode_one_voice_s"] = round((time.time() - t) / 3, 3); R["voice1_ref_s"] = round(x.numel() / 24000, 1)
log("converter", R)

gen([SHORT], [[V1]])  # warmup
for name, (texts, voices) in CASES.items():
    set_mode(False, None); w0, a0 = gen(texts, voices)
    vv_voicecache.LIVE_LENGTHS = [len(proc.audio_normalizer(proc.audio_processor._load_audio_from_path(v))) for vs in voices for v in vs]
    set_mode(False, "live"); w2, a2 = gen(texts, voices); vv_voicecache.LIVE_LENGTHS = None
    vv_voicecache.STATS.update(hit=0, miss=0, live=0)
    set_mode(False, "cache"); w3, a3 = gen(texts, voices)
    set_mode(True, "cache"); w13, a13 = gen(texts, voices)
    set_mode(False, None)
    R[name] = {"cache_vs_alone_live": cmp(a2, a3), "both_vs_alone_live": cmp(a2, a13), "alone_live_vs_upstream": cmp(a0, a2),
               "cache_stats": dict(vv_voicecache.STATS),
               "wall": {"upstream": round(w0, 2), "alone_live": round(w2, 2), "cache": round(w3, 2), "cache_fewrow": round(w13, 2)},
               "audio_s": [round(len(a) / 24000, 2) for a in a0]}
    log(name, json.dumps(R[name]))
    json.dump(R, open(f"{OUT}/result.json", "w"), indent=1)
log("DONE")
