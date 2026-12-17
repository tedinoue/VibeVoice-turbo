#!/usr/bin/env python
"""test_t3.py: chunk T3, voice encoding natively: the acoustic tokenizer's encoder over a whole voice clip (what
model._process_speech_inputs computes without a cache, one voice at its exact length) and the acoustic connector.

  A  encoder   real voice clips (every wav of --voices-dir, loaded and normalised by the processor as a render does) and
               synthetic lengths around the frame boundary. For each: native encode_clip, the tokenizer's own
               non-streaming encode in bf16 on the GPU, and a float32 copy of the encoder on the CPU. Checks: the frame
               count is ceil(samples / 3200); native is no further from float32 than twice torch-bf16 (whole clip, and
               per frame: median and max over all frames of all clips; and each loud frame on its own).
               Reported, not checked: native with chunks of 1 frame against chunks of 8.
  B  connector the acoustic connector natively against the module, on (latent + bias) * scale of the real means, and
               the semantic connector on random features: against the module (bf16) and against a float32 copy.
  C  time      ms to encode each clip, native and torch (synced).
Run:  python native/test_t3.py OUT --model ID --voices-dir DIR [--tree ROOT]   (after native/build.sh)"""
import argparse, copy, glob, json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--model", required=True); ap.add_argument("--voices-dir", required=True)
ap.add_argument("--tree", default=ROOT); a = ap.parse_args()
OUT = os.path.abspath(a.out); os.makedirs(OUT, exist_ok=True); sys.path.insert(0, os.path.join(a.tree, "tests")); sys.path.insert(0, a.tree)
from serve_harness import load_serve
ns = load_serve(a.tree, a.model, OUT, a.voices_dir, extra=["--weights", "best"])
import torch
from vibevoice_turbo import vv_native
from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor
model = ns["model"]; inner = model.model; at = inner.acoustic_tokenizer; dev = next(at.parameters()).device; R = {"checks": {}, "clips": []}
def check(k, ok, d=""): R["checks"][k] = bool(ok); print(f"{'PASS' if ok else 'FAIL'} {k}: {d}", flush=True)
def rel(x, y): x, y = x.double().flatten().cpu(), y.double().flatten().cpu(); return float((x - y).norm() / y.norm().clamp_min(1e-30))
def cos(x, y): x, y = x.double().flatten().cpu(), y.double().flatten().cpu(); return float((x @ y) / (x.norm() * y.norm()).clamp_min(1e-30))
proc = VibeVoiceProcessor.from_pretrained(a.model); HOP = 3200
enc32 = copy.deepcopy(at.encoder).float().cpu()
clips = []
for f in sorted(glob.glob(os.path.join(a.voices_dir, "*.wav"))):
    w = proc.audio_normalizer(proc.audio_processor._load_audio_from_path(f)); clips.append((os.path.basename(f), torch.from_numpy(w).float()))
g = torch.Generator().manual_seed(7); base = clips[0][1]
for n in (1, 2, 100, 3199, 3200, 3201, 6399, 6400, 6401, 8 * 3200, 8 * 3200 + 1, 16 * 3200 - 1, 17 * 3200 + 1234):
    clips.append((f"speech[{n}]", base[24000: 24000 + n].clone()))
for n in (3200, 5000, 30000): clips.append((f"noise[{n}]", 0.1 * torch.randn(n, generator=g)))
clips.append(("silence[10000]", torch.zeros(10000))); clips.append(("quiet[10000]", 1e-4 * torch.randn(10000, generator=g)))
FR = []; means = []
with torch.no_grad():
    vv_native.encode_clip(model, clips[0][1][:HOP * 3].to(dev, torch.bfloat16))   # binds and warms
    for name, w in clips:
        wb = w.to(dev, torch.bfloat16); n = wb.numel(); frames = math.ceil(n / HOP)
        torch.cuda.synchronize(); t = time.perf_counter(); nat = vv_native.encode_clip(model, wb); torch.cuda.synchronize(); tn = time.perf_counter() - t
        t = time.perf_counter(); tor = at.encode(wb.view(1, 1, -1)).mean[0]; torch.cuda.synchronize(); tt = time.perf_counter() - t
        ref = enc32(wb.float().cpu().view(1, 1, -1)).permute(0, 2, 1)[0]
        nat1 = vv_native.encode_clip(model, wb, chunk_frames=1) if n <= 40 * HOP else None
        c = {"clip": name, "samples": n, "frames_expected": frames, "frames_native": nat.shape[0], "frames_torch": tor.shape[0], "f32_native": rel(nat, ref), "f32_torch": rel(tor, ref),
             "native_vs_torch": rel(nat, tor), "cos_native_torch": cos(nat, tor), "chunk1_vs_chunk8": None if nat1 is None else rel(nat1, nat), "ms_native": round(1000 * tn, 1), "ms_torch": round(1000 * tt, 1),
             "peak": float(w.abs().max())}
        if nat.shape == ref.shape == tor.shape:
            pad = torch.cat([w, torch.zeros(frames * HOP - n)]).view(frames, HOP)
            for i in range(frames):
                FR.append({"clip": name, "frame": i, "peak": float(pad[i].abs().max()), "f32_native": rel(nat[i], ref[i]), "f32_torch": rel(tor[i], ref[i]), "nt": rel(nat[i], tor[i]), "cos": cos(nat[i], tor[i])})
        R["clips"].append(c); means.append((name, nat, tor, ref)); print(json.dumps(c), flush=True)
C = R["clips"]; n = len(FR); med = lambda k, F=FR: sorted(f[k] for f in F)[len(F) // 2]; mx = lambda k, F=FR: max(f[k] for f in F)
check("A frame counts", all(c["frames_native"] == c["frames_expected"] == c["frames_torch"] for c in C), f"{len(C)} clips, {sum(c['frames_expected'] for c in C)} frames")
real = [c for c in C if c["clip"].endswith(".wav")]
check("A whole clips against float32, real voices", all(c["f32_native"] <= 2 * c["f32_torch"] for c in real),
      "; ".join(f"{c['clip'][:12]} native {c['f32_native']:.4f} torch {c['f32_torch']:.4f}" for c in real))
check("A whole clips against float32, synthetic lengths", all(c["f32_native"] <= max(2 * c["f32_torch"], 0.02) for c in C if not c["clip"].endswith(".wav")),
      "worst: " + max((f"{c['clip']} native {c['f32_native']:.4f} torch {c['f32_torch']:.4f}" for c in C if not c["clip"].endswith(".wav")), key=lambda s: float(s.split("native ")[1].split()[0])))
check("A frames against float32", n > 100 and med("f32_native") <= 2 * med("f32_torch") and mx("f32_native") <= 2 * mx("f32_torch"),
      f"{n} frames: native median {med('f32_native'):.5f} max {mx('f32_native'):.4f}; torch-bf16 median {med('f32_torch'):.5f} max {mx('f32_torch'):.4f}")
L = [f for f in FR if f["peak"] > 0.05]
# Per loud frame the reference is float32 too: torch-bf16 is itself up to 5% from float32 on some loud frames of a whole clip, so
# native against torch (reported) is two such errors, not a measure of native.
over = [f for f in L if f["f32_native"] > max(2 * f["f32_torch"], 0.02)]
check("A loud frames, each against float32", len(L) > 100 and not over, f"{len(L)} frames: {len(over)} with native further than twice torch-bf16 (and over 0.02); native max {max(f['f32_native'] for f in L):.4f}, torch-bf16 max {max(f['f32_torch'] for f in L):.4f}; "
      f"native against torch: relative error max {max(f['nt'] for f in L):.4f}, cosine min {min(f['cos'] for f in L):.5f}")
c18 = [c["chunk1_vs_chunk8"] for c in C if c["chunk1_vs_chunk8"] is not None]
print(f"INFO chunks of 1 frame against chunks of 8: relative difference median {sorted(c18)[len(c18) // 2]:.5f} max {max(c18):.5f} over {len(c18)} clips", flush=True)
worst = sorted(FR, key=lambda f: -f["f32_native"])[:5]; print("INFO worst native frames:", json.dumps(worst), flush=True)
# ---- B
with torch.no_grad():
    B = []
    for name, nat, tor, ref in means:
        if not name.endswith(".wav"): continue
        feats = ((tor + inner.speech_bias_factor.to(dev)) * inner.speech_scaling_factor.to(dev)).contiguous()
        py = inner.acoustic_connector(feats); nv = vv_native.connector(inner.acoustic_connector, feats)
        r32 = copy.deepcopy(inner.acoustic_connector).float().cpu()(feats.float().cpu())
        B.append({"clip": name, "native_vs_module": rel(nv, py), "max_abs": float((nv.float() - py.float()).abs().max()), "scale": float(py.float().abs().max()), "f32_native": rel(nv, r32), "f32_torch": rel(py, r32)})
    xs = torch.randn(50, inner.semantic_connector.fc1.weight.shape[1], generator=g).to(dev, torch.bfloat16)
    py = inner.semantic_connector(xs); nv = vv_native.connector(inner.semantic_connector, xs); r32 = copy.deepcopy(inner.semantic_connector).float().cpu()(xs.float().cpu())
    S = {"native_vs_module": rel(nv, py), "f32_native": rel(nv, r32), "f32_torch": rel(py, r32)}
R["B"] = {"acoustic": B, "semantic": S}; print("B", json.dumps(R["B"]), flush=True)
check("B acoustic connector against float32", all(b["f32_native"] <= 2 * b["f32_torch"] + 1e-4 for b in B), f"native max {max(b['f32_native'] for b in B):.5f}; module max {max(b['f32_torch'] for b in B):.5f}; native against module max {max(b['native_vs_module'] for b in B):.5f}")
check("B semantic connector against float32", S["f32_native"] <= 2 * S["f32_torch"] + 1e-4, json.dumps(S))
print("TIME per clip, ms (native / torch): " + "; ".join(f"{c['clip'][:10]} {c['samples'] / 24000:.1f}s {c['ms_native']} / {c['ms_torch']}" for c in real), flush=True)
json.dump(R, open(os.path.join(OUT, "t3_result.json"), "w"), indent=1); json.dump(FR, open(os.path.join(OUT, "t3_frames.json"), "w"))
bad = [k for k, v in R["checks"].items() if not v]; print(f"{len(R['checks']) - len(bad)} PASS, {len(bad)} FAIL of {len(R['checks'])}"); sys.exit(1 if bad else 0)
