#!/usr/bin/env python
"""test_tail_hold.py: what vv_fast's tail hold adds to a take, measured against upstream. Deterministic mode.
Each case (script x voice x seed; batch 1, greedy, cfg 1.3, 10 diffusion steps) is rendered three times: upstream; the merged loop
with EXACT_DUAL and the tail hold OFF (control); the merged loop with EXACT_DUAL and the tail hold ON (vv_fast._TAIL as shipped).
EXACT_DUAL runs the two CFG passes separately inside the merged loop (as test_merged2 part A), so the tail hold is the only
difference between the last two renders.
Checks (one PASS/FAIL line each):
  control  hold off: bit-identical to upstream in every case.
  prefix   hold on: the first len(upstream) samples are bit-identical to upstream (else the first differing sample is reported).
  extra    hold on: audio past upstream's end appears exactly in the cases where a hold fired (vv_fast._TAIL_LOG).
  trigger  a hold fired exactly in the cases whose upstream take ends with its last 20 ms over _TAIL[1] dBFS.
  bound    the audio past upstream's end is at most _TAIL[0] frames (0.8 s at [6, -60]), as the README states.
  tail     in a held case the take's last 20 ms is at or under _TAIL[1] dBFS, unless a hold cap was reached.
Levels (RMS and peak dBFS of the added audio, and of each added frame) are in result.json.
Run:  python tests/test_tail_hold.py OUT --voices VOICE1.wav VOICE2.wav [--model PATH] [--seeds 1234 7] [--scripts ...]
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import json, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common


def extra_args(ap):
    ap.add_argument("--weights", default="best", choices=["best", "standard"], help="vv_fast.weights mode applied to the loaded model, so "
                    "upstream's generate and the merged loop run the same quantized layers (default best = bf16)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1234, 7], help="seeds, each run for every script and voice (default 1234 7)")
    ap.add_argument("--scripts", nargs="+", default=None,
                    help="single-speaker scripts ('Speaker 1: ...'); default: --short, and each line of --dialog as Speaker 1")


args = common.parse_args(__doc__.splitlines()[0], extra=extra_args)
OUT = args.out
import torch
torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
from vibevoice.modular.modeling_vibevoice_inference import VibeVoiceForConditionalGenerationInference
from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor
from vibevoice_turbo import vv_fast

SR, FRAME = 24000, 3200          # one speech frame = 3200 samples (0.133 s)
HOLD = list(vv_fast._TAIL)       # the shipped setting, [frames in a row, dBFS]
SCRIPTS = args.scripts or [args.short] + ["Speaker 1: " + l.split(":", 1)[1].strip() for l in args.dialog.splitlines() if l.strip()]
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)

proc = VibeVoiceProcessor.from_pretrained(args.model)
model = VibeVoiceForConditionalGenerationInference.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
model.eval(); model.set_ddpm_inference_steps(num_steps=10); log("loaded"); log("weights", args.weights, vv_fast.weights(model, args.weights)[:2], "(mode applied, linears changed)")


def mode(name):
    vv_fast.unmerge(model); vv_fast.EXACT_DUAL = False; vv_fast._TAIL[0] = HOLD[0]
    if name != "upstream":
        vv_fast.merged_pass(model); vv_fast.EXACT_DUAL = True
        vv_fast._TAIL[0] = HOLD[0] if name == "hold_on" else 0


def gen(text, voice, seed):
    inputs = proc(text=[text], voice_samples=[[voice]], padding=True, return_tensors="pt", return_attention_mask=True)
    inputs = {k: (v.to("cuda") if torch.is_tensor(v) else v) for k, v in inputs.items()}
    del vv_fast._TAIL_LOG[:]     # a call with the hold off does not touch _TAIL_LOG, so clear it before every call
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    out = model.generate(**inputs, max_new_tokens=None, cfg_scale=1.3, tokenizer=proc.tokenizer,
                         generation_config={"do_sample": False}, verbose=False, is_prefill=True)
    return out.speech_outputs[0].float().cpu().flatten(), sorted(s for s, r in vv_fast._TAIL_LOG), bool(out.reach_max_step_sample[0])


def rms_db(x): return round(float(20 * torch.log10(x.double().pow(2).mean().sqrt() + 1e-9)), 1)
def peak_db(x): return round(float(20 * torch.log10(x.double().abs().max() + 1e-9)), 1)


def first_diff(a, b):
    """first sample index where a and b differ (over the shorter length, then the length itself), or None if identical"""
    n = min(len(a), len(b)); d = (a[:n] != b[:n]).nonzero()
    return int(d[0]) if len(d) else (None if len(a) == len(b) else n)


def max_run(steps):
    run = best = 0
    for i, s in enumerate(steps):
        run = run + 1 if i and s == steps[i - 1] + 1 else 1; best = max(best, run)
    return best


R = {"model": args.model, "voices": args.voices, "seeds": args.seeds, "scripts": SCRIPTS, "tail": HOLD, "cases": []}
mode("upstream"); gen(SCRIPTS[0], args.voices[0], args.seeds[0])   # warm-up
for si, text in enumerate(SCRIPTS):
    for v in args.voices:
        for seed in args.seeds:
            name = f"s{si}_{os.path.splitext(os.path.basename(v))[0]}_{seed}"
            mode("upstream"); up, _, cap_u = gen(text, v, seed)
            mode("hold_off"); ctl, log_off, _ = gen(text, v, seed)
            mode("hold_on"); hold, holds, cap_h = gen(text, v, seed)
            mode("upstream")
            n = len(up); ext = hold[n:] if len(hold) >= n else hold[:0]
            c = {"name": name, "script": si, "voice": os.path.basename(v), "seed": seed,
                 "upstream_s": round(n / SR, 3), "hold_on_s": round(len(hold) / SR, 3),
                 "control_identical": bool(len(ctl) == n and torch.equal(ctl, up)), "control_first_diff": first_diff(ctl, up),
                 "prefix_identical": bool(len(hold) >= n and torch.equal(hold[:n], up)), "prefix_first_diff": first_diff(hold[:n], up),
                 "holds": holds, "n_holds": len(holds), "max_run": max_run(holds),
                 "cap": bool(len(holds) and (max_run(holds) >= HOLD[0] or len(holds) >= 3 * HOLD[0])),
                 "extra_samples": len(ext), "extra_frames": round(len(ext) / FRAME, 3), "extra_s": round(len(ext) / SR, 3),
                 "upstream_last20ms_db": rms_db(up[-480:]), "hold_on_last20ms_db": rms_db(hold[-480:]),
                 "step_cap": [cap_u, cap_h]}
            if len(ext):
                c.update(extra_rms_db=rms_db(ext), extra_peak_db=peak_db(ext),
                         extra_frame_rms_db=[rms_db(ext[i:i + FRAME]) for i in range(0, len(ext), FRAME)],
                         extra_frame_last20ms_db=[rms_db(ext[i:i + FRAME][-480:]) for i in range(0, len(ext), FRAME)])
            R["cases"].append(c)
            proc.save_audio(up.view(1, -1), output_path=f"{OUT}/{name}_upstream.wav")
            proc.save_audio(hold.view(1, -1), output_path=f"{OUT}/{name}_hold.wav")
            log(name, {k: c[k] for k in ("upstream_s", "control_identical", "prefix_identical", "holds", "extra_s", "upstream_last20ms_db",
                                         "hold_on_last20ms_db")}, {k: c[k] for k in ("extra_rms_db", "extra_peak_db") if k in c})
            json.dump(R, open(f"{OUT}/result.json", "w"), indent=1)

C = R["cases"]; held = [c for c in C if c["n_holds"]]
checks = {
    "control": all(c["control_identical"] for c in C),
    "prefix": all(c["prefix_identical"] for c in C),
    "extra": all((c["extra_samples"] > 0) == (c["n_holds"] > 0) for c in C),
    "trigger": all((c["n_holds"] > 0) == (c["upstream_last20ms_db"] > HOLD[1]) for c in C),
    "bound": all(c["extra_samples"] <= HOLD[0] * FRAME for c in C),
    "tail": all(c["hold_on_last20ms_db"] <= HOLD[1] or c["cap"] for c in held) if held else None,   # None: no hold fired, nothing to check
}
R["summary"] = {"cases": len(C), "held_cases": len(held), "holds_total": sum(c["n_holds"] for c in C),
                "extra_s_max": max([c["extra_s"] for c in C] or [0]),
                "frames_beyond_holds": [c["name"] for c in C if c["extra_samples"] > c["n_holds"] * FRAME],
                "checks": {k: "NOT RUN" if v is None else "PASS" if v else "FAIL" for k, v in checks.items()}}
json.dump(R, open(f"{OUT}/result.json", "w"), indent=1)
detail = {
    "control": f"{sum(c['control_identical'] for c in C)}/{len(C)} cases bit-identical to upstream with the hold off",
    "prefix": f"{sum(c['prefix_identical'] for c in C)}/{len(C)} cases: first len(upstream) samples bit-identical with the hold on",
    "extra": f"{len(held)} cases held; added audio in exactly those: {checks['extra']}",
    "trigger": f"holds fired iff upstream's last 20 ms > {HOLD[1]} dBFS: {sum((c['n_holds'] > 0) == (c['upstream_last20ms_db'] > HOLD[1]) for c in C)}/{len(C)}",
    "bound": f"max added audio {R['summary']['extra_s_max']} s (bound {HOLD[0] * FRAME / SR:.2f} s)",
    "tail": f"held cases ending at or under {HOLD[1]} dBFS (or capped): {sum(c['hold_on_last20ms_db'] <= HOLD[1] or c['cap'] for c in held)}/{len(held)}",
}
for k, v in checks.items():
    print(f"{'NOT RUN' if v is None else 'PASS' if v else 'FAIL'} {k}: {detail[k]}", flush=True)
log("DONE")
