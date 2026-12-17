#!/usr/bin/env python
"""test_n2.py: chunk N2, the native diffusion sampling loop (vv_native.sample_rows) against vv_fast._sample_rows inside real renders.

  C  solver   the per-step coefficients read off the scheduler reproduce the scheduler: 7 steps on random float64 inputs.
  A  parity   one take driven by the Python loop; on every frame the native loop runs first on the same condition and the same
              noise (the row generator's state is put back), then Python. Per frame: the latent's relative error, cosine and
              largest difference, and the sync-timed ms of each.
  B  driving  the same take with the native diffusion loop and the native LM step driving: ms per step against Python's, the
              token sequences compared, call counts. Wavs are kept.
Run:  python native/test_n2.py OUT --model ID --voices-dir DIR [--tree ROOT]   (after native/build.sh; guards are off)"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--model", required=True); ap.add_argument("--voices-dir", required=True)
ap.add_argument("--tree", default=ROOT); ap.add_argument("--voice", default="en-Carter_man.wav"); a = ap.parse_args()
OUT = os.path.abspath(a.out); os.makedirs(OUT, exist_ok=True); sys.path.insert(0, os.path.join(a.tree, "tests")); sys.path.insert(0, a.tree)
from serve_harness import load_serve
ns = load_serve(a.tree, a.model, OUT, a.voices_dir, extra=["--weights", "best"])
import torch
from vibevoice_turbo import vv_fast, vv_native
model = ns["model"]; R = {"checks": {}}
def check(k, ok, d=""): R["checks"][k] = bool(ok); print(f"{'PASS' if ok else 'FAIL'} {k}: {d}", flush=True)
LONG = ("Speaker 1: The lighthouse on the north point has no keeper now, but the lamp still turns every night. Rain fell on the harbour all morning, "
        "and the boats stayed tied up along the quay. By noon the wind had dropped, and the gulls came back to the wall above the fish market, "
        "where the old men sat and argued about the tide.")
SHORT = "Speaker 1: The boats stayed tied up along the quay all morning."
TOK = []; _orig = vv_fast.row_multinomial
def counting(p, g): t = _orig(p, g); TOK.append(t.clone() if torch.is_tensor(t) else torch.as_tensor(t)); return t
vv_fast.row_multinomial = counting
def render(tag, text=LONG):
    j = ns["confine"](ns["request_jobs"]("/batch", {"jobs": [{"text": text, "speakers": [a.voice], "out": f"n2_{tag}.wav", "seed": 1234, "autocorrect": False}]}))
    TOK.clear(); torch.cuda.synchronize(); t = time.perf_counter(); res = ns["render_batch"](j); torch.cuda.synchronize(); w = time.perf_counter() - t
    toks = [int(x.reshape(-1)[0]) for x in TOK]
    r = {"wall_s": round(w, 2), "steps": len(toks), "ms_per_step": round(1000 * w / max(len(toks), 1), 1), "audio_s": res[0].get("audio_s"), "error": res[0].get("error")}
    print(tag, r, flush=True); return r, toks
PY = vv_fast._sample_rows
R["warm"], _ = render("warm", SHORT)
R["py1"], tok_py = render("py1")

# ---- C: the coefficients against the scheduler, float64
import copy
sch = model.model.noise_scheduler; head = model.model.prediction_head
st, _ = vv_fast._diff_tables(model, head, torch.zeros(2, 1, device="cuda", dtype=torch.bfloat16))
co = vv_native.solver_coefficients(sch, st); R["coef"] = co
s2 = copy.deepcopy(sch); vv_fast._sch_reset(s2, st); g = torch.Generator().manual_seed(7)
x = torch.randn(1, 64, generator=g, dtype=torch.float64); xs = x.clone(); mp = None; worst = 0.0
for k, t in enumerate(st[2]):
    e = torch.randn(1, 64, generator=g, dtype=torch.float64)
    ref = s2.step(e, t, x).prev_sample
    mine = co[k][0] * xs + co[k][1] * e + (co[k][2] * mp if k > 0 else 0); mp = co[k][3] * xs + co[k][4] * e
    worst = max(worst, float((mine - ref).abs().max() / ref.abs().max())); x, xs = ref, mine
check("C coefficients reproduce the scheduler", worst < 1e-5, f"largest relative difference over {len(co)} chained steps {worst:.2e}")

# ---- A: parity, frame by frame
vv_native.bind_diffusion(model); FR = []
def rel(x, y): x, y = x.double(), y.double(); return float((x - y).norm() / y.norm().clamp_min(1e-30))
def cos(x, y): x, y = x.double().flatten(), y.double().flatten(); return float((x @ y) / (x.norm() * y.norm()).clamp_min(1e-30))
def compare(m, condition, neg_condition, cfg_scale, rows):
    rl = rows if isinstance(rows, list) else rows.tolist(); gens = [vv_fast._ROWGEN[0][r] for r in rl] if vv_fast._ROWGEN[0] is not None else []
    states = [g_.get_state() for g_ in gens]
    torch.cuda.synchronize(); t = time.perf_counter(); out = vv_native.sample_rows(m, condition, neg_condition, cfg_scale, rows); torch.cuda.synchronize(); tn = time.perf_counter() - t
    for g_, s_ in zip(gens, states): g_.set_state(s_)
    torch.cuda.synchronize(); t = time.perf_counter(); ref = PY(m, condition, neg_condition, cfg_scale, rows); torch.cuda.synchronize(); tp = time.perf_counter() - t
    if out is not None:
        FR.append({"rel": rel(out, ref), "cos": cos(out, ref), "max_abs": float((out.float() - ref.float()).abs().max()), "scale": float(ref.float().abs().max()), "ms_native": 1000 * tn, "ms_python": 1000 * tp})
    return ref
R["patched_generates"] = vv_native.patch_name("_sample_rows", compare)
vv_native.STATS.update(diff_native=0, diff_fallback=0)
R["cmp"], tok_cmp = render("cmp"); n = len(FR); R["A"] = {"frames_compared": n, "fallbacks": vv_native.STATS["diff_fallback"]}
if n:
    mx = lambda k: max(f[k] for f in FR); med = lambda k: sorted(f[k] for f in FR)[n // 2]
    A = R["A"]; A.update({"rel_median": med("rel"), "rel_max": mx("rel"), "cos_min": min(f["cos"] for f in FR), "max_abs": mx("max_abs"), "latent_scale": mx("scale"),
                          "ms_native_median": med("ms_native"), "ms_python_median": med("ms_python")})
    json.dump(FR, open(os.path.join(OUT, "n2_frames.json"), "w")); print("A", json.dumps(A), flush=True)
check("A every frame compared", n > 0 and R["A"]["fallbacks"] == 0 and n >= R["py1"]["steps"] - 12, f"{n} frames, {R['A']['fallbacks']} fallbacks; the take has {R['py1']['steps']} steps")
check("A the compare run renders the Python take", tok_cmp == tok_py, f"{len(tok_cmp)} vs {len(tok_py)} tokens")
if n:
    check("A latents", A["cos_min"] > 0.995 and A["rel_max"] < 0.1, f"relative error median {A['rel_median']:.5f} max {A['rel_max']:.5f}; cosine min {A['cos_min']:.6f}; largest difference {A['max_abs']:.4f} where latents reach {A['latent_scale']:.2f}")
    print(f"TIME diffusion loop per frame, synced: native median {A['ms_native_median']:.2f} ms, Python median {A['ms_python_median']:.2f} ms", flush=True)

# ---- B: native diffusion + native LM step driving
vv_native.patch_name("_sample_rows", PY)
vv_native.STATS.update(native=0, fallback=0, why={}, diff_native=0, diff_fallback=0)
R["patched_diff"] = vv_native.install_diffusion(model)
R["dif1"], tok_d1 = render("dif1"); R["stats_dif1"] = json.loads(json.dumps(vv_native.STATS))
vv_native.install(model)
R["both1"], tok_b1 = render("both1"); R["both2"], tok_b2 = render("both2"); R["stats_both"] = json.loads(json.dumps(vv_native.STATS))
vv_native.uninstall(); vv_native.uninstall_diffusion(); R["py2"], tok_py2 = render("py2")
first = lambda x, y: next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), None)
R["B"] = {"tokens_python": len(tok_py), "tokens_diffusion_native": len(tok_d1), "tokens_both_native": len(tok_b1), "first_difference_diffusion": first(tok_d1, tok_py),
          "first_difference_both": first(tok_b1, tok_py), "both_repeats": tok_b1 == tok_b2, "python_repeats": tok_py == tok_py2}
print("B", json.dumps(R["B"]), "stats", R["stats_dif1"], R["stats_both"], flush=True)
check("B native diffusion calls made, no fallback", R["stats_dif1"]["diff_native"] > 0 and R["stats_dif1"]["diff_fallback"] == 0, str(R["stats_dif1"]))
check("B no error", not any(R[k]["error"] for k in ("dif1", "both1", "both2", "py1", "py2")), "")
check("B python take repeats itself", tok_py == tok_py2, "the comparison's reference")
print(f"TIME whole loop, ms per step: Python {R['py1']['ms_per_step']} / {R['py2']['ms_per_step']}; native diffusion {R['dif1']['ms_per_step']}; native diffusion + LM {R['both1']['ms_per_step']} / {R['both2']['ms_per_step']}", flush=True)
json.dump(R, open(os.path.join(OUT, "n2_result.json"), "w"), indent=1)
bad = [k for k, v in R["checks"].items() if not v]; print(f"{len(R['checks']) - len(bad)} PASS, {len(bad)} FAIL of {len(R['checks'])}"); sys.exit(1 if bad else 0)
