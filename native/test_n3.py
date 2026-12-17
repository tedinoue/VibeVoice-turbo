#!/usr/bin/env python
"""test_n3.py: chunk N3, the native streaming conv networks (acoustic decoder, semantic encoder) against the tokenizers' own
decode and encode inside real renders.

  A  parity   one take driven by the Python loop; on every frame each network runs natively first on the same input and
              streaming states (its new states are kept aside), then in Python. Per frame: the output's relative error, cosine
              and largest difference, and the largest relative error over the 34 new streaming states.
              The reference is a float32 copy of each network (CPU), run on every frame from the same input and states:
              the model's weights are bf16, but its arithmetic in float32 is what both bf16 engines approximate. On near-
              silent frames these networks turn one bf16 rounding into a large relative difference (the activations are a
              constant pattern over 3200 time steps, so rounding error adds up coherently; RMSNorm then rescales it), so
              native against torch alone cannot say which is off. The checks: on loud frames (audio peak above 0.05) native
              and torch agree closely; over all frames native is no further from float32 than twice torch-bf16 (median and
              max, outputs and states); and the decoder's audio never differs from torch's by more than 0.02 of full scale.
  B  driving  the same take with all native pieces driving (LM step, diffusion loop, both networks): ms per step against
              Python's, sync-timed ms of each network, token sequences compared, call counts. Wavs are kept.
Run:  python native/test_n3.py OUT --model ID --voices-dir DIR [--tree ROOT]   (after native/build.sh; guards are off)"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--model", required=True); ap.add_argument("--voices-dir", required=True)
ap.add_argument("--tree", default=ROOT); ap.add_argument("--voice", default="en-Carter_man.wav"); a = ap.parse_args()
OUT = os.path.abspath(a.out); os.makedirs(OUT, exist_ok=True); sys.path.insert(0, os.path.join(a.tree, "tests")); sys.path.insert(0, a.tree)
from serve_harness import load_serve
ns = load_serve(a.tree, a.model, OUT, a.voices_dir, extra=["--weights", "best"])
import torch
from vibevoice_turbo import vv_fast, vv_native
model = ns["model"]; at, st = model.model.acoustic_tokenizer, model.model.semantic_tokenizer; R = {"checks": {}}
def check(k, ok, d=""): R["checks"][k] = bool(ok); print(f"{'PASS' if ok else 'FAIL'} {k}: {d}", flush=True)
LONG = ("Speaker 1: The lighthouse on the north point has no keeper now, but the lamp still turns every night. Rain fell on the harbour all morning, "
        "and the boats stayed tied up along the quay. By noon the wind had dropped, and the gulls came back to the wall above the fish market, "
        "where the old men sat and argued about the tide.")
SHORT = "Speaker 1: The boats stayed tied up along the quay all morning."
TOK = []; _orig = vv_fast.row_multinomial
def counting(p, g): t = _orig(p, g); TOK.append(t.clone() if torch.is_tensor(t) else torch.as_tensor(t)); return t
vv_fast.row_multinomial = counting
def render(tag, text=LONG):
    j = ns["confine"](ns["request_jobs"]("/batch", {"jobs": [{"text": text, "speakers": [a.voice], "out": f"n3_{tag}.wav", "seed": 1234, "autocorrect": False}]}))
    TOK.clear(); torch.cuda.synchronize(); t = time.perf_counter(); res = ns["render_batch"](j); torch.cuda.synchronize(); w = time.perf_counter() - t
    toks = [int(x.reshape(-1)[0]) for x in TOK]
    r = {"wall_s": round(w, 2), "steps": len(toks), "ms_per_step": round(1000 * w / max(len(toks), 1), 1), "audio_s": res[0].get("audio_s"), "error": res[0].get("error")}
    print(tag, r, flush=True); return r, toks
R["warm"], _ = render("warm", SHORT)
R["py1"], tok_py = render("py1")

# ---- A: parity, frame by frame
hop = 1
for r_ in at.decoder.ratios: hop *= r_
vv_native.bind_net("dec", at.decoder, 1, at.config.vae_dim); vv_native.bind_net("enc", st.encoder, hop, 1)
R["layers"] = {k: len(vv_native._N[k]["slots"]) for k in ("dec", "enc")}
def rel(x, y): x, y = x.double().flatten().cpu(), y.double().flatten().cpu(); return float((x - y).norm() / y.norm().clamp_min(1e-30))
def cos(x, y): x, y = x.double().flatten().cpu(), y.double().flatten().cpu(); return float((x @ y) / (x.norm() * y.norm()).clamp_min(1e-30))
FR = {"dec": [], "enc": []}; OD, OE = at.decode, st.encode
# float32 copies of the two networks on the CPU: the reference both bf16 engines are measured against
import copy
def order(net):
    samp = net.upsample_layers if hasattr(net, "upsample_layers") else net.downsample_layers; out = []
    for i in range(len(net.depths)): out.append(samp[i][0]); out += [b.mixer.conv for b in net.stages[i]]
    return out + [net.head]
REF = {}
for name, net in (("dec", at.decoder), ("enc", st.encoder)):
    n32 = copy.deepcopy(net).float().cpu(); ids = [m.layer_id for m in order(net)]
    assert ids == [s_[0] for s_ in vv_native._N[name]["slots"]]
    REF[name] = (n32, ids, [m.layer_id for m in order(n32)])
from vibevoice.modular.modular_vibevoice_tokenizer import VibeVoiceTokenizerStreamingCache as SC
I0 = torch.tensor([0])
def compare(name, args, call, pick, peak, x32):
    if args is None: return call()
    c, idx = args[1]; before = dict(c.cache); n32, ids, ids32 = REF[name]
    out, states = vv_native.run_net(name, args[0], c, idx)
    ref = call(); rt = pick(ref)
    c32 = SC(); c32.cache = {(ids32[i], 0): before[(lid, idx)].float().cpu() for i, lid in enumerate(ids) if (lid, idx) in before}
    o32 = n32(x32, cache=c32, sample_indices=I0, use_cache=True).flatten()
    wn, wt, wkey, shapes = 0.0, 0.0, None, True
    for i, (key, sn) in enumerate(states):
        sp = c.cache.get(key); s32 = c32.cache[(ids32[i], 0)]
        if sp is None or tuple(sp.shape) != tuple(sn.shape): shapes = False; continue
        if float(s32.abs().max()) == 0: continue
        e = rel(sn, s32); wt = max(wt, rel(sp, s32))
        if e > wn: wn, wkey = e, i
    FR[name].append({"rel": rel(out, rt), "cos": cos(out, rt), "max_abs": float((out.float().flatten() - rt.float().flatten()).abs().max()), "scale": float(rt.float().abs().max()),
                     "peak": peak(rt), "f32_native": rel(out, o32), "f32_torch": rel(rt, o32), "state_f32_native": wn, "state_f32_torch": wt, "state_worst_layer": wkey, "state_shapes_equal": shapes})
    return ref
def cmp_decode(latents, cache=None, sample_indices=None, use_cache=False, debug=False):
    x = vv_native.decode_args(at, latents, cache, sample_indices, use_cache)
    return compare("dec", None if x is None else (x[0], (cache, x[1])), lambda: OD(latents, cache=cache, sample_indices=sample_indices, use_cache=use_cache, debug=debug),
                   lambda r: r, lambda rt: float(rt.float().abs().max()), None if x is None else latents.reshape(1, -1, 1).float().cpu())
def cmp_encode(audio, cache=None, sample_indices=None, use_cache=False, debug=False):
    x = vv_native.encode_args(st, audio, cache, sample_indices, use_cache)
    return compare("enc", None if x is None else (x[0], (cache, x[1])), lambda: OE(audio, cache=cache, sample_indices=sample_indices, use_cache=use_cache, debug=debug),
                   lambda r: r.mean, lambda rt: float(audio.float().abs().max()), None if x is None else audio.float().cpu())
at.decode = cmp_decode; st.encode = cmp_encode
R["cmp"], tok_cmp = render("cmp")
del at.__dict__["decode"]; del st.__dict__["encode"]
R["A"] = {}
for name in ("dec", "enc"):
    F = FR[name]; n = len(F)
    if not n: R["A"][name] = {"frames": 0}; continue
    mx = lambda k: max(f[k] for f in F); med = lambda k: sorted(f[k] for f in F)[n // 2]
    L = [f for f in F if f["peak"] > 0.05]
    A = R["A"][name] = {"frames": n, "loud_frames": len(L), "rel_median": med("rel"), "rel_max": mx("rel"),
                        "loud_rel_max": max((f["rel"] for f in L), default=None), "loud_cos_min": min((f["cos"] for f in L), default=None), "max_abs": mx("max_abs"), "scale": mx("scale"),
                        "f32_native_median": med("f32_native"), "f32_native_max": mx("f32_native"), "f32_torch_median": med("f32_torch"), "f32_torch_max": mx("f32_torch"),
                        "state_f32_native_median": med("state_f32_native"), "state_f32_native_max": mx("state_f32_native"), "state_f32_torch_median": med("state_f32_torch"), "state_f32_torch_max": mx("state_f32_torch"),
                        "worst_native_frame": max(range(n), key=lambda i: F[i]["f32_native"]), "state_shapes_equal": all(f["state_shapes_equal"] for f in F)}
    print("A", name, json.dumps(A), flush=True)
    label = "acoustic decoder" if name == "dec" else "semantic encoder"
    check(f"A {label}: every frame compared", n >= R["py1"]["steps"] - 12, f"{n} frames ({len(L)} loud); the take has {R['py1']['steps']} steps")
    check(f"A {label}: output on loud frames, native against torch", len(L) > 20 and A["loud_cos_min"] > 0.999 and A["loud_rel_max"] < 0.05, f"{len(L)} frames: relative error max {A['loud_rel_max']:.5f}; cosine min {A['loud_cos_min']:.6f}")
    check(f"A {label}: output against float32, all frames", A["f32_native_median"] <= 2 * A["f32_torch_median"] and A["f32_native_max"] <= 2 * A["f32_torch_max"],
          f"error against the float32 network: native median {A['f32_native_median']:.5f} max {A['f32_native_max']:.4f} (frame {A['worst_native_frame']}); torch-bf16 median {A['f32_torch_median']:.5f} max {A['f32_torch_max']:.4f}")
    check(f"A {label}: streaming states against float32", A["state_shapes_equal"] and A["state_f32_native_median"] <= 2 * A["state_f32_torch_median"] and A["state_f32_native_max"] <= 2 * A["state_f32_torch_max"],
          f"shapes equal {A['state_shapes_equal']}; worst of {R['layers'][name]} states per frame: native median {A['state_f32_native_median']:.4f} max {A['state_f32_native_max']:.4f}; torch-bf16 median {A['state_f32_torch_median']:.4f} max {A['state_f32_torch_max']:.4f}")
    if name == "dec": check("A acoustic decoder: audio difference in absolute terms", A["max_abs"] < 0.02, f"largest sample difference {A['max_abs']:.4f} of full scale (audio peak in the take {A['scale']:.3f})")
json.dump(FR, open(os.path.join(OUT, "n3_frames.json"), "w"))
check("A the compare run renders the Python take", tok_cmp == tok_py, f"{len(tok_cmp)} vs {len(tok_py)} tokens")

# ---- B: everything native driving
vv_native.STATS.update(native=0, fallback=0, why={}, diff_native=0, diff_fallback=0, net_native=0, net_fallback=0)
vv_native.install_nets(model)
R["nets1"], tok_n1 = render("nets1"); R["stats_nets"] = json.loads(json.dumps(vv_native.STATS))
vv_native.install(model); vv_native.install_diffusion(model)
R["all1"], tok_a1 = render("all1"); R["all2"], tok_a2 = render("all2"); R["stats_all"] = json.loads(json.dumps(vv_native.STATS))
TS = {}
def timed(name, fn):
    def w(*x, **k):
        torch.cuda.synchronize(); t = time.perf_counter(); r = fn(*x, **k); torch.cuda.synchronize(); TS.setdefault(name, []).append(1000 * (time.perf_counter() - t)); return r
    return w
nd, ne = at.decode, st.encode; at.decode = timed("decode", nd); st.encode = timed("encode", ne)
R["all_timed"], _ = render("all_timed"); at.decode = nd; st.encode = ne
R["ms_native_nets"] = {k: sorted(v)[len(v) // 2] for k, v in TS.items()}
vv_native.uninstall(); vv_native.uninstall_diffusion(); vv_native.uninstall_nets(model)
TS.clear(); at.decode = timed("decode", OD); st.encode = timed("encode", OE)
R["py_timed"], _ = render("py_timed"); del at.__dict__["decode"]; del st.__dict__["encode"]
R["ms_python_nets"] = {k: sorted(v)[len(v) // 2] for k, v in TS.items()}
R["py2"], tok_py2 = render("py2")
first = lambda x, y: next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), None)
R["B"] = {"tokens_python": len(tok_py), "tokens_nets_native": len(tok_n1), "tokens_all_native": len(tok_a1), "first_difference_nets": first(tok_n1, tok_py),
          "first_difference_all": first(tok_a1, tok_py), "all_repeats": tok_a1 == tok_a2, "python_repeats": tok_py == tok_py2}
print("B", json.dumps(R["B"]), "stats", R["stats_nets"], R["stats_all"], flush=True)
check("B native network calls made", R["stats_nets"]["net_native"] > 0, str(R["stats_nets"]))
check("B no error", not any(R[k]["error"] for k in ("nets1", "all1", "all2", "py1", "py2")), "")
check("B python take repeats itself", tok_py == tok_py2, "the comparison's reference")
print(f"TIME per frame, synced, median: acoustic decode native {R['ms_native_nets'].get('decode', 0):.2f} ms, Python {R['ms_python_nets'].get('decode', 0):.2f}; semantic encode native {R['ms_native_nets'].get('encode', 0):.2f} ms, Python {R['ms_python_nets'].get('encode', 0):.2f}", flush=True)
print(f"TIME whole loop, ms per step: Python {R['py1']['ms_per_step']} / {R['py2']['ms_per_step']}; native networks only {R['nets1']['ms_per_step']}; all native {R['all1']['ms_per_step']} / {R['all2']['ms_per_step']}", flush=True)
json.dump(R, open(os.path.join(OUT, "n3_result.json"), "w"), indent=1)
bad = [k for k, v in R["checks"].items() if not v]; print(f"{len(R['checks']) - len(bad)} PASS, {len(bad)} FAIL of {len(R['checks'])}"); sys.exit(1 if bad else 0)
