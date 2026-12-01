#!/usr/bin/env python
"""test_bundle.py: checks for the speedups whose output is not bit-identical by design. Deterministic mode.
  norm     vv_fast.fused_norms: every RMSNorm module (LLM, prediction head, tokenizers) on the inputs it receives in a real render
           (greedy, the speedups of examples/serve.py), upstream's forward vs the fused one on the same input: elements bit-identical,
           max |diff|, max diff in bf16 ulps of upstream's output; CUDA kernels per call of each kind; and one end-to-end render
           with and without (identical or not, where it first differs).
  sampler  vv_fast.row_multinomial vs per-row torch.multinomial (each row its own generator, as before) on fixed distributions over
           the full vocabulary: chi-square of each sampler against the expected counts, two-sample chi-square between them, picks of
           zero-probability tokens, synchronizing CUDA calls per call (torch.cuda.set_sync_debug_mode), and the CUDA runtime calls
           per call from a profiler (cudaStreamSynchronize, cudaMemcpyAsync, cudaLaunchKernel).
  fuse     vv_fast.fuse_projections: (1) step parity as test_merged.py reports it (merged hidden states vs upstream's two separate
           forwards from the same state, every merged step), unfused and fused; (2) q/k/v and gate/up outputs, fused GEMM vs the
           separate layers, on the inputs the merged pass sees.
Run:  python tests/test_bundle.py OUT --voices V1.wav V2.wav [--model PATH] [--parts norm sampler fuse] [--draws 100000]
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import json, sys, time, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common


def extra_args(ap):
    ap.add_argument("--parts", nargs="+", default=["norm", "sampler", "fuse"])
    ap.add_argument("--draws", type=int, default=100000, help="sampler: draws per sampler")


args = common.parse_args(__doc__.splitlines()[0], extra=extra_args)
OUT = args.out
os.environ.setdefault("VV_VOICECACHE", os.path.join(OUT, "cache"))
import numpy as np, torch
torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
from vibevoice_turbo import vv_fast, vv_voicecache


def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)


R = {"model": args.model, "parts": args.parts}
def save(): json.dump(R, open(f"{OUT}/result.json", "w"), indent=1)


def ulps(ref, new):
    """|new - ref| in units of the bf16 spacing at |ref| (normal numbers; zero and subnormal refs use the smallest normal spacing)."""
    r = ref.float(); e = torch.floor(torch.log2(r.abs().clamp_min(2.0 ** -126))); sp = torch.pow(2.0, e - 7)
    return ((new.float() - r).abs() / sp)


def cmp(ref, new):
    d = (new.float() - ref.float()).abs()
    return {"n": ref.numel(), "identical": int((new == ref).sum()), "max_abs": float(d.max()) if d.numel() else 0.0,
            "max_ulps": float(ulps(ref, new).max()) if d.numel() else 0.0}


def merge(a, b):
    if a is None: return dict(b)
    return {"n": a["n"] + b["n"], "identical": a["identical"] + b["identical"], "max_abs": max(a["max_abs"], b["max_abs"]),
            "max_ulps": max(a["max_ulps"], b["max_ulps"])}


model = proc = None
if {"norm", "fuse"} & set(args.parts):
    from vibevoice.modular.modeling_vibevoice_inference import VibeVoiceForConditionalGenerationInference
    from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor
    V1, V2 = args.voices
    proc = VibeVoiceProcessor.from_pretrained(args.model)
    model = VibeVoiceForConditionalGenerationInference.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
    model.eval(); model.set_ddpm_inference_steps(num_steps=7)
    vv_fast.few_row_head(model, proc.tokenizer); vv_voicecache.install(model); vv_fast.gqa_attention(True); vv_fast.merged_pass(model, slab=True)
    log("loaded")


def gen(texts, voices, seed=1234):
    inputs = proc(text=texts, voice_samples=voices, padding=True, return_tensors="pt", return_attention_mask=True)
    inputs = {k: (v.to("cuda") if torch.is_tensor(v) else v) for k, v in inputs.items()}
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    out = model.generate(**inputs, max_new_tokens=None, cfg_scale=1.3, tokenizer=proc.tokenizer, generation_config={"do_sample": False},
                         verbose=False, is_prefill=True)
    return [s.float().cpu().flatten() for s in out.speech_outputs]


# ------------------------------------------------------------------------------------------------------------------------------
if "norm" in args.parts:
    kinds = vv_fast._norm_kinds(); KIND = {cls: (cls.__module__.split(".")[-1] + "." + cls.__name__, fn) for cls, fn, _ in kinds}
    cap, hooks = {}, []
    for m in model.modules():
        if type(m) in KIND:
            def pre(mod, inp, m=m):
                L = cap.setdefault(m, [])
                if len(L) < 3: L.append(inp[0].detach().clone())
            hooks.append(m.register_forward_pre_hook(pre))
    gen([args.short], [[V1]]); [h.remove() for h in hooks]
    st = {}
    with torch.no_grad():
        for m, xs in cap.items():
            name, fn = KIND[type(m)]
            for x in xs:
                st[name] = merge(st.get(name), cmp(type(m).forward(m, x), fn(m, x)))
    for v in st.values(): v["identical_frac"] = round(v["identical"] / v["n"], 6)
    # CUDA kernels per call: upstream forward vs fused, one module of each kind
    from torch.profiler import profile, ProfilerActivity
    kc = {}
    for m, xs in cap.items():
        name, fn = KIND[type(m)]
        if name in kc: continue
        res = []
        for f in (lambda: type(m).forward(m, xs[-1]), lambda: fn(m, xs[-1])):
            f(); torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                f(); torch.cuda.synchronize()
            res.append(sum(1 for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA))
        kc[name] = {"upstream": res[0], "fused": res[1]}
    R["norm"] = {"per_kind": st, "kernels_per_call": kc, "modules": {KIND[type(m)][0]: sum(1 for x in cap if type(x) is type(m)) for m in cap}}
    log("norm", json.dumps(R["norm"])); save()
    a0 = gen([args.med], [[V1]]); n = vv_fast.fused_norms(model); a1 = gen([args.med], [[V1]]); vv_fast.fused_norms(model, False)
    x, y = a0[0], a1[0]; k = min(len(x), len(y)); d = (x[:k] != y[:k]).nonzero()
    R["norm"]["end_to_end_greedy_med"] = {"modules_swapped": n, "identical": bool(len(x) == len(y) and len(d) == 0), "s": [round(len(x) / 24000, 2), round(len(y) / 24000, 2)],
                                          "first_diff_s": None if not len(d) else round(int(d[0]) / 24000, 3)}
    log("norm e2e", R["norm"]["end_to_end_greedy_med"]); save()

# ------------------------------------------------------------------------------------------------------------------------------
if "sampler" in args.parts:
    from scipy.stats import chisquare, chi2_contingency
    V = 152064; dev = "cuda"; g = torch.Generator(device="cpu").manual_seed(7)
    rows = [{151651: .93, 151652: .05, 151653: .015, 151654: .004, 151655: .001},   # a few-row head row
            {151652: .5, 151653: .5}, {151654: 1.0}]
    ids = torch.randperm(V, generator=g)[:50].tolist(); w = torch.distributions.Dirichlet(torch.ones(50)).sample().tolist()
    rows.append(dict(zip(ids, w)))                                                       # 50 tokens (a top-k 50 row)
    B = len(rows); logits = torch.full((B, V), float("-inf"))
    for i, r in enumerate(rows):
        for t, p in r.items(): logits[i, t] = float(np.log(p))
    probs = torch.softmax(logits.to(dev), dim=-1)          # as generate() does: exact zeros off the support
    sup = [sorted(r) for r in rows]; exp_p = [probs[i, s].double().cpu().numpy() for i, s in enumerate(sup)]

    def old(G): return torch.cat([torch.multinomial(probs[i:i + 1], num_samples=1, generator=G[i]) for i in range(B)]).squeeze(1)
    def new(G): return vv_fast.row_multinomial(probs, G)
    out = {}
    for name, f in (("multinomial_per_row", old), ("row_multinomial", new)):
        G = [torch.Generator(device=dev).manual_seed(1000 * (name == "row_multinomial") + i) for i in range(B)]
        cnt = torch.zeros(B, V, dtype=torch.long, device=dev); ar = torch.arange(B, device=dev)
        f(G); torch.cuda.synchronize(); t = time.time()
        for _ in range(args.draws): cnt[ar, f(G)] += 1
        torch.cuda.synchronize(); el = time.time() - t
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always"); torch.cuda.set_sync_debug_mode("warn")
            try:
                for _ in range(20): f(G)
            finally: torch.cuda.set_sync_debug_mode("default")
        ns = sum(1 for x in rec if "synchronizing" in str(x.message)) / 20
        from torch.profiler import profile, ProfilerActivity   # the runtime calls themselves (S0's measure), 20 calls
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(20): f(G)
            torch.cuda.synchronize()
        ev = [e.name for e in prof.events()]
        rt = {k: round(sum(1 for e in ev if e == k) / 20, 2) for k in ("cudaStreamSynchronize", "cudaMemcpyAsync", "cudaLaunchKernel")}
        c = cnt.cpu().numpy(); out[name] = {"us_per_call": round(1e6 * el / args.draws, 1), "syncs_per_call": ns, "runtime_per_call": rt, "counts": c,
                                            "zero_prob_picks": int(c.sum() - sum(c[i, s].sum() for i, s in enumerate(sup)))}
    res = {"draws": args.draws, "rows": [], "zero_prob_picks": {k: v["zero_prob_picks"] for k, v in out.items()},
           "us_per_call": {k: v["us_per_call"] for k, v in out.items()}, "syncs_per_call": {k: v["syncs_per_call"] for k, v in out.items()},
           "runtime_calls_per_call": {k: v["runtime_per_call"] for k, v in out.items()}}
    for i in range(B):
        e = exp_p[i] * args.draws; o1 = out["multinomial_per_row"]["counts"][i, sup[i]]; o2 = out["row_multinomial"]["counts"][i, sup[i]]
        keep = e >= 5; tail = ~keep            # bins under 5 expected are pooled into one
        def bins(o): return np.r_[o[keep], o[tail].sum()] if tail.any() else o[keep]
        eb = bins(e); rr = {"tokens": len(sup[i]), "bins": len(eb)}
        if len(eb) > 1:
            for k, o in (("multinomial_per_row", o1), ("row_multinomial", o2)):
                rr[f"gof_p_{k}"] = float(chisquare(bins(o), eb * bins(o).sum() / eb.sum()).pvalue)
            rr["two_sample_p"] = float(chi2_contingency(np.vstack([bins(o1), bins(o2)]))[1])
        else:
            rr["all_on_one_token"] = [int(o1.sum()), int(o2.sum())]
        rr["freq_old"] = [round(float(x) / args.draws, 5) for x in o1[:5]]; rr["freq_new"] = [round(float(x) / args.draws, 5) for x in o2[:5]]
        rr["p_expected"] = [round(float(x), 5) for x in exp_p[i][:5]]
        res["rows"].append(rr)
    ps = [v for r in res["rows"] for k, v in r.items() if k.endswith("_p") or k.startswith("gof_p")]
    res["min_p"] = min(ps); res["PASS"] = bool(min(ps) > 0.001 and all(v == 0 for v in res["zero_prob_picks"].values()))
    R["sampler"] = res; log("sampler", json.dumps(res)); save()

# ------------------------------------------------------------------------------------------------------------------------------
if "fuse" in args.parts:
    def step_parity():
        vv_fast.DEBUG_STEPS = []; gen([args.short], [[V1]]); d = vv_fast.DEBUG_STEPS; vv_fast.DEBUG_STEPS = None
        return {"merged_steps": len(d), "max_dpos": max(x[0] for x in d), "max_dneg": max(x[1] for x in d),
                "median_dpos": sorted(x[0] for x in d)[len(d) // 2], "hidden_scale": max(x[2] for x in d),
                "steps_exact": sum(1 for x in d if x[0] == 0 and x[1] == 0)}
    R["fuse"] = {"step_parity_unfused": step_parity()}; log("unfused", R["fuse"]["step_parity_unfused"]); save()
    cap, hooks = {}, []                       # inputs of q_proj and gate_proj inside merged steps (2B rows, one new token each)
    for li, layer in enumerate(model.model.language_model.layers):
        for nm, mod in (("qkv", layer.self_attn.q_proj), ("gu", layer.mlp.gate_proj)):
            def pre(m, inp, key=(li, nm)):
                x = inp[0]
                if x.shape[1] == 1 and len(cap.setdefault(key, [])) < 4: cap[key].append(x.detach().clone())
            hooks.append(mod.register_forward_pre_hook(pre))
    vv_fast.EXACT_DUAL = False; gen([args.short], [[V1]]); [h.remove() for h in hooks]
    ref = {}
    with torch.no_grad():
        for (li, nm), xs in cap.items():
            L = model.model.language_model.layers[li]
            mods = (L.self_attn.q_proj, L.self_attn.k_proj, L.self_attn.v_proj) if nm == "qkv" else (L.mlp.gate_proj, L.mlp.up_proj)
            ref[(li, nm)] = [[m(x) for m in mods] for x in xs]
    vv_fast.fuse_projections(model)
    st = {}
    with torch.no_grad():
        for (li, nm), xs in cap.items():
            L = model.model.language_model.layers[li]; fw = L.self_attn._vv_qkv if nm == "qkv" else L.mlp._vv_gu
            for x, rs in zip(xs, ref[(li, nm)]):
                for r_, n_ in zip(rs, torch.nn.functional.linear(x, fw[0], fw[1]).split(fw[2], -1)):
                    st[nm] = merge(st.get(nm), cmp(r_, n_))
    for v in st.values(): v["identical_frac"] = round(v["identical"] / v["n"], 6)
    R["fuse"]["gemm_outputs"] = st; R["fuse"]["step_parity_fused"] = step_parity()
    log("fused", R["fuse"]["step_parity_fused"], st); save()
log("DONE")
