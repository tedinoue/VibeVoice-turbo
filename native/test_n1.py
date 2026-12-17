#!/usr/bin/env python
"""test_n1.py: chunk N1, the native language-model decode step (vv_native) against vv_fast._dual_forward inside real renders.

  A  parity   one take; every decode step runs natively first, then in Python on the same inputs and cache. Per step: the
              hidden states of both sides (relative error, cosine, max difference), the key and value rows each wrote (layers
              0, middle, last), whether the head picks the same token, the position and mask the Python path used, and the
              sync-timed ms of each step function.
  B  driving  the same take with the native step driving the loop: ms per step of the whole loop against the Python loop,
              the sampled token sequences compared, native and fallback call counts. Wavs are kept for listening.
Run:  python native/test_n1.py OUT --model ID --voices-dir DIR [--tree ROOT]   (after native/build.sh; guards are off)"""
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
TURNS = ("Speaker 1: Rain fell on the harbour all morning.\nSpeaker 1: By noon the wind had dropped.\nSpeaker 1: The gulls came back to the wall above the fish market.\n"
         "Speaker 1: And the old men sat and argued about the tide.")
TOK = []; _orig = vv_fast.row_multinomial
def counting(p, g): t = _orig(p, g); TOK.append(t.clone() if torch.is_tensor(t) else torch.as_tensor(t)); return t
vv_fast.row_multinomial = counting
TEXT = [LONG]
def render(tag, text=None):
    text = TEXT[0] if text is None else text
    j = ns["confine"](ns["request_jobs"]("/batch", {"jobs": [{"text": text, "speakers": [a.voice], "out": f"n1_{tag}.wav", "seed": 1234, "autocorrect": False}]}))
    TOK.clear(); torch.cuda.synchronize(); t = time.perf_counter(); res = ns["render_batch"](j); torch.cuda.synchronize(); w = time.perf_counter() - t
    toks = [int(x.reshape(-1)[0]) for x in TOK]
    r = {"wall_s": round(w, 2), "steps": len(toks), "ms_per_step": round(1000 * w / max(len(toks), 1), 1), "audio_s": res[0].get("audio_s"), "error": res[0].get("error")}
    print(tag, r, flush=True); return r, toks
PY = vv_fast._dual_forward
R["warm"], _ = render("warm", SHORT)
R["py1"], tok_py = render("py1")

# ---- A: parity, step by step
vv_native.bind(model); LAYERS = sorted({0, vv_native._S["L"] // 2, vv_native._S["L"] - 1}); STEPS = []
def rel(x, y): x, y = x.double(), y.double(); return float((x - y).norm() / y.norm().clamp_min(1e-30))
def cos(x, y): x, y = x.double().flatten(), y.double().flatten(); return float((x @ y) / (x.norm() * y.norm()).clamp_min(1e-30))
def compare(m, pin, nin):
    pr = vv_native.prepare(m, pin, nin)
    if pr is None: return PY(m, pin, nin)
    embs, caches, B, pos, ks = pr; n0 = [c._n[0] for c in caches]; masks = [k == 0 for k in ks]
    torch.cuda.synchronize(); t = time.perf_counter(); out = vv_native.step(embs, caches, B, pos=pos, kstart=ks); torch.cuda.synchronize(); tn = time.perf_counter() - t
    nk = [[c._bk[i][:, :, n0[s]].clone() for i in LAYERS] for s, c in enumerate(caches)]; nv = [[c._bv[i][:, :, n0[s]].clone() for i in LAYERS] for s, c in enumerate(caches)]
    torch.cuda.synchronize(); t = time.perf_counter(); po, no = PY(m, pin, nin); torch.cuda.synchronize(); tp = time.perf_counter() - t
    hp, hn = po.last_hidden_state[:, -1], no.last_hidden_state[:, -1]
    lg = m.lm_head(out[:B].unsqueeze(1))
    STEPS.append({"n": n0, "pos": pos, "kstart": ks, "pos_is_n": pos == n0, "mask_open": all(masks), "ms_native": 1000 * tn, "ms_python": 1000 * tp,
                  "rel_pos": rel(out[:B], hp), "rel_neg": rel(out[B:], hn), "cos_pos": cos(out[:B], hp), "cos_neg": cos(out[B:], hn),
                  "max_abs_pos": float((out[:B].float() - hp.float()).abs().max()), "h_scale": float(hp.float().abs().max()),
                  "same_token": bool((lg.float().argmax(-1) == po.logits.float().argmax(-1)).all()),
                  "rel_k": [[rel(nk[s][x], caches[s]._bk[i][:, :, n0[s]]) for x, i in enumerate(LAYERS)] for s in (0, 1)],
                  "rel_v": [[rel(nv[s][x], caches[s]._bv[i][:, :, n0[s]]) for x, i in enumerate(LAYERS)] for s in (0, 1)]})
    return po, no
R["patched_functions"] = vv_native.patch(compare)
R["cmp"], tok_cmp = render("cmp")
S = STEPS; n = len(S); R["A"] = {"steps_compared": n}
if n:
    mx = lambda k: max(s[k] for s in S); mn = lambda k: min(s[k] for s in S); med = lambda k: sorted(s[k] for s in S)[n // 2]
    A = R["A"]; A.update({"rel_pos_max": mx("rel_pos"), "rel_pos_median": med("rel_pos"), "rel_neg_max": mx("rel_neg"), "rel_neg_median": med("rel_neg"),
                          "cos_pos_min": mn("cos_pos"), "cos_neg_min": mn("cos_neg"), "max_abs_pos": mx("max_abs_pos"), "h_scale": mx("h_scale"),
                          "same_token_steps": sum(s["same_token"] for s in S), "pos_is_n_steps": sum(s["pos_is_n"] for s in S), "mask_open_steps": sum(s["mask_open"] for s in S),
                          "rel_k_max": max(max(max(r) for r in s["rel_k"]) for s in S), "rel_v_max": max(max(max(r) for r in s["rel_v"]) for s in S),
                          "ms_native_median": med("ms_native"), "ms_python_median": med("ms_python"), "n_first": S[0]["n"], "n_last": S[-1]["n"]})
    json.dump(S, open(os.path.join(OUT, "n1_steps.json"), "w"))
    print("A", json.dumps(A), flush=True)
    check("A every decode step compared", n >= R["py1"]["steps"] - 2, f"{n} steps compared; the Python take had {R['py1']['steps']} sampler calls")
    check("A the compare run renders the Python take", tok_cmp == tok_py, f"{len(tok_cmp)} vs {len(tok_py)} tokens")
    print(f"INFO A steps where the position equals the cache length: {A['pos_is_n_steps']} of {n}; where every key is visible: {A['mask_open_steps']} of {n}", flush=True)
    check("A hidden states, positive side", A["cos_pos_min"] > 0.999 and A["rel_pos_max"] < 0.05, f"relative error median {A['rel_pos_median']:.5f} max {A['rel_pos_max']:.5f}; cosine min {A['cos_pos_min']:.6f}")
    check("A hidden states, negative side", A["cos_neg_min"] > 0.999 and A["rel_neg_max"] < 0.05, f"relative error median {A['rel_neg_median']:.5f} max {A['rel_neg_max']:.5f}; cosine min {A['cos_neg_min']:.6f}")
    check("A keys and values written", A["rel_k_max"] < 0.05 and A["rel_v_max"] < 0.05, f"relative error max: keys {A['rel_k_max']:.5f}, values {A['rel_v_max']:.5f} (layers {LAYERS})")
    check("A same token from the head", A["same_token_steps"] == n, f"{A['same_token_steps']} of {n} steps")
    print(f"TIME LM step, synced: native median {A['ms_native_median']:.2f} ms, Python median {A['ms_python_median']:.2f} ms", flush=True)

# ---- B: the native step driving
vv_native.STATS.update(native=0, fallback=0, why={}); vv_native.install(model)
R["nat1"], tok_n1 = render("nat1"); R["stats_nat1"] = json.loads(json.dumps(vv_native.STATS))
R["nat2"], tok_n2 = render("nat2")
vv_native.uninstall(); R["py2"], tok_py2 = render("py2")
div = next((i for i, (x, y) in enumerate(zip(tok_n1, tok_py)) if x != y), None)
R["B"] = {"tokens_native": len(tok_n1), "tokens_python": len(tok_py), "first_token_difference": div, "native_repeats": tok_n1 == tok_n2, "python_repeats": tok_py == tok_py2}
print("B", json.dumps(R["B"]), "stats", R["stats_nat1"], flush=True)
check("B native calls made", R["stats_nat1"]["native"] > 0, str(R["stats_nat1"]))
check("B no error", not any(R[k]["error"] for k in ("nat1", "nat2", "py1", "py2")), "")
check("B python take repeats itself", tok_py == tok_py2, "the comparison's reference")
print(f"TIME whole loop: Python {R['py1']['ms_per_step']} / {R['py2']['ms_per_step']} ms per step, native LM step {R['nat1']['ms_per_step']} / {R['nat2']['ms_per_step']} ms per step", flush=True)
# ---- C: a script of several turns (the negative side is restarted at each new speech segment)
TEXT[0] = TURNS; STEPS.clear()
R["turns_py"], tok_tp = render("turns_py")
vv_native.patch(compare); R["turns_cmp"], tok_tc = render("turns_cmp"); S = list(STEPS); n = len(S)
restarts = sum(1 for i in range(1, n) if S[i]["kstart"][1] != S[i - 1]["kstart"][1]); masked = sum(1 for s_ in S if s_["kstart"][1] > 0); moved = sum(1 for s_ in S if s_["pos"][1] != s_["n"][1])
C = R["C"] = {"steps": n, "tokens": len(tok_tp), "speech_starts_sampled": sum(1 for t_ in tok_tp if t_ == ns["proc"].tokenizer.speech_start_id) if "proc" in ns else None,
              "negative_restarts_seen": restarts, "steps_with_masked_keys": masked, "steps_with_position_not_cache_length": moved,
              "rel_pos_max": max(s_["rel_pos"] for s_ in S), "rel_neg_max": max(s_["rel_neg"] for s_ in S), "cos_neg_min": min(s_["cos_neg"] for s_ in S),
              "cos_neg_min_masked_steps": min((s_["cos_neg"] for s_ in S if s_["kstart"][1] > 0), default=None), "same_token_steps": sum(s_["same_token"] for s_ in S),
              "fallbacks": json.loads(json.dumps(vv_native.STATS))["why"]}
print("C", json.dumps(C), flush=True)
check("C the script produces restarts of the negative side", masked > 0, f"{masked} of {n} steps ran with masked keys; {moved} with a position different from the cache length; {restarts} changes of the first visible key")
check("C the compare run renders the Python take", tok_tc == tok_tp, f"{len(tok_tc)} vs {len(tok_tp)} tokens")
check("C hidden states on the multi-turn script", C["cos_neg_min"] > 0.999 and C["rel_neg_max"] < 0.05 and C["rel_pos_max"] < 0.05, f"relative error max positive {C['rel_pos_max']:.5f}, negative {C['rel_neg_max']:.5f}; negative cosine min {C['cos_neg_min']:.6f} (on masked steps {C['cos_neg_min_masked_steps']})")
check("C same token from the head", C["same_token_steps"] == n, f"{C['same_token_steps']} of {n} steps")
vv_native.STATS.update(native=0, fallback=0, why={}); vv_native.install(model)
R["turns_nat"], tok_tn = render("turns_nat"); R["stats_turns"] = json.loads(json.dumps(vv_native.STATS)); vv_native.uninstall()
dv = next((i for i, (x, y) in enumerate(zip(tok_tn, tok_tp)) if x != y), None)
print("C driving:", {"tokens_native": len(tok_tn), "tokens_python": len(tok_tp), "first_token_difference": dv}, R["stats_turns"], flush=True)
check("C native driving, no fallback", R["stats_turns"]["native"] > 0 and R["stats_turns"]["fallback"] == 0, str(R["stats_turns"]))
json.dump(R, open(os.path.join(OUT, "n1_result.json"), "w"), indent=1)
bad = [k for k, v in R["checks"].items() if not v]; print(f"{len(R['checks']) - len(bad)} PASS, {len(bad)} FAIL of {len(R['checks'])}"); sys.exit(1 if bad else 0)
