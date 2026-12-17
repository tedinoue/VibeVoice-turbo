#!/usr/bin/env python
"""test_t6c.py: the control for test_t6's free-running comparison. How far apart do two renders of the PYTHON renderer end up
(same script, voice and seed) when one of them starts from prompt embeddings perturbed by a relative amount of bf16-noise
size? Each render records every frame's latent and every sampled token. Reported per case and perturbation size: the
relative difference of the latents by frame, its median, and the step of the first different token.
Run:  python native/test_t6c.py OUT --model ID --voices-dir DIR   (guards off; no native code involved)"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
OUT = os.path.abspath(sys.argv[1]); T6 = os.path.join(OUT, "t6"); os.makedirs(T6, exist_ok=True); sys.path.insert(0, os.path.join(ROOT, "tests")); sys.path.insert(0, ROOT)
def opt(name): return sys.argv[sys.argv.index(name) + 1]
from serve_harness import load_serve
ns = load_serve(ROOT, opt("--model"), T6, opt("--voices-dir"), extra=["--weights", "best"])
import numpy as np, torch
from vibevoice_turbo import vv_fast
model = ns["model"]; inner = model.model; lm = inner.language_model
CASES = {c["name"]: c for c in json.load(open(os.path.join(T6, "cases.json")))["cases"]}
_rm, _lf, _ac = vv_fast.row_multinomial, lm.forward, inner.acoustic_connector.forward; REC = {}; EPS = [0.0]
def multi_rec(p, g): t = _rm(p, g); REC["tok"].append(int(t.reshape(-1)[0])); return t
def lm_pert(*a, **k):
    e = k.get("inputs_embeds")
    if not REC["done"] and e is not None and e.shape[1] > 1:
        REC["done"] = True
        if EPS[0] > 0:
            g = torch.Generator(device=e.device).manual_seed(99); k = dict(k); k["inputs_embeds"] = (e.float() * (1 + EPS[0] * torch.randn(e.shape, generator=g, device=e.device))).to(e.dtype)
    return _lf(*a, **k)
def conn_rec(x, **k):
    if x.shape[-2] == 1 and x.numel() == x.shape[-1]: REC["lat"].append(x.reshape(-1).float().cpu().numpy().astype(np.float64))
    return _ac(x, **k)
def render(c, eps):
    REC.clear(); REC.update(tok=[], lat=[], done=False); EPS[0] = eps
    j = ns["confine"](ns["request_jobs"]("/batch", {"jobs": [{"text": c["text"], "speakers": c["voices"], "out": f"{c['name']}_ctl.wav", "seed": c["seed"], "autocorrect": False}]}))
    vv_fast.row_multinomial = multi_rec; lm.forward = lm_pert; inner.acoustic_connector.forward = conn_rec
    try: ns["render_batch"](j)
    finally: vv_fast.row_multinomial = _rm; del lm.forward; inner.acoustic_connector.forward = _ac
    return list(REC["tok"]), np.array(REC["lat"])
rel = lambda x, y: float(np.linalg.norm(x - y) / max(np.linalg.norm(y), 1e-30)); R = []
render(CASES["short"], 0.0)
for name in ("short", "long", "two", "page"):
    c = CASES[name]; t0, l0 = render(c, 0.0); t0b, l0b = render(c, 0.0)
    row = {"case": name, "python_repeats_itself": t0 == t0b and l0.shape == l0b.shape and bool((l0 == l0b).all()), "steps": len(t0), "perturbed": []}
    for eps in (0.001, 0.005, 0.02):
        t1, l1 = render(c, eps); k = min(len(l0), len(l1)); e = [rel(l1[i], l0[i]) for i in range(k)]
        fd = next((i for i, (x, y) in enumerate(zip(t1, t0)) if x != y), None if len(t1) == len(t0) else min(len(t1), len(t0)))
        row["perturbed"].append({"eps": eps, "steps": len(t1), "first_token_difference": fd, "latent_rel_median": float(np.median(e)), "by_frame": {str(i): round(e[i], 3) for i in (0, 1, 2, 5, 10, 20, 50, 100, 200) if i < k}})
    R.append(row); print(json.dumps(row), flush=True)
json.dump(R, open(os.path.join(T6, "t6c_result.json"), "w"), indent=1); print("control done")
