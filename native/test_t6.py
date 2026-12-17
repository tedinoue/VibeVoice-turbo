#!/usr/bin/env python
"""test_t6.py: chunks T5 and T6, the standalone program native/turboc/turboc against the Python renderer, end to end.
The two cannot hold the model on a 6 GB card at once, so the test runs in three steps:

  python native/test_t6.py ref OUT --model ID --voices-dir DIR     the Python renderer (guards off) renders each case with
        recorders on: prompt ids, each voice's encoder mean and noised features, the prompt's embeddings, the prefill's
        last hidden state, every step's logits and token, every frame's latent, the wav. Voices come from cache entries
        built from the files (each voice alone at its file's length). Writes OUT/t6/<case>.npz, <case>_py.wav, cases.json.
  python native/test_t6.py run OUT --model-dir DIR --tokenizer-dir DIR --turboc PATH     runs turboc on each case with --dump.
  python native/test_t6.py audio32 OUT --model ID     no GPU. A float32 copy of the acoustic decoder on the CPU decodes Python's
        latents; Python's wav and turboc's teacher-forced audio are each measured against it.
  python native/test_t6.py compare OUT     no GPU. Per case: prompt ids equal; voice features, prompt embeddings and the last
        hidden state within bf16 noise of Python's; the sampled tokens against Python's (first difference); logits, latents
        and audio over the steps before it; time per step.
Checks: ids and mask identical; text rows of the embeddings identical; voice features, embeddings and last hidden state
within 5% (relative); the first 20 tokens equal in every case; take lengths within 30% of each other.
The loop itself is checked with TEACHER FORCING (the run step's second invocation per case): turboc computes every step's
logits, token and latent itself, but then continues from Python's token and Python's latent, so each step is compared with
Python on the same history and no difference can build up. Checks: every step and frame ran; each step's token
probabilities within 0.15 of Python's; each frame's latent within bf16 noise of Python's (median under 5%); and the audio
turboc decodes from Python's latents no further from a float32 decoder's than twice Python's own audio is.
Free-running, the two renderers part: the loop feeds each frame back, and a difference of bf16-rounding size in the first
frame grows until the takes are different takes (reported, with the frame-by-frame growth; test_t6c.py measures the same
growth between two Python renders that differ by a perturbation of that size)."""
import json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MODE, OUT = sys.argv[1], os.path.abspath(sys.argv[2]); T6 = os.path.join(OUT, "t6"); os.makedirs(T6, exist_ok=True)
def opt(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default
C, F, M, Y = "en-Carter_man.wav", "en-Frank_man.wav", "en-Maya_woman.wav", "en-Mary_woman_bgm.wav"
CASES = [
    {"name": "short", "seed": 1234, "voices": [C], "text": "Speaker 1: The boats stayed tied up along the quay all morning."},
    {"name": "long", "seed": 1234, "voices": [C], "text": "Speaker 1: The lighthouse on the north point has no keeper now, but the lamp still turns every night. Rain fell on the harbour all morning, "
     "and the boats stayed tied up along the quay. By noon the wind had dropped, and the gulls came back to the wall above the fish market, where the old men sat and argued about the tide."},
    {"name": "two", "seed": 1234, "voices": [C, F], "text": "Speaker 1: Did the ferry come in this morning?\nSpeaker 2: It did, an hour late, with the mail and two crates of oranges.\n"
     "Speaker 1: Then the road over the hill must be open again.\nSpeaker 2: Open, but nobody has taken a cart across it yet."},
    {"name": "four", "seed": 77, "voices": [C, F, M, Y], "text": "Speaker 1: The tide turns at six.\nSpeaker 2: Then we leave at five.\nSpeaker 3: I will bring the lamps.\nSpeaker 4: And I will bring the bread."},
    {"name": "page", "seed": 5, "voices": [M], "text": "Speaker 1: The road to the village runs along the river for three miles before it climbs. In spring the water is high and brown, and the willows stand "
     "with their feet in it. The miller keeps a boat tied below the weir, though nobody has seen him use it. On market days the carts come down from the hill farms before light, "
     "and by eight the square is full of crates and voices. The baker sells out first, then the woman with the eggs. By noon the awnings come down, the dogs take the shade, "
     "and the square belongs to the pigeons again until the bell rings for evening."},
]
if MODE == "ref":
    sys.path.insert(0, os.path.join(ROOT, "tests")); sys.path.insert(0, ROOT)
    from serve_harness import load_serve
    vdir = opt("--voices-dir"); ns = load_serve(ROOT, opt("--model"), T6, vdir, extra=["--weights", "best"])
    import numpy as np, torch
    from vibevoice_turbo import vv_fast, vv_voicecache as vc
    model = ns["model"]; inner = model.model; lm = inner.language_model; at = inner.acoustic_tokenizer
    proc = next(v for v in ns.values() if hasattr(v, "audio_normalizer") and hasattr(v, "tokenizer"))
    used = sorted({v for c in CASES for v in c["voices"]})
    print("voice cache entries from the files:", json.dumps({os.path.basename(k): v["status"] + f" {v['frames']} frames" for k, v in vc.build([os.path.join(vdir, v) for v in used], tok=at, proc=proc, model=opt("--model")).items()}), flush=True)
    ids_h = model.lm_head.ids.tolist(); REC = {}
    def u16(t): return t.detach().to(torch.bfloat16).contiguous().cpu().view(torch.int16).numpy().view(np.uint16).copy()
    _fw, _rm, _rs, _lf, _ac = model.lm_head.forward, vv_fast.row_multinomial, vv_fast.row_sample, lm.forward, inner.acoustic_connector.forward
    LAST = [None]
    def head_rec(h): o = _fw(h); LAST[0] = o[:, -1, ids_h].reshape(-1).float().cpu().numpy(); return o
    def multi_rec(p, g): t = _rm(p, g); REC["tok"].append(int(t.reshape(-1)[0])); REC["logits"].append(LAST[0]); return t
    def voice_rec(enc, tok):
        lat = _rs(enc, tok); REC["mean"] = u16(enc.mean); REC["feats"] = u16((lat + inner.speech_bias_factor.to(lat.device)) * inner.speech_scaling_factor.to(lat.device)); REC["mean_shape"] = list(enc.mean.shape); return lat
    def lm_rec(*a, **k):
        o = _lf(*a, **k); e = k.get("inputs_embeds")
        if "embeds" not in REC and e is not None and e.shape[1] > 1: REC["embeds"] = u16(e[0]); REC["last"] = u16(o.last_hidden_state[0, -1])
        return o
    def conn_rec(x, **k):
        if x.shape[-2] == 1 and x.numel() == x.shape[-1]: REC["lat"].append(u16(x.reshape(-1)))
        return _ac(x, **k)
    def render(c, tag):
        j = ns["confine"](ns["request_jobs"]("/batch", {"jobs": [{"text": c["text"], "speakers": c["voices"], "out": f"{c['name']}_{tag}.wav", "seed": c["seed"], "autocorrect": False}]}))
        if tag == "py":   # the prompt as the renderer builds it (the same call render_batch makes)
            f_, v_, _ = ns["parse"](j[0]); inp = proc(text=[f_], voice_samples=[v_], padding=True, return_tensors="pt", return_attention_mask=True)
            REC["ids"] = inp["input_ids"][0].cpu().numpy(); REC["mask"] = inp["speech_input_mask"][0].cpu().numpy(); REC["smask"] = inp["speech_masks"].cpu().numpy()
        torch.cuda.synchronize(); t = time.perf_counter(); res = ns["render_batch"](j); torch.cuda.synchronize(); return time.perf_counter() - t, res[0]
    render(CASES[0], "warm"); meta = []
    for c in CASES:
        REC.clear(); REC.update(tok=[], logits=[], lat=[])
        model.lm_head.forward = head_rec; vv_fast.row_multinomial = multi_rec; vv_fast.row_sample = voice_rec; lm.forward = lm_rec; inner.acoustic_connector.forward = conn_rec
        try: w, res = render(c, "py")
        finally:
            model.lm_head.forward = _fw; vv_fast.row_multinomial = _rm; vv_fast.row_sample = _rs; del lm.forward; inner.acoustic_connector.forward = _ac
        held = sorted({s for s, _ in vv_fast._TAIL_LOG}); w2, res2 = render(c, "py2")   # the second, unrecorded render is the timed one
        np.savez(os.path.join(T6, c["name"] + ".npz"), ids=REC["ids"], mask=REC["mask"], smask=REC["smask"], mean=REC.get("mean", np.zeros(0, np.uint16)), feats=REC.get("feats", np.zeros(0, np.uint16)),
                 mean_shape=np.array(REC.get("mean_shape", [0])), embeds=REC["embeds"], last=REC["last"], tok=np.array(REC["tok"]), logits=np.array(REC["logits"], dtype=np.float32),
                 lat=np.array(REC["lat"]), held=np.array(held, dtype=np.int64), inv_freq=lm.rotary_emb.inv_freq.float().cpu().numpy())
        m = {"name": c["name"], "steps": len(REC["tok"]), "frames": len(REC["lat"]), "audio_s": res.get("audio_s"), "error": res.get("error"), "held": held, "wall_s": round(w2, 3), "ms_per_step": round(1000 * w2 / max(len(REC["tok"]), 1), 2),
             "prompt_tokens": int(len(REC["ids"])), "valid_ids": ids_h}
        meta.append(m); print("ref", json.dumps(m), flush=True)
    json.dump({"cases": CASES, "ref": meta, "voices_dir": vdir}, open(os.path.join(T6, "cases.json"), "w"), indent=1); print("ref done", flush=True)
elif MODE == "run":
    J = json.load(open(os.path.join(T6, "cases.json"))); runs = []
    for c in J["cases"]:
        sp = os.path.join(T6, c["name"] + ".script.txt"); open(sp, "w", encoding="utf-8").write(c["text"])
        cmd = [opt("--turboc"), "--model", opt("--model-dir"), "--tokenizer", opt("--tokenizer-dir"), "--script", sp, "--out", os.path.join(T6, c["name"] + "_turboc.wav"), "--dump", os.path.join(T6, c["name"] + "_dump"), "--seed", str(c["seed"])]
        for v in c["voices"]: cmd += ["--voice", os.path.join(J["voices_dir"], v)]
        for k in range(2):   # the second run is the timed one (the first also pays the file cache)
            t = time.time(); r = subprocess.run(cmd, capture_output=True, text=True); w = time.time() - t
        info = json.loads(r.stdout.strip().split("\n")[-1]) if r.returncode in (0, 3) and r.stdout.strip() else {}
        # teacher forcing: the same case again, continuing each step from Python's token and Python's latent
        import numpy as np
        z = np.load(os.path.join(T6, c["name"] + ".npz")); held = set(z["held"].tolist()); ft = os.path.join(T6, c["name"] + ".force_tokens.txt"); fl = os.path.join(T6, c["name"] + ".force_latents.bf16")
        open(ft, "w").write("\n".join(str(151654 if i in held else int(t)) for i, t in enumerate(z["tok"].tolist())) + "\n"); z["lat"].astype(np.uint16).tofile(fl)
        cf = [x for x in cmd]; cf[cf.index("--out") + 1] = os.path.join(T6, c["name"] + "_forced.wav"); cf[cf.index("--dump") + 1] = os.path.join(T6, c["name"] + "_forced"); cf += ["--force-tokens", ft, "--force-latents", fl]
        rf = subprocess.run(cf, capture_output=True, text=True)
        runs.append({"name": c["name"], "rc": r.returncode, "rc_forced": rf.returncode, "process_wall_s": round(w, 2), "info": info, "stderr": r.stderr.strip().split("\n")[-3:], "stderr_forced": rf.stderr.strip().split("\n")[-2:]}); print("run", json.dumps(runs[-1]), flush=True)
    json.dump(runs, open(os.path.join(T6, "runs.json"), "w"), indent=1)
elif MODE == "audio32":
    # The decoder's audio against a float32 copy of the decoder on the CPU, fed Python's own latents frame by frame (and zeroed at
    # each speech_end, as the loop does): how far is Python's bf16 audio from it, and how far is turboc's teacher-forced audio?
    import numpy as np, torch, wave
    os.environ.setdefault("VV_MODEL", opt("--model")); sys.path.insert(0, ROOT)
    from vibevoice_turbo import vv_voicecache as vc
    from vibevoice.modular.modular_vibevoice_tokenizer import VibeVoiceTokenizerStreamingCache as SC
    tok = vc._load_tokenizer(device="cpu", dtype=torch.float32).eval(); J = json.load(open(os.path.join(T6, "cases.json"))); res = []; I0 = torch.tensor([0])
    scale, bias = torch.tensor(0.1962890625, dtype=torch.bfloat16), torch.tensor(-0.04931640625, dtype=torch.bfloat16)
    for c in J["cases"]:
        n = c["name"]; z = np.load(os.path.join(T6, n + ".npz")); held = set(z["held"].tolist()); toks = [151654 if i in held else int(t) for i, t in enumerate(z["tok"].tolist())]
        lat = torch.from_numpy(z["lat"].view(np.int16).copy()).view(torch.bfloat16).reshape(-1, 64)
        cache = SC(); out = []; k = 0
        with torch.no_grad():
            for t in toks:
                if t == 151653: cache.set_to_zero(I0)
                if t == 151654:
                    x = (lat[k] / scale - bias).float().view(1, 1, 64); k += 1   # the bf16 input Python's decoder gets
                    out.append(tok.decode(x, cache=cache, sample_indices=I0, use_cache=True).reshape(-1).numpy().astype(np.float64))
        f32 = np.concatenate(out)
        with wave.open(os.path.join(T6, n + "_py.wav"), "rb") as w: py = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float64) / 32768.0
        tc = np.fromfile(os.path.join(T6, n + "_forced", "audio.f32"), dtype=np.float32).astype(np.float64); m = min(len(f32), len(py), len(tc))
        ep, et = np.abs(py[:m] - f32[:m]), np.abs(tc[:m] - f32[:m]); w_ = int(np.argmax(np.abs(tc[:m] - py[:m])))
        r = {"name": n, "samples": m, "python_max": float(ep.max()), "turboc_max": float(et.max()), "python_rel": float(np.linalg.norm(py[:m] - f32[:m]) / np.linalg.norm(f32[:m])), "turboc_rel": float(np.linalg.norm(tc[:m] - f32[:m]) / np.linalg.norm(f32[:m])),
             "python_over_0.01": int((ep > 0.01).sum()), "turboc_over_0.01": int((et > 0.01).sum()), "worst_turboc_vs_python_sample": w_, "there": {"turboc_vs_python": float(abs(tc[w_] - py[w_])), "python_vs_f32": float(ep[w_]), "turboc_vs_f32": float(et[w_]), "f32_value": float(f32[w_])}}
        res.append(r); print(json.dumps(r), flush=True)
    ok_ = all(r["turboc_max"] <= max(2 * r["python_max"], 0.005) and r["turboc_rel"] <= 2 * r["python_rel"] for r in res)
    print(f"{'PASS' if ok_ else 'FAIL'} teacher-forced audio against the float32 decoder: turboc no further than twice Python's bf16: " + "; ".join(f"{r['name']}: max {r['turboc_max']:.4f} / {r['python_max']:.4f}, relative {r['turboc_rel']:.4f} / {r['python_rel']:.4f}" for r in res))
    json.dump(res, open(os.path.join(T6, "t6_audio32.json"), "w"), indent=1); sys.exit(0 if ok_ else 1)
else:
    import numpy as np, wave
    J = json.load(open(os.path.join(T6, "cases.json"))); RUNS = {r["name"]: r for r in json.load(open(os.path.join(T6, "runs.json")))}; REFM = {m["name"]: m for m in J["ref"]}
    checks = {}; R = []
    def check(k, ok, d=""): checks[k] = bool(ok); print(f"{'PASS' if ok else 'FAIL'} {k}: {d}", flush=True)
    def b2f(u): return (np.asarray(u, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    def rel(x, y): return float(np.linalg.norm(x - y) / max(np.linalg.norm(y), 1e-30))
    def wav16(p):
        with wave.open(p, "rb") as w: return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float64) / 32768.0, w.getframerate()
    for c in J["cases"]:
        n = c["name"]; z = np.load(os.path.join(T6, n + ".npz")); D = os.path.join(T6, n + "_dump"); run = RUNS[n]; ref = REFM[n]; r = {"name": n, "rc": run["rc"]}
        if run["rc"] not in (0, 3): r["error"] = run["stderr"]; R.append(r); continue
        pi = np.loadtxt(os.path.join(D, "prompt_ids.txt"), dtype=np.int64).reshape(-1, 2); r["ids_equal"] = bool(len(pi) == len(z["ids"]) and (pi[:, 0] == z["ids"]).all() and (pi[:, 1] == z["mask"].astype(np.int64)).all())
        L = len(pi); H = z["embeds"].size // len(z["ids"]); DIFF, START, END, EOS = 151654, 151652, 151653, 151643
        # voices: Python's mean is [voices, longest, vae] (zero beyond each voice's frames); the smask says how many frames each has
        ms = z["mean_shape"].tolist(); r["voices"] = []
        if len(ms) == 3:
            pm = b2f(z["mean"]).reshape(ms); pf = b2f(z["feats"]).reshape(ms); nf = z["smask"].sum(1).tolist()
            for v in range(ms[0]):
                tm = b2f(np.fromfile(os.path.join(D, f"voice_mean_{v}.bf16"), dtype=np.uint16)).reshape(-1, ms[2]); tf = b2f(np.fromfile(os.path.join(D, f"voice_feats_{v}.bf16"), dtype=np.uint16)).reshape(-1, ms[2])
                same = tm.shape[0] == nf[v]
                r["voices"].append({"frames_python": int(nf[v]), "frames_turboc": int(tm.shape[0]), "mean_rel": rel(tm, pm[v, :nf[v]]) if same else None, "feats_rel": rel(tf, pf[v, :nf[v]]) if same else None,
                                    "last_frame_mean_rel": rel(tm[-1], pm[v, nf[v] - 1]) if same else None})
        te = b2f(np.fromfile(os.path.join(D, "prompt_embeds.bf16"), dtype=np.uint16)).reshape(L, -1); pe = b2f(z["embeds"]).reshape(len(z["ids"]), -1)
        if te.shape == pe.shape:
            txt = z["mask"] == 0; r["embeds_rel"] = rel(te, pe); r["text_rows_max_abs"] = float(np.abs(te[txt] - pe[txt]).max()); r["voice_rows_rel"] = rel(te[~txt], pe[~txt]) if (~txt).any() else 0.0
        r["last_rel"] = rel(b2f(np.fromfile(os.path.join(D, "prefill_last.bf16"), dtype=np.uint16)), b2f(z["last"]))
        st = [l.split() for l in open(os.path.join(D, "steps.txt")).read().strip().split("\n")]; tt = [int(x[1]) for x in st]; tl = np.array([[float(v) for v in x[4:]] for x in st]); th = [int(x[0]) for x in st if x[3] == "1"]
        held = set(z["held"].tolist()); pt = [DIFF if i in held else int(t) for i, t in enumerate(z["tok"].tolist())]; pl = z["logits"].astype(np.float64)
        fd = next((i for i, (x, y) in enumerate(zip(tt, pt)) if x != y), None if len(tt) == len(pt) else min(len(tt), len(pt)))
        k = len(tt) if fd is None else fd
        r.update(steps_turboc=len(tt), steps_python=len(pt), first_difference=fd, held_turboc=th, held_python=sorted(held), logits_max_abs_before=float(np.abs(tl[:k] - pl[:k]).max()) if k else None,
                 logits_at_difference={"turboc": tl[fd].tolist(), "python": pl[fd].tolist(), "tokens": [tt[fd], pt[fd]], "u": float(st[fd][2])} if fd is not None and fd < min(len(tt), len(pt)) else None)
        fr = sum(1 for t in tt[:k] if t == DIFF)   # frames both made before the first difference
        tlat = b2f(np.fromfile(os.path.join(D, "latents.bf16"), dtype=np.uint16)).reshape(-1, 64); plat = b2f(z["lat"]).reshape(-1, 64)
        r["frames_common"] = fr; r["latent_rel_median"] = float(np.median([rel(tlat[i], plat[i]) for i in range(fr)])) if fr else None; r["latent_rel_max"] = float(max(rel(tlat[i], plat[i]) for i in range(fr))) if fr else None
        ta = np.fromfile(os.path.join(D, "audio.f32"), dtype=np.float32).astype(np.float64); pa, sr = wav16(os.path.join(T6, n + "_py.wav")); m = min(fr * 3200, len(ta), len(pa))
        r.update(audio_s_turboc=len(ta) / 24000, audio_s_python=len(pa) / 24000, audio_common_s=m / 24000, audio_max_abs=float(np.abs(ta[:m] - pa[:m]).max()) if m else None, audio_rel=rel(ta[:m], pa[:m]) if m else None,
                 audio_peak=float(np.abs(pa).max()), python_sr=sr)
        r["inv_freq_differ"] = int((np.fromfile(os.path.join(D, "inv_freq.f32"), dtype=np.float32) != z["inv_freq"]).sum()) if os.path.exists(os.path.join(D, "inv_freq.f32")) else -1
        r.update(ms_per_step_turboc=run["info"].get("ms_per_step"), ms_per_step_python=ref["ms_per_step"], render_s_per_audio_s_turboc=round(run["info"].get("loop_s", 0) / max(run["info"].get("audio_s", 1e-9), 1e-9), 3),
                 render_s_per_audio_s_python=round(ref["wall_s"] / max(len(pa) / 24000, 1e-9), 3), turboc_total_s=run["info"].get("total_s"), turboc_process_wall_s=run["process_wall_s"], python_render_s=ref["wall_s"])
        # teacher-forced run: every step computed from Python's history, so nothing accumulates
        FD = os.path.join(T6, n + "_forced")
        if run.get("rc_forced") == 0 and os.path.exists(os.path.join(FD, "steps.txt")):
            fs = [l.split() for l in open(os.path.join(FD, "steps.txt")).read().strip().split("\n")]; ftk = [int(x[1]) for x in fs]; fl_ = np.array([[float(v) for v in x[4:]] for x in fs]); ptk = [int(t) for t in z["tok"].tolist()]
            m_ = min(len(ftk), len(ptk)); flat = b2f(np.fromfile(os.path.join(FD, "latents.bf16"), dtype=np.uint16)).reshape(-1, 64); k_ = min(len(flat), len(plat))
            lr = [rel(flat[i], plat[i]) for i in range(k_)]; fa = np.fromfile(os.path.join(FD, "audio.f32"), dtype=np.float32).astype(np.float64); ma = min(len(fa), len(pa))
            pr = lambda x: np.exp(x - x.max(-1, keepdims=True)) / np.exp(x - x.max(-1, keepdims=True)).sum(-1, keepdims=True)
            r["forced"] = {"steps": m_, "steps_python": len(ptk), "same_token": int(sum(1 for i in range(m_) if ftk[i] == ptk[i])), "token_mismatch_steps": [i for i in range(m_) if ftk[i] != ptk[i]][:8],
                           "logits_max_abs": float(np.abs(fl_[:m_] - pl[:m_]).max()), "prob_max_abs": float(np.abs(pr(fl_[:m_] / 0.8) - pr(pl[:m_] / 0.8)).max()), "frames": k_, "frames_python": len(plat),
                           "latent_rel_median": float(np.median(lr)), "latent_rel_p90": float(np.quantile(lr, 0.9)), "latent_rel_max": float(max(lr)), "latent_worst_frame": int(np.argmax(lr)),
                           "audio_samples": ma, "audio_python_samples": len(pa), "audio_max_abs": float(np.abs(fa[:ma] - pa[:ma]).max()), "audio_rel": rel(fa[:ma], pa[:ma]), "segments": int(sum(1 for t in ptk if t == START))}
        else: r["forced"] = {"error": run.get("stderr_forced")}
        r["free_latent_rel_by_frame"] = {str(i): rel(tlat[i], plat[i]) for i in (0, 1, 2, 5, 10, 20, 50, 100, 200) if i < min(len(tlat), len(plat))}
        R.append(r); print(json.dumps(r), flush=True)
    ok = [r for r in R if "error" not in r]
    fo = [r["forced"] for r in ok]
    check("teacher-forced: every step ran", all("error" not in f and f["steps"] == f["steps_python"] and f["frames"] == f["frames_python"] for f in fo), "; ".join(f"{r['name']}: " + (str(r['forced'].get('error')) if 'error' in r['forced'] else f"{r['forced']['steps']} steps, {r['forced']['frames']} frames, {r['forced']['segments']} speech segments") for r in ok))
    if all("error" not in f for f in fo):
        check("teacher-forced: each step's logits against Python's", all(f["prob_max_abs"] < 0.15 for f in fo), "; ".join(f"{r['name']}: logits within {r['forced']['logits_max_abs']:.2f}, token probabilities within {r['forced']['prob_max_abs']:.3f}, same sampled token on {r['forced']['same_token']} of {r['forced']['steps']} steps" for r in ok))
        check("teacher-forced: each frame's latent against Python's", all(f["latent_rel_median"] < 0.05 and f["latent_rel_p90"] < 0.15 for f in fo), "; ".join(f"{r['name']}: relative error median {r['forced']['latent_rel_median']:.4f}, 90th percentile {r['forced']['latent_rel_p90']:.4f}, max {r['forced']['latent_rel_max']:.3f} (frame {r['forced']['latent_worst_frame']})" for r in ok))
        print("INFO teacher-forced audio (decoded from Python's latents) against Python's wav: " + "; ".join(f"{r['name']}: {r['forced']['audio_samples']} samples, largest difference {r['forced']['audio_max_abs']:.4f} of full scale, relative {r['forced']['audio_rel']:.4f}" for r in ok))
        a32 = os.path.join(T6, "t6_audio32.json")   # written by the audio32 step: both renderers' audio against a float32 decoder
        if os.path.exists(a32):
            A = json.load(open(a32))
            check("teacher-forced: audio against the float32 decoder, turboc no further than twice Python", all(f["audio_samples"] == f["audio_python_samples"] for f in fo) and all(x["turboc_max"] <= max(2 * x["python_max"], 0.005) and x["turboc_rel"] <= 2 * x["python_rel"] for x in A),
                  "; ".join(f"{x['name']}: largest error turboc {x['turboc_max']:.4f} / Python {x['python_max']:.4f}, relative {x['turboc_rel']:.4f} / {x['python_rel']:.4f}" for x in A))
        else: check("teacher-forced: audio against the float32 decoder (run the audio32 step first)", False, "t6_audio32.json is missing")
    print("INFO free-running latent error against Python by frame: " + "; ".join(f"{r['name']}: " + ", ".join(f"{k}: {v:.2f}" for k, v in r["free_latent_rel_by_frame"].items()) for r in ok))
    check("every case ran", len(ok) == len(R), "; ".join(f"{r['name']}: rc {r['rc']}" for r in R))
    check("prompt ids and mask identical", all(r["ids_equal"] for r in ok), "")
    check("text rows of the prompt's embeddings identical", all(r.get("text_rows_max_abs") == 0.0 for r in ok), "; ".join(f"{r['name']}: {r.get('text_rows_max_abs')}" for r in ok))
    check("voice features within bf16 noise", all(v["frames_python"] == v["frames_turboc"] and v["feats_rel"] is not None and v["feats_rel"] < 0.05 for r in ok for v in r["voices"]),
          "; ".join(f"{r['name']}: " + ", ".join(f"{v['frames_turboc']}/{v['frames_python']} frames mean {v['mean_rel']:.4f} feats {v['feats_rel']:.4f} last frame {v['last_frame_mean_rel']:.4f}" if v["mean_rel"] is not None else f"{v['frames_turboc']}/{v['frames_python']} frames" for v in r["voices"]) for r in ok))
    check("prompt embeddings and the prefill's last hidden state", all(r.get("embeds_rel", 1) < 0.05 and r["last_rel"] < 0.05 for r in ok), "; ".join(f"{r['name']}: embeddings {r.get('embeds_rel', -1):.4f}, last hidden {r['last_rel']:.4f}" for r in ok))
    check("the first 20 tokens equal Python's", all(r["first_difference"] is None or r["first_difference"] >= 20 for r in ok), "; ".join(f"{r['name']}: {r['steps_turboc']} steps (Python {r['steps_python']}), first difference {r['first_difference']}" for r in ok))
    def close(r):
        d = r["logits_at_difference"]
        return d is None or float(np.abs(np.array(d["turboc"]) - np.array(d["python"])).max()) < 1.0
    print("INFO logits where the free-running takes part: " + ("; ".join(f"{r['name']}: " + ("same take" if r["first_difference"] is None else "ends differ in length" if r["logits_at_difference"] is None else f"step {r['first_difference']} u {r['logits_at_difference']['u']:.4f} turboc {np.round(r['logits_at_difference']['turboc'], 2).tolist()} python {np.round(r['logits_at_difference']['python'], 2).tolist()}") for r in ok)))
    print("INFO free-running audio before the first token difference: " + "; ".join(f"{r['name']}: {r['audio_common_s']:.1f} s in common, largest sample difference {r['audio_max_abs']:.4f} (peak {r['audio_peak']:.2f}), relative {r['audio_rel']:.4f}" for r in ok))
    check("take lengths within 30%", all(abs(r["audio_s_turboc"] - r["audio_s_python"]) <= 0.3 * r["audio_s_python"] for r in ok), "; ".join(f"{r['name']}: {r['audio_s_turboc']:.1f} s / Python {r['audio_s_python']:.1f} s" for r in ok))
    print("INFO tail hold steps (turboc / python): " + "; ".join(f"{r['name']}: {r['held_turboc']} / {r['held_python']}" for r in ok))
    print("INFO position frequencies that differ from the model's: " + ", ".join(str(r["inv_freq_differ"]) for r in ok) + " of 64")
    print("TIME ms per step (turboc / Python): " + "; ".join(f"{r['name']} {r['ms_per_step_turboc']} / {r['ms_per_step_python']}" for r in ok))
    print("TIME render s per second of audio (turboc loop / Python render call): " + "; ".join(f"{r['name']} {r['render_s_per_audio_s_turboc']} / {r['render_s_per_audio_s_python']}" for r in ok))
    print("TIME whole turboc process, model load included, s (against Python's render call alone): " + "; ".join(f"{r['name']} {r['turboc_process_wall_s']} ({r['python_render_s']})" for r in ok))
    json.dump({"checks": checks, "cases": R}, open(os.path.join(T6, "t6_result.json"), "w"), indent=1)
    bad = [k for k, v in checks.items() if not v]; print(f"{len(checks) - len(bad)} PASS, {len(bad)} FAIL of {len(checks)}"); sys.exit(1 if bad else 0)
