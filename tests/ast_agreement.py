#!/usr/bin/env python
"""ast_agreement.py: does the AST music guard decide the same in a lower precision as in float32, and what does a slower cadence miss?
Each take streams through the guard's own windowing (vv_rollback.scan with guards=("ast",): 0.133 s chunks, a check every
Watch.CHECK_EVERY chunks, the last AST_WIN_S of audio scored once AST_EVERY_S of new audio has arrived), and every window's score is
recorded. Configurations: float32 at cadence 1 s (the reference), each --dtypes at cadence 1 s, and each dtype at every --every.
Reported:
  precision  max |p_dtype - p_fp32| over all windows (and per label group), and per take the decision (any window >= thr) at each
             --thr: takes where it differs from float32.
  batched    the same windows scored in batches of --batch (ast_music_scores, as BatchWatch scores the rows due at one check) vs one at
             a time, in each dtype: max |diff|, decisions that differ.
  cadence    per dtype and cadence: takes that fire, per label group, and takes that fire at 1 s but not at the slower cadence.
Labels (optional): a JSON {wav path: group}. Groups are only counted, never used to choose anything.
--ref-music (optional): a JSON {wav path: whole-take music score from an earlier offline evaluation that scored 2 s windows starting
every 1 s, the last one zero-padded to 0.5 s}; those windows are scored again in float32 here, as a check that this pipeline
reproduces it.
Run:  python tests/ast_agreement.py OUT.json --takes LIST.txt [--labels L.json] [--dtypes float16 bfloat16] [--thr 0.1 0.15] [--every 2]
"""
import argparse, json, os, sys, time
ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("out"); ap.add_argument("--takes", required=True, help="file with one wav path per line")
ap.add_argument("--labels", default=None); ap.add_argument("--dtypes", nargs="+", default=["float16"])
ap.add_argument("--thr", type=float, nargs="+", default=[0.1, 0.15]); ap.add_argument("--every", type=float, nargs="+", default=[2.0])
ap.add_argument("--batch", type=int, default=4); ap.add_argument("--lib", default=None); ap.add_argument("--ref-music", default=None)
a = ap.parse_args()
sys.path.insert(0, os.path.abspath(a.lib) if a.lib else os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, soundfile as sf, torch
from vibevoice_turbo import vv_rollback as RB


def log(*x): print(time.strftime("%H:%M:%S"), *x, flush=True)


takes = [l.strip() for l in open(a.takes) if l.strip()]
lab = json.load(open(a.labels)) if a.labels else {}
rec = []                                                   # (n, window) of every score the guard asks for, in order
_single = RB.ast_music_score
def recording(x24):
    s = _single(x24); rec.append((len(x24), s)); return s


def run(dtype, every):
    """{take: [(window end sample, score), ...]} for one configuration, through vv_rollback.scan."""
    RB.AST_DTYPE = getattr(torch, dtype); RB.Watch.AST_EVERY_S = every; RB.ast_music_score = recording
    out = {}; t0 = time.time()
    try:
        for i, p in enumerate(takes):
            ends = []
            orig = RB.Watch._ast
            def _ast(self, ends=ends):
                n = len(self.buf); k = len(rec); r = orig(self)
                if len(rec) > k: ends.append((n, rec[-1][1]))
                return r
            RB.Watch._ast = _ast
            try: RB.scan(p, guards=("ast",))
            finally: RB.Watch._ast = orig
            out[p] = ends
    finally:
        RB.ast_music_score = _single
    log(f"{dtype} every {every}: {sum(len(v) for v in out.values())} windows over {len(takes)} takes in {time.time() - t0:.0f} s")
    return out


def decide(sc, thr): return {p: bool(v) and max(s for _, s in v) >= thr for p, v in sc.items()}


def groups(sel):
    g = {}
    for p in sel: g[lab.get(p, "unlabelled")] = g.get(lab.get(p, "unlabelled"), 0) + 1
    return g


if a.ref_music:
    from scipy.signal import resample_poly
    RB.AST_DTYPE = torch.float32; A = RB._ast_model(); rm = json.load(open(a.ref_music)); dd = []
    for p, v in rm.items():
        x, sr = sf.read(p, dtype="float32", always_2d=True); x = resample_poly(x.mean(1), 2, 3).astype(np.float32)
        segs = [x[int(s * 16000): int((s + 2.0) * 16000)] for s in np.arange(0, max(0.01, len(x) / 16000 - 1.0), 1.0)]
        segs = [z if len(z) >= 8000 else np.pad(z, (0, 8000 - len(z))) for z in segs]; best = 0.0
        for k in range(0, len(segs), 16):
            f = A["fe"](segs[k: k + 16], sampling_rate=16000, return_tensors="pt")
            with torch.no_grad(): pr = torch.sigmoid(A["m"](**{q: w.to(A["dev"]) for q, w in f.items()}).logits.float())
            best = max(best, float(pr[:, A["mus"]].max()))
        dd.append(abs(best - v))
    ref_check = {"takes": len(dd), "max_abs_diff_vs_stored": max(dd), "median": float(np.median(dd))}
    log("reproduces the stored offline scores:", ref_check)
R = {"takes": len(takes), "labels": groups(takes), "thr": a.thr, "dtypes": a.dtypes, "every": a.every, "gpu": torch.cuda.get_device_name(0)}
if a.ref_music: R["ref_music_check"] = ref_check
ref = run("float32", 1.0)
R["fp32_fires"] = {str(t): groups([p for p, d in decide(ref, t).items() if d]) for t in a.thr}
R["precision"] = {}; R["cadence"] = {}; R["batched"] = {}
for dt in a.dtypes:
    sc = run(dt, 1.0); diffs = {}; mx = 0.0; nmis = 0
    for p in takes:
        A, B = ref[p], sc[p]
        if [n for n, _ in A] != [n for n, _ in B]: nmis += 1; continue
        d = max([abs(x - y) for (_, x), (_, y) in zip(A, B)] or [0.0]); mx = max(mx, d)
        g = lab.get(p, "unlabelled"); diffs[g] = max(diffs.get(g, 0.0), d)
    dec = {str(t): [p for p in takes if decide(ref, t)[p] != decide(sc, t)[p]] for t in a.thr}
    R["precision"][dt] = {"max_abs_diff": mx, "max_abs_diff_by_group": diffs, "window_mismatch_takes": nmis,
                          "decisions_differ": {t: len(v) for t, v in dec.items()}, "differing_takes": dec,
                          "fires": {str(t): groups([p for p, d in decide(sc, t).items() if d]) for t in a.thr},
                          "max_score_shift_near_thr": sorted([(round(max(s for _, s in ref[p]), 4), round(max(s for _, s in sc[p]), 4))
                                                              for p in takes if ref[p] and any(abs(max(s for _, s in ref[p]) - t) < 0.02 for t in a.thr)])}
    log(dt, json.dumps({k: v for k, v in R["precision"][dt].items() if k != "differing_takes"}))
    json.dump(R, open(a.out, "w"), indent=1)
    for ev in a.every:
        sc2 = run(dt, ev); base = sc
        R["cadence"][f"{dt}_every_{ev:g}"] = {
            "windows": sum(len(v) for v in sc2.values()), "windows_1s": sum(len(v) for v in base.values()),
            "fires": {str(t): groups([p for p, d in decide(sc2, t).items() if d]) for t in a.thr},
            "missed_vs_1s": {str(t): groups([p for p in takes if decide(base, t)[p] and not decide(sc2, t)[p]]) for t in a.thr},
            "missed_takes": {str(t): [p for p in takes if decide(base, t)[p] and not decide(sc2, t)[p]] for t in a.thr},
            "added_vs_1s": {str(t): groups([p for p in takes if decide(sc2, t)[p] and not decide(base, t)[p]]) for t in a.thr},
            "subset_of_1s_windows": all(set(n for n, _ in sc2[p]) <= set(n for n, _ in base[p]) for p in takes)}
        log(dt, ev, json.dumps({k: v for k, v in R["cadence"][f"{dt}_every_{ev:g}"].items() if k != "missed_takes"}))
        json.dump(R, open(a.out, "w"), indent=1)
    # batched vs one at a time, on the 1 s windows of the takes (every window, in batches of a.batch)
    RB.AST_DTYPE = getattr(torch, dt); mx = 0.0; flips = {str(t): 0 for t in a.thr}
    for p in takes:
        if not sc[p]: continue
        x, sr = sf.read(p, dtype="float32", always_2d=True); x = x.mean(1); w = int(RB.Watch.AST_WIN_S * RB.Watch.SR)
        wins = [x[n - w: n] for n, _ in sc[p]]; bs = []
        for k in range(0, len(wins), a.batch): bs += RB.ast_music_scores(wins[k: k + a.batch])
        one = [s for _, s in sc[p]]; mx = max(mx, max(abs(u - v) for u, v in zip(bs, one)))
        for t in a.thr: flips[str(t)] += (max(bs) >= t) != (max(one) >= t)
    R["batched"][dt] = {"batch": a.batch, "max_abs_diff_vs_single": mx, "decisions_differ": flips}
    log(dt, "batched", R["batched"][dt]); json.dump(R, open(a.out, "w"), indent=1)
log("DONE")
