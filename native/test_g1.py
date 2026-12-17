"""native/test_g1.py: chunk G1's check, by its builder: native/turboc/vv_guard.hpp (through guard_cli) against the reference
guards in vibevoice_turbo/vv_rollback.py. CPU only; no model.

  A  frame levels: guard_cli db against numpy's own expression, bit for bit, for the three frame sizes the guards use
  B  scan(): the issue list of every file in a corpus (real takes and synthetic defects) equals vv_rollback.scan()'s:
     same count, and per issue the same rule text, t0 and t1. Every guard kind must fire at least once in the REFERENCE
     over the corpus, and at least one file must come back with no issue, or the comparison proves little.
  C  floor_limits() and lead_limits() on the reference clips equal the reference's

usage: python native/test_g1.py OUT_DIR --cli native/turboc/guard_cli --takes A.wav B.wav ... --voices V1.wav ... [--base TAKE.wav]
"""
import argparse, glob, json, os, subprocess, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np, soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from vibevoice_turbo import vv_rollback as R

GUARDS = ("floor", "lowband", "deadair", "music", "lead", "speech", "click", "dropout", "endcliff")
SR = 24000
KINDS = {"floor": ("floor", "floors"), "lowband": ("low",), "deadair": ("dead",), "music": ("music",), "pure tone": ("pure",),
         "lead": ("lead-in:",), "speech": ("no",), "click": ("click",), "dropout": ("dropout",), "endcliff": ("end",)}


def db(x):
    return 20 * np.log10(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-9)


def amp(dbfs):
    return 10 ** (dbfs / 20)


def synth(base, out, fade=False):
    """Synthetic defects built on a real take (float32, 24 kHz). Returns {name: path}.
    fade: the 20 s head of the take decays over 0.4 s (100 dB) instead of being cut (a cut into silence is itself an end cliff,
    which then fires before the defect that follows it: wanted in test_g1, in the way in test_g3a)."""
    rng = np.random.default_rng(1217); files = {}
    h = 480; n = len(base) // h
    lv = np.array([db(base[i * h:(i + 1) * h]) for i in range(n)])
    t = lambda s: np.arange(int(s * SR)) / SR
    z = lambda s: np.zeros(int(s * SR), np.float32)
    noise = lambda s, d: (rng.standard_normal(int(s * SR)) * amp(d)).astype(np.float32)
    tone = lambda s, f, d: (np.sin(2 * np.pi * f * t(s)) * amp(d) * np.sqrt(2)).astype(np.float32)

    def put(name, x):
        p = os.path.join(out, f"syn_{'f_' if fade else ''}{name}.wav"); sf.write(p, np.clip(x, -1, 1).astype(np.float32), SR, subtype="FLOAT"); files[name] = p

    # a loud stretch (speech) and where it starts, on a 3200-sample boundary
    loud = [i for i in range(50, n - 100) if (lv[i - 5:i + 8] > -35).all()]
    s_at = (loud[len(loud) // 2] * h // 3200) * 3200 if loud else None
    head = base[: min(len(base), 20 * SR)].copy()
    if fade: k = int(0.4 * SR); head[-k:] *= (10 ** (-np.linspace(0.0, 100.0, k) / 20)).astype(np.float32)   # 100 dB over 0.4 s: no cliff
    put("clean_head", head)
    # click: a 40 ms burst that starts at its peak (-25 dB) and decays, in 0.5 s of silence each side. (A burst of steady noise
    # is NOT a click by the rule: its largest sample comes late, so its rise is slow. That shape is here too, as the negative.)
    tt = t(0.04); put("click", np.concatenate([head, z(0.5), (amp(-25) * np.exp(-tt / 0.006) * np.cos(2 * np.pi * 2500 * tt)).astype(np.float32), z(0.5), head[: 3 * SR]]))
    put("noise_burst", np.concatenate([head, z(0.5), noise(0.03, -28), z(0.5), head[: 3 * SR]]))
    # pure tone in a pause; music (8 steady lines) ; a quiet chord in a pause over a low noise bed
    put("tone", np.concatenate([head, z(0.4), tone(0.7, 1000, -30), z(0.4)]))
    put("music", np.concatenate([head, sum(tone(1.5, f, -30) for f in (440, 660, 880, 1100, 1320, 1760, 2200, 2640)), z(0.3)]))
    put("chord", np.concatenate([head, noise(1.5, -78) + tone(1.5, 523.25, -52) + tone(1.5, 659.25, -52) + tone(1.5, 783.99, -52) + tone(1.5, 1046.5, -52), z(0.3)]))
    # dead air: 2.6 s of digital silence inside the take
    put("deadair", np.concatenate([head[: 8 * SR], z(2.6), head[8 * SR:]]))
    # noise floors: rule 1 (-52 dB under 7 s) and rule 2 (-66 dB under 13 s)
    x = np.concatenate([head, head]); x[: 7 * SR] += noise(7, -52); put("floor1", x)
    x = np.concatenate([head, head]); x[: 13 * SR] += noise(13, -66); put("floor2", x)
    # a 50 Hz hum in a pause
    put("lowband", np.concatenate([head, z(0.3), tone(0.8, 50, -30), z(0.3)]))
    # openings: sound on the first sample; a second of murmur with no speech
    put("leadin", np.concatenate([noise(0.02, -30), z(0.3), head]))
    put("nospeech", np.concatenate([noise(3.0, -45)]))
    if s_at is not None:
        # dropout: one 60 ms hole in speech; end cliff: speech cut to digital silence for 0.5 s; and at the take's end
        x = base.copy(); x[s_at: s_at + 1440] = 0; put("dropout", x[: s_at + 5 * SR])
        x = base.copy(); x[s_at: s_at + 12000] = 0; put("cliff_mid", x[: s_at + 5 * SR])
        put("cliff_end", np.concatenate([base[: s_at], z(0.2)]))
    return files


def cpp_scan(cli, path, extra=()):
    r = subprocess.run([cli, "scan", path, "--guards", ",".join(GUARDS), *extra], capture_output=True, text=True)
    if r.returncode != 0: raise RuntimeError(f"guard_cli scan {path}: {r.stderr.strip()}")
    return json.loads(r.stdout)


def same(a, b):
    return len(a) == len(b) and all(x["rule"] == y["rule"] and x["t0"] == y["t0"] and x["t1"] == y["t1"] for x, y in zip(a, b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--cli", required=True); ap.add_argument("--takes", nargs="*", default=[])
    ap.add_argument("--voices", nargs="*", default=[]); ap.add_argument("--base", default=None)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    takes = [p for g in a.takes for p in sorted(glob.glob(g))]; voices = [p for g in a.voices for p in sorted(glob.glob(g))]
    takes = [p for p in takes if sf.info(p).samplerate == SR]; voices24 = [p for p in voices if sf.info(p).samplerate == SR]
    res = {"checks": {}, "takes": len(takes), "voices": len(voices24)}; ok = lambda k, v, d: res["checks"].__setitem__(k, {"pass": bool(v), **d})

    # ---- A: frame levels
    probe = (takes + voices24)[:6]; nfr = 0; ndiff = 0; worst = 0.0
    for p in probe:
        x, _ = sf.read(p, dtype="float32", always_2d=True); x = x.mean(1)
        for h in (160, 240, 480):
            n = len(x) // h
            if n == 0: continue
            ref = 20 * np.log10(np.sqrt((x[: n * h].reshape(n, h).astype(np.float64) ** 2).mean(1)) + 1e-9)
            out = subprocess.run([a.cli, "db", p, str(h)], capture_output=True, text=True, check=True).stdout.split()
            got = np.array([float.fromhex(v) for v in out])
            nfr += n; d = ref != got; ndiff += int(d.sum()) + abs(len(got) - n)
            if d.any(): worst = max(worst, float(np.abs(ref - got)[d].max()))
    ok("A_frame_levels_bit_identical", nfr > 0 and ndiff == 0, {"frames": nfr, "differ": ndiff, "largest_difference_db": worst, "files": len(probe)})

    # ---- B: scan
    base = a.base or (takes[0] if takes else None)
    syn = {}
    if base:
        bx, _ = sf.read(base, dtype="float32", always_2d=True); syn = synth(bx.mean(1), a.out)
    corpus = [("take", p) for p in takes] + [("syn:" + k, p) for k, p in syn.items()]
    rows = []; fired = {k: 0 for k in KINDS}; clean = 0; t_py = t_cc = 0.0
    for kind, p in corpus:
        t0 = time.time(); py = R.scan(p, guards=GUARDS); t1 = time.time(); cc = cpp_scan(a.cli, p); t2 = time.time(); t_py += t1 - t0; t_cc += t2 - t1
        for i in py:
            w = i["rule"].split()[0]
            for k, ws in KINDS.items():
                if w in ws and not (k == "music" and i["rule"].startswith("pure")): fired[k] += 1
        clean += not py
        rows.append({"file": p, "kind": kind, "s": round(sf.info(p).duration, 1), "py": len(py), "cpp": len(cc), "same": same(py, cc),
                     "py_issues": py if not same(py, cc) else None, "cpp_issues": cc if not same(py, cc) else None, "rules": [i["rule"].split(":")[0][:40] for i in py]})
        print(f"  {'ok  ' if rows[-1]['same'] else 'DIFF'} {kind:<16} py {len(py):3d} cpp {len(cc):3d}  {os.path.basename(p)}", flush=True)
    bad = [r for r in rows if not r["same"]]
    res["scan"] = rows; res["fired_in_reference"] = fired; res["clean_files"] = clean; res["scan_seconds"] = {"python": round(t_py, 1), "cpp": round(t_cc, 1)}
    ok("B_scan_issue_lists_equal", rows and not bad, {"files": len(rows), "differ": len(bad), "issues_in_reference": sum(r["py"] for r in rows), "audio_s": round(sum(r["s"] for r in rows), 1)})
    ok("B_every_guard_fired_in_reference", all(v > 0 for v in fired.values()), {"fired": fired})
    ok("B_a_clean_file_exists", clean > 0, {"clean_files": clean})

    # ---- C: per-voice limits
    lim = []
    sets = [[v] for v in voices24] + ([voices24[:2], voices24[:4]] if len(voices24) >= 4 else [])
    for vs in sets:
        for margin, lead in ((5.0, "8"), (5.0, "strict"), (3.0, "12.5"), (5.0, "off")):
            pf = R.floor_limits(vs, margin=margin); pl = R.lead_limits(vs, limit=lead if lead in ("strict", "off") else float(lead))
            c = json.loads(subprocess.run([a.cli, "limits", "--margin", str(margin), "--lead", lead, *vs], capture_output=True, text=True, check=True).stdout)
            cf, cl = c["floor"], c["lead"]
            same_f = pf["applied"] == cf["applied"] and pf["limit_db"] == cf["limit_db"] and [v["floor_db"] for v in pf["voices"]] == [v["floor_db"] for v in cf["voices"]] and [v["clip_s"] for v in pf["voices"]] == [v["clip_s"] for v in cf["voices"]]
            same_l = pl["mode"] == cl["mode"] and pl["applied"] == cl["applied"] and pl["limit_db"] == cl["limit_db"] and [v["lead_db"] for v in pl["voices"]] == [v["lead_db"] for v in cl["voices"]]
            lim.append({"voices": [os.path.basename(v) for v in vs], "margin": margin, "lead": lead, "floor_same": same_f, "lead_same": same_l,
                        "py": None if same_f and same_l else {"floor": pf, "lead": pl}, "cpp": None if same_f and same_l else c,
                        "floor_limit": pf["limit_db"], "lead_limit": pl["limit_db"], "floor_applied": pf["applied"], "lead_applied": pl["applied"]})
    res["limits"] = lim
    ok("C_floor_limits_equal", lim and all(r["floor_same"] for r in lim), {"cases": len(lim), "differ": sum(not r["floor_same"] for r in lim), "raised_by_a_voice": sum(r["floor_applied"] == "voice" for r in lim)})
    ok("C_lead_limits_equal", lim and all(r["lead_same"] for r in lim), {"cases": len(lim), "differ": sum(not r["lead_same"] for r in lim), "raised_by_a_voice": sum(r["lead_applied"] == "voice" for r in lim)})

    res["passed"] = sum(c["pass"] for c in res["checks"].values()); res["of"] = len(res["checks"])
    json.dump(res, open(os.path.join(a.out, "g1_result.json"), "w"), indent=1)
    for k, c in res["checks"].items(): print(("PASS " if c["pass"] else "FAIL ") + k, {x: y for x, y in c.items() if x != "pass"})
    print(f"test_g1: {res['passed']} of {res['of']}")
    return 0 if res["passed"] == res["of"] else 1


if __name__ == "__main__":
    sys.exit(main())
