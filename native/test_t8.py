#!/usr/bin/env python
"""test_t8.py: tests for chunk T8 input-handling & serve.parse() parity fixes in turboc.cu.
Covers all 5 findings from turboc_gpu_tests.md:
  1. Stale output file at --out is removed when a render fails.
  2. Unlabeled continuation lines are joined to the previous turn (and text before any speaker label is refused).
  3. Leading UTF-8 BOM is refused with a clear message.
  4. Gapped speaker numbers: out-of-range speaker id refused; valid subset (e.g. Speaker 2 with 2 voices) selects voice 2.
  5. Bad numeric CLI flags (--seed, --steps, --cfg, --port) give clear messages instead of bare stoi/stoull/stof.
"""
import argparse, json, os, subprocess, sys
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def prep_voices_24k(src_dir, dst_dir, names):
    os.makedirs(dst_dir, exist_ok=True)
    out = []
    for nm in names:
        dst = os.path.join(dst_dir, nm)
        if not os.path.exists(dst):
            x, sr = sf.read(os.path.join(src_dir, nm), dtype="float32", always_2d=True)
            x = x.mean(1)
            if sr != 24000:
                g = np.gcd(sr, 24000)
                x = resample_poly(x, 24000 // g, sr // g).astype(np.float32)
            sf.write(dst, x, 24000, subtype="PCM_16")
        out.append(dst)
    return out


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--tokenizer-dir", required=True)
    ap.add_argument("--turboc", required=True)
    ap.add_argument("--voices-dir", required=True)
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    v1, v2 = prep_voices_24k(a.voices_dir, os.path.join(a.out_dir, "voices24"), ["en-Alice_woman.wav", "en-Carter_man.wav"])
    base = [a.turboc, "--model", a.model_dir, "--tokenizer", a.tokenizer_dir, "--quiet"]
    checks = []

    # 1. Bad numeric CLI flags -> clear message (no bare stoi/stoull/stof)
    for flag, bad in (("--seed", "abc"), ("--seed", "-5"), ("--steps", "7x"), ("--cfg", "nan"), ("--port", "nope")):
        r = run(base + ["--text", "Speaker 1: hi", "--voice", v1, "--out", os.path.join(a.out_dir, "x.wav"), flag, bad])
        msg = (r.stdout + r.stderr).strip()
        ok = r.returncode != 0 and f"invalid number for {flag}" in msg and msg not in ("stoi", "stoull", "stof")
        checks.append((f"T8.1 bad {flag}={bad} gives clear message", ok, msg[:80]))

    # 2. Leading UTF-8 BOM refused + stale output file removed
    bom_out = os.path.join(a.out_dir, "stale_bom.wav")
    open(bom_out, "wb").write(b"OLD_STALE_DATA")
    r = run(base + ["--text", "\ufeffSpeaker 1: Hello.", "--voice", v1, "--out", bom_out])
    msg = (r.stdout + r.stderr).strip()
    checks.append(("T8.2 BOM refused with clear message", r.returncode != 0 and "BOM" in msg, msg[:80]))
    checks.append(("T8.3 stale output file removed on failed run", not os.path.exists(bom_out), f"exists={os.path.exists(bom_out)}"))

    # 3. Text before any speaker label refused
    pre_out = os.path.join(a.out_dir, "stale_pre.wav")
    open(pre_out, "wb").write(b"OLD")
    r = run(base + ["--text", "Orphan line\nSpeaker 1: Hello.", "--voice", v1, "--out", pre_out])
    msg = (r.stdout + r.stderr).strip()
    checks.append(("T8.4 text before speaker refused & stale removed", r.returncode != 0 and "before any speaker" in msg and not os.path.exists(pre_out), msg[:80]))

    # 4. Gapped speaker out of range refused (Speaker 3 with 2 voices)
    gap_out = os.path.join(a.out_dir, "stale_gap.wav")
    open(gap_out, "wb").write(b"OLD")
    r = run(base + ["--text", "Speaker 1: Hi.\nSpeaker 3: Bye.", "--voice", v1, "--voice", v2, "--out", gap_out])
    msg = (r.stdout + r.stderr).strip()
    checks.append(("T8.5 gapped speaker 3 with 2 voices refused", r.returncode != 0 and "speaker 3 has no voice" in msg and not os.path.exists(gap_out), msg[:80]))

    # 5. Unlabeled continuation line joined to previous turn -> identical prompt_tokens to single-line joined text
    c1 = os.path.join(a.out_dir, "cont_multi.wav")
    c2 = os.path.join(a.out_dir, "cont_joined.wav")
    r1 = run(base + ["--text", "Speaker 1: The rain stopped\njust before noon.", "--voice", v1, "--out", c1, "--seed", "1234"])
    r2 = run(base + ["--text", "Speaker 1: The rain stopped just before noon.", "--voice", v1, "--out", c2, "--seed", "1234"])
    ok_cont = False
    info_cont = f"rc={r1.returncode},{r2.returncode}"
    if r1.returncode == 0 and r2.returncode == 0:
        j1, j2 = json.loads(r1.stdout.strip().splitlines()[-1]), json.loads(r2.stdout.strip().splitlines()[-1])
        ok_cont = (j1["prompt_tokens"] == j2["prompt_tokens"]) and (open(c1, "rb").read() == open(c2, "rb").read())
        info_cont = f"tokens={j1['prompt_tokens']}=={j2['prompt_tokens']}"
    checks.append(("T8.6 continuation line joined identically to single line", ok_cont, info_cont))

    # 6. Gapped valid speaker (only Speaker 2 given 2 voices) renders with voice 2, matching Speaker 1 given voice 2
    g1 = os.path.join(a.out_dir, "gap_s2.wav")
    g2 = os.path.join(a.out_dir, "gap_v2.wav")
    rg1 = run(base + ["--text", "Speaker 2: Good morning.", "--voice", v1, "--voice", v2, "--out", g1, "--seed", "1234"])
    rg2 = run(base + ["--text", "Speaker 1: Good morning.", "--voice", v2, "--out", g2, "--seed", "1234"])
    ok_gap = False
    info_gap = f"rc={rg1.returncode},{rg2.returncode}"
    if rg1.returncode == 0 and rg2.returncode == 0:
        ok_gap = open(g1, "rb").read() == open(g2, "rb").read()
        info_gap = "byte-identical" if ok_gap else "DIFFER"
    checks.append(("T8.7 Speaker 2 with [v1, v2] == Speaker 1 with [v2]", ok_gap, info_gap))

    passed = 0
    for label, ok, val in checks:
        print(f"{'PASS' if ok else 'FAIL'} {label}: {val}")
        passed += int(ok)
    print(f"test_t8: {passed} of {len(checks)}")
    sys.exit(0 if passed == len(checks) else 1)


if __name__ == "__main__":
    main()
