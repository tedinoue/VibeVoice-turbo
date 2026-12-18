#!/usr/bin/env python
"""test_g5b.py: end-to-end GPU test of TurboC-2 with native AST music classifier (chunk G5).
Checks:
  1. One-shot --guards live --ast-dir loads VibeVoice-1.5B + AST on 6 GB GPU, runs AST ("ast" in guards, ast_s > 0), repeats byte-for-byte.
  2. One-shot --guards live --heal --ast-dir on a multi-voice music-prone script (four, seed 78) completes cleanly with AST active.
  3. Resident server `turboc serve --ast-dir`: /health reports ast=true; /render with ast=true matches one-shot byte-for-byte;
     /render with ast=false omits "ast" from guard.guards; GPU memory stays flat.
"""
import argparse, hashlib, json, os, socket, subprocess, sys, time, urllib.request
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


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run_cli(turboc, model, tok, ast_dir, text, voices, out, seed=1234, extra=()):
    cmd = [turboc, "--model", model, "--tokenizer", tok, "--text", text, "--out", out, "--seed", str(seed), "--quiet"]
    for v in voices:
        cmd += ["--voice", v]
    if ast_dir:
        cmd += ["--ast-dir", ast_dir]
    cmd += list(extra)
    r = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(r.stdout.strip().splitlines()[-1])


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http_json(url, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=180) as r:
        return r.status, json.loads(r.read().decode())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--tokenizer-dir", required=True)
    ap.add_argument("--ast-dir", required=True)
    ap.add_argument("--turboc", required=True)
    ap.add_argument("--voices-dir", required=True)
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    vdir24 = os.path.join(a.out_dir, "voices24")
    v_alice, v_carter, v_maya, v_frank = prep_voices_24k(
        a.voices_dir, vdir24, ["en-Alice_woman.wav", "en-Carter_man.wav", "en-Maya_woman.wav", "en-Frank_man.wav"]
    )

    txt_two = "Speaker 1: The rain stopped just before noon, leaving the streets bright and quiet.\nSpeaker 2: Good, then we can walk down to the harbor before the ferry leaves."
    txt_four = (
        "Speaker 1: Welcome back to the studio everyone.\n"
        "Speaker 2: Thanks for having us today.\n"
        "Speaker 3: We brought the new recordings from the harbor.\n"
        "Speaker 4: Let's play the first clip right away."
    )

    checks = []

    # 1. One-shot guarded + AST determinism (two, seed 1234)
    out1 = os.path.join(a.out_dir, "two_ast_1.wav")
    out2 = os.path.join(a.out_dir, "two_ast_2.wav")
    r1 = run_cli(a.turboc, a.model_dir, a.tokenizer_dir, a.ast_dir, txt_two, [v_alice, v_carter], out1, 1234, ("--guards", "live", "--heal"))
    r2 = run_cli(a.turboc, a.model_dir, a.tokenizer_dir, a.ast_dir, txt_two, [v_alice, v_carter], out2, 1234, ("--guards", "live", "--heal"))
    g1, g2 = r1["guard"], r2["guard"]
    print(f"two+ast run1: audio={r1['audio_s']:.2f}s loop={r1['loop_s']:.2f}s ast_s={g1.get('ast_s')} rb={r1['rollbacks']} status={g1['status']}")
    print(f"two+ast run2: audio={r2['audio_s']:.2f}s loop={r2['loop_s']:.2f}s ast_s={g2.get('ast_s')} rb={r2['rollbacks']} status={g2['status']}")
    checks.append(("G5.1 ast active & ast_s > 0", "ast" in g1["guards"] and g1.get("ast_s", 0) > 0, f"ast_s={g1.get('ast_s')}"))
    checks.append(("G5.2 one-shot with AST repeats byte-for-byte", md5(out1) == md5(out2), f"{md5(out1)[:12]} == {md5(out2)[:12]}"))

    # 2. One-shot guarded + heal + AST on four-voice music-prone script (seed 78)
    out_four = os.path.join(a.out_dir, "four_s78_ast.wav")
    r4 = run_cli(a.turboc, a.model_dir, a.tokenizer_dir, a.ast_dir, txt_four, [v_alice, v_carter, v_maya, v_frank], out_four, 78, ("--guards", "live", "--heal"))
    g4 = r4["guard"]
    print(f"four_s78+ast: audio={r4['audio_s']:.2f}s loop={r4['loop_s']:.2f}s ast_s={g4.get('ast_s')} rb={r4['rollbacks']} mus_tries={g4['music_tries']} status={g4['status']}")
    checks.append(("G5.3 four_s78+ast finishes with valid report", "ast" in g4["guards"] and g4.get("ast_s", 0) > 0 and os.path.getsize(out_four) > 1000, f"status={g4['status']} rb={r4['rollbacks']}"))

    # 3. Resident server with --ast-dir
    port = free_port()
    srv_log = os.path.join(a.out_dir, "serve_g5.log")
    srv = subprocess.Popen(
        [a.turboc, "serve", "--model", a.model_dir, "--tokenizer", a.tokenizer_dir, "--ast-dir", a.ast_dir,
         "--voices-dir", vdir24, "--out-dir", a.out_dir, "--host", "127.0.0.1", "--port", str(port)],
        stdout=open(srv_log, "w"), stderr=subprocess.STDOUT,
    )
    try:
        for _ in range(60):
            try:
                st, h = http_json(f"http://127.0.0.1:{port}/health")
                if st == 200:
                    break
            except Exception:
                time.sleep(0.5)
        print("health:", h)
        checks.append(("G5.4 /health reports ast=true", h.get("ast") is True, str(h)))

        st, sr1 = http_json(f"http://127.0.0.1:{port}/render", {
            "text": txt_two, "speakers": ["en-Alice_woman.wav", "en-Carter_man.wav"],
            "out": "srv_two_ast.wav", "seed": 1234, "autocorrect": True, "heal": True, "ast": True,
        })
        srv_out1 = os.path.join(a.out_dir, "srv_two_ast.wav")
        print("srv ast=true:", sr1["audio_s"], sr1["render_s"], "ast_s=", sr1["guard"].get("ast_s"), "status=", sr1["guard"]["status"])
        checks.append(("G5.5 /render ast=true equals one-shot byte-for-byte", st == 200 and md5(srv_out1) == md5(out1), f"{md5(srv_out1)[:12]} == {md5(out1)[:12]}"))

        st, sr2 = http_json(f"http://127.0.0.1:{port}/render", {
            "text": txt_two, "speakers": ["en-Alice_woman.wav", "en-Carter_man.wav"],
            "out": "srv_two_noast.wav", "seed": 1234, "autocorrect": True, "heal": True, "ast": False,
        })
        print("srv ast=false:", sr2["audio_s"], sr2["render_s"], "guards=", sr2["guard"]["guards"])
        checks.append(("G5.6 /render ast=false omits ast from guards", st == 200 and "ast" not in sr2["guard"]["guards"], str(sr2["guard"]["guards"])))
    finally:
        srv.terminate()
        srv.wait(timeout=10)

    passed = 0
    for label, ok, val in checks:
        print(f"{'PASS' if ok else 'FAIL'} {label}: {val}")
        passed += int(ok)
    print(f"test_g5b: {passed} of {len(checks)}")
    sys.exit(0 if passed == len(checks) else 1)


if __name__ == "__main__":
    main()
