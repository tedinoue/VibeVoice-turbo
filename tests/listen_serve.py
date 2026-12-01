#!/usr/bin/env python
"""listen_serve.py: whole takes for a listening check, rendered through a running examples/serve.py exactly as production does (guards live,
heal on, the server's settings), one job per line. Run it once per arm against a server started with --weights best (arm "best") and once
with --weights standard (arm "standard"); the same seed per pair, a different seed for each pair (101, 102, ...). Files: NN_<name>_<arm>.wav in the
server's --out-dir (they sort in pairs); <arm>.json beside them holds each job's result: render and audio seconds, the guard's status,
rollbacks, issues left, heal seconds and the opening checks. The six lines: narration and one dialogue line for Carter, narration and one
dialogue line for Alice, a second Carter narration, one two-voice dialogue; lines from the S0 texts file and tests/common.py (DIALOG).
Run:  python tests/listen_serve.py ARM OUTJSON --texts TEXTS.json [--url http://127.0.0.1:8391] [--seed0 101] [--only 01_carter_narration]
"""
import argparse, json, os, sys, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("arm"); ap.add_argument("outjson"); ap.add_argument("--texts", required=True); ap.add_argument("--url", default="http://127.0.0.1:8391")
ap.add_argument("--seed0", type=int, default=101); ap.add_argument("--only", default=None)
a = ap.parse_args()
PS = {p["name"]: p for p in json.load(open(a.texts))["passages"]}
line = lambda name, i: PS[name]["text"].splitlines()[i].strip()
CARTER, ALICE = "en-Carter_man.wav", "en-Alice_woman.wav"; DL = common.DIALOG.splitlines()
TAKES = [("01_carter_narration", [CARTER], line("p1_lighthouse", 0)),
         ("02_carter_dialogue", [CARTER], DL[0]),
         ("03_alice_narration", [ALICE], line("p2_bakery", 0)),
         ("04_alice_dialogue", [ALICE], "Speaker 1: " + DL[1].split(":", 1)[1].strip() + " " + DL[3].split(":", 1)[1].strip()),
         ("05_carter_narration_2", [CARTER], line("p1_lighthouse", 2)),
         ("06_two_voices_dialogue", [CARTER, ALICE], common.DIALOG)]
M = {"arm": a.arm, "url": a.url, "takes": []}
for i, (name, voices, text) in enumerate(TAKES):
    if a.only and a.only not in name: continue
    job = {"text": text, "speakers": voices, "out": f"{name}_{a.arm}.wav", "seed": a.seed0 + i}
    t = time.time(); req = urllib.request.Request(a.url + "/render", json.dumps(job).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=1800)); g = r.get("guard") or {}
    M["takes"].append({"file": job["out"], "seed": job["seed"], "voices": voices, "text": text, "audio_s": r["audio_s"], "render_s": r["render_s"], "wall_s": round(time.time() - t, 1),
                       "status": g.get("status"), "rollbacks": g.get("rollbacks"), "redone_s": g.get("redone_s"), "issues_left": g.get("issues"), "heal_s": g.get("heal_s"),
                       "gave_up": g.get("gave_up"), "lead": (g.get("lead") or {}).get("fires"), "floor": (g.get("floor") or {}).get("fires"), "music_tries": g.get("music_tries"),
                       "capped": r.get("capped"), "tail": r.get("tail")})
    print(json.dumps(M["takes"][-1]), flush=True); json.dump(M, open(a.outjson, "w"), indent=1)
print("DONE")
