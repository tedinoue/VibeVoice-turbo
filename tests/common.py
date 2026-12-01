"""Shared pieces of the parity and speed tests: command-line arguments, the default test texts, and the jobs-file format.

Test texts:
  SHORT and MED are from Charles Dickens, "A Christmas Carol" (1843), Stave One, a public-domain work (text checked
  against the Project Gutenberg edition, eBook #46). Passages were picked with no colon inside a line: VibeVoice reads
  "Word:" inside a line as a speaker label.
  DIALOG was written for this repository and is released with it under the MIT licence.
Override any of them with --short / --med / --dialog (each takes the full script text, "Speaker N: ..." lines).

Voices: --voices VOICE1.wav VOICE2.wav, two reference clips of your own, or upstream's demo voices
(for example VibeVoice/demo/voices/en-Carter_man.wav and en-Frank_man.wav). No voice files ship with this repo.

Jobs file (ab_test.py, test_kv.py): a JSON list of {"name": str (optional), "text": "Speaker 1: ...\\nSpeaker 2: ...",
"voices": [wav for Speaker 1, wav for Speaker 2, ...]}; all jobs render in ONE generate call (batch = number of jobs).
tests/sample_jobs.json is an example.
"""
import argparse, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

SHORT = ("Speaker 1: External heat and cold had little influence on Scrooge. "
         "No warmth could warm, no wintry weather chill him.")
MED = ("Speaker 1: Oh! But he was a tight-fisted hand at the grind-stone, Scrooge! a squeezing, wrenching, grasping, scraping, "
       "clutching, covetous, old sinner! Hard and sharp as flint, from which no steel had ever struck out generous fire; "
       "secret, and self-contained, and solitary as an oyster. The cold within him froze his old features, nipped his pointed "
       "nose, shrivelled his cheek, stiffened his gait; made his eyes red, his thin lips blue; and spoke out shrewdly in his "
       "grating voice.")
DIALOG = ("Speaker 1: Did you remember to bring the lantern? The path gets dark under the trees.\n"
          "Speaker 2: It's in the side pocket of my pack. Are we lost already?\n"
          "Speaker 1: Not lost. I just can't see the trail markers in this fog.\n"
          "Speaker 2: Then we wait here until it lifts. There's no hurry.")


def parse_args(desc, jobs=False, voices=2, extra=None):
    """extra: optional function(ap) that adds a test's own arguments."""
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("out", help="output directory (result.json and wavs are written here)")
    ap.add_argument("--model", default=os.environ.get("VV_MODEL", "vibevoice/VibeVoice-7B"),
                    help="Hugging Face id or local path of the VibeVoice weights (default: $VV_MODEL or vibevoice/VibeVoice-7B)")
    if voices == 2:
        ap.add_argument("--voices", nargs=2, required=True, metavar=("VOICE1_WAV", "VOICE2_WAV"),
                        help="two reference voice wavs (Speaker 1, Speaker 2)")
    elif voices == "+":
        ap.add_argument("--voices", nargs="+", required=True, metavar="VOICE_WAV", help="one or more reference voice wavs")
    elif voices == 1:
        ap.add_argument("--voice", required=True, help="one reference voice wav")
    ap.add_argument("--short", default=SHORT, help="short single-speaker script")
    ap.add_argument("--med", default=MED, help="medium single-speaker script")
    ap.add_argument("--dialog", default=DIALOG, help="two-speaker script")
    ap.add_argument("--tail-hold", action="store_true",
                    help="leave vv_fast's tail hold on (default off here: it adds frames upstream does not render, so parity "
                         "and like-for-like speed comparisons with upstream run with it off)")
    if jobs:
        ap.add_argument("--jobs", required=True, help="jobs JSON file (format: tests/common.py docstring)")
    if extra is not None:
        extra(ap)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    return a


def load_jobs(path):
    """-> list of (name, text, voices, n_turns)"""
    out = []
    for i, j in enumerate(json.load(open(path))):
        text = j["text"].strip()
        out.append((j.get("name") or f"job{i + 1:02d}", text, list(j["voices"]),
                    sum(1 for l in text.splitlines() if l.strip())))
    return out
