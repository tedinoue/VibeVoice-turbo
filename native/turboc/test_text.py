#!/usr/bin/env python
"""test_text.py: chunk T2, the C++ text side (text_cli) against the Python processor's tokenizer and prompt layout.
  E  encode   every line of every corpus file, and a list of edge cases: the token ids must be equal. Lines the C++
              side refuses as possibly not NFC are counted apart (and must really differ from their NFC form, or hold
              a combining character).
  P  prompt   whole scripts ("Speaker N: text" lines; S1:-style lines are rewritten) with 1-4 voice clips of given
              lengths: input ids and the speech mask must equal VibeVoiceProcessor._process_single's.
Run:  python test_text.py TOKENIZER_DIR MODEL_ID FILE [FILE ...]    (no GPU; prints counts, never the text of FILEs)"""
import json, os, re, subprocess, sys, unicodedata
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); TOKDIR, MODEL, FILES = sys.argv[1], sys.argv[2], sys.argv[3:]
from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor
proc = VibeVoiceProcessor.from_pretrained(MODEL); tok = proc.tokenizer
print("reference tokenizer:", type(tok).__name__, flush=True)
EDGE = ["", " ", "  ", "   three spaces", "tab\tand  two", "line\nbreak", "crlf\r\nnext", "\n\n", " \n ", "trailing space ", "trailing newline\n", "a  \n  b", "x \t\n", "\t", " \t ",
        "I'm, you're, he's, we've, they'll, I'd, don't, DON'T, He'S, 'tis, rock'n'roll, 'RE, 'Ve", "it's 'em and o'clock; the dogs' bowls", "1234567890 3.14 1,000 2nd 4x4 a1b2", "...", "?!?!", "--", "wait... what?!",
        "(parenthetical) [bracket] {brace} <angle>", "e-mail co-operate re-enter", "$5.00 50% #1 @home a&b a+b=c x*y", "\u201cCurly quotes\u201d and \u2018single\u2019 and it\u2019s", "em\u2014dash en\u2013dash ellipsis\u2026",
        "caf\u00e9 na\u00efve fa\u00e7ade \u00fcber stra\u00dfe", "\u00bd \u00b2 \u2460 \u0663", "\u4f60\u597d\uff0c\u4e16\u754c\u3002", "\u041f\u0440\u0438\u0432\u0435\u0442, \u043c\u0438\u0440!", "\u3053\u3093\u306b\u3061\u306f", "\ud55c\uad6d\uc5b4", "emoji \U0001F600 here", "nbsp\u00a0here", "zero\u200bwidth",
        " Speaker 0: Hello there.\n", " Text input:\n", " Speech output:\n", "A.I. U.S.A. Dr. Mr. e.g. i.e.", "UPPER lower MiXeD", "under_score snake_case __init__", "http://example.com/a?b=c&d=e", "back\\slash and \"double\" quotes",
        "multiple   spaces    here", " leading space", "word,word;word:word", "a\u0301 decomposed", "\u1100\u1161 jamo", "end.", "<|vision_start|> written out <|endoftext|>", "'", "''", "'s", " 's", "x'S", "12'34", "\u00a0", "a\u00a0\nb"]
def cpp_encode(texts):
    r = subprocess.run([os.path.join(HERE, "text_cli"), TOKDIR, "encode"], input="\n".join(json.dumps(t) for t in texts) + "\n", capture_output=True, text=True, check=True)
    out = r.stdout.split("\n")[:len(texts)]
    return [None if l.startswith("ERROR") else [int(x) for x in l.split()] for l in out]
checks = {}
def check(k, ok, d=""): checks[k] = bool(ok); print(f"{'PASS' if ok else 'FAIL'} {k}: {d}", flush=True)
# ---- E
sets = [("edge cases", EDGE, True)]
for f in FILES:
    lines = open(f, encoding="utf-8").read().split("\n"); sets.append((os.path.basename(f), [l for l in lines if l.strip()] + ["\n".join(lines)], False))
tot = bad = refused = wrong_refusal = ntok = 0
for name, texts, show in sets:
    got = cpp_encode(texts); nb = nr = 0
    for t, g in zip(texts, got):
        ref = tok.encode(t, add_special_tokens=False); tot += 1; ntok += len(ref)
        if g is None:
            nr += 1; refused += 1
            if unicodedata.normalize("NFC", t) == t and not any(unicodedata.combining(c) for c in t) and "\u1161" not in t: wrong_refusal += 1; print("  refused though NFC:", repr(t) if show else f"(a line of {name})")
            continue
        if g != ref:
            nb += 1; bad += 1
            if show: print("  MISMATCH", repr(t), "\n    python", ref, "\n    c++   ", g)
            else:
                i = next((k for k, (a, b) in enumerate(zip(g, ref)) if a != b), min(len(g), len(ref))); print(f"  MISMATCH in {name}: {len(ref)} vs {len(g)} tokens, first difference at token {i}: python {ref[i:i+3]} c++ {g[i:i+3]} = {[tok.decode([x]) for x in ref[i:i+3]] if show else 'hidden'}")
    if nb or nr: print(f"  {name}: {len(texts)} texts, {nb} mismatched, {nr} refused", flush=True)
check("E token ids equal", bad == 0, f"{tot} texts ({ntok} tokens) from {len(sets)} sets: {bad} mismatched, {refused} refused as possibly not NFC")
check("E refusals are justified", wrong_refusal == 0, f"{wrong_refusal} texts refused that are in NFC with no combining character")
# ---- P
rng = np.random.default_rng(0); np_ = pb = 0
def scripts():
    for f in FILES:
        s = open(f, encoding="utf-8").read(); s = re.sub(r"(?m)^S(\d+):", r"Speaker \1:", s)
        if re.search(r"(?mi)^\s*Speaker\s+\d+\s*:", s): yield os.path.basename(f), s
    yield "inline", "Speaker 1: Hello there, how are you?\nSpeaker 2: I'm fine.\n\nspeaker 1 :   Good  \nnot a line\nSpeaker 2: Bye."
    yield "zero-based", "Speaker 0: Zero based.\nSpeaker 1: One."
    yield "one speaker", "Speaker 3: Only me, numbered three."
for name, s in scripts():
    for nv in (0, 1, 2, 4):
        frames = [int(rng.integers(5, 400)) for _ in range(nv)]
        voices = [(0.1 * rng.standard_normal(f * 3200 - int(rng.integers(0, 3199)))).astype(np.float32) for f in frames]
        try: ref = proc._process_single(s, voice_samples=voices or None)
        except Exception as e: print("  python refused", name, type(e).__name__); continue
        nspk = len(ref["all_speakers"]); used = frames[:nspk]
        try:
            r = subprocess.run([os.path.join(HERE, "text_cli"), TOKDIR, "prompt", ",".join(map(str, frames))], input=s, capture_output=True, text=True, check=True).stdout.split("\n")
            ids = [int(x) for x in r[0].split()]; mask = [c == "1" for c in r[1]]
        except subprocess.CalledProcessError as e:
            ids = mask = None; print(f"  c++ refused {name} with {nv} voices:", e.stderr.strip()[:120])
        np_ += 1
        if ids != ref["input_ids"] or mask != list(ref["speech_input_mask"]):
            pb += 1; print(f"  PROMPT MISMATCH {name} voices {nv}: ids {len(ref['input_ids'])} vs {None if ids is None else len(ids)}, mask true {sum(ref['speech_input_mask'])} vs {None if mask is None else sum(mask)}")
check("P prompt ids and speech mask equal", pb == 0 and np_ > 0, f"{np_} script and voice-count combinations, {pb} mismatched")
bad_ = [k for k, v in checks.items() if not v]; print(f"{len(checks) - len(bad_)} PASS, {len(bad_)} FAIL of {len(checks)}"); sys.exit(1 if bad_ else 0)
