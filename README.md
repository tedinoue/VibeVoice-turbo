# VibeVoice-turbo

Speedups and a live glitch guard for [VibeVoice](https://github.com/vibevoice-community/VibeVoice) text-to-speech,
applied to a loaded model **in place**. Upstream's source is not modified on disk: each change is a small,
separately installable patch with a documented parity level and a measured gain.

- **Where the original VibeVoice started.** The original, unmodified VibeVoice-7B, measured by us on the test machine
  before any change here, needed **1.74 to 1.98 seconds to render one second of audio** when rendering one passage at
  a time (batch 1: 1.883 for narration and 1.983 for dialogue at 10 diffusion steps, 1.738 and 1.809 at 7 steps). Sent
  four long segments in one call (batch 4, 7 steps), it needed 0.624 seconds per second of audio, because the four
  share the wall time. These are rough starting figures, from different passages and runs, not one controlled
  benchmark.
- **Five speedups.** On those four long multi-speaker segments at batch 4 (VibeVoice-7B, 7 diffusion steps, one GPU;
  full setup under [Results at a glance](#results-at-a-glance)), render time went from **0.624 seconds per second of
  audio (original VibeVoice) to 0.332 (all five)**, roughly 1.9x the throughput. At batch 1 and 7 steps, the first
  three alone took narration from 1.738 to 1.036. The batch 4 figures come from separate runs; the table
  below gives each stage's saving against a baseline measured in the same run. Speedups 1, 3, 4 and 5 change the
  audio at most at rounding level. The voice cache deliberately changes multi-voice conditioning, and the tail hold
  that comes with the merged pass renders extra frames at some take ends (both explained below).
- **A live rollback guard.** It listens to the audio while VibeVoice generates it. When it hears a known failure
  (music, stings, tones, hum, static, clicks, dropouts, dead air, a cut-off word, a take that never starts speaking), it
  rewinds the generation a few seconds and re-renders only that stretch with a new seed. Afterwards it reports
  anything it could not fix, with time codes.
- **8-bit weights where the GPU allows.** One load-time setting (`auto` by default) runs the decoder's linears as 8-bit
  FP8 behind a Triton kernel on GPUs of compute capability 8.9 or newer. On VibeVoice-7B the step time fell 35.6% at
  batch 1 and 26.5% at batch 8, and GPU memory at load went from 17.40 to 10.78 GiB. Older GPUs get bf16 by
  themselves ([Weight modes](#weight-modes-standard-and-best)).
- **VibeVoice-7B and VibeVoice-1.5B, two machines.** The same code runs on both models. The measurements are from an NVIDIA
  GB10 (7B and 1.5B) and a 6 GB RTX 3060 Laptop (1.5B): see [By machine and model](#by-machine-and-model) and
  [Release checks](#release-checks).

This repository is heavily documented on purpose. Take whichever parts you want: each section says what a change
removes, how it works, what it does to the output, what it bought on the test machine, and how to install it alone.

> Not affiliated with Microsoft or the VibeVoice authors. VibeVoice is MIT-licensed; see [NOTICE](NOTICE) for exactly
> which parts of this repository adapt upstream VibeVoice and Hugging Face transformers code.

---

## Contents

1. [Tested on](#tested-on)
2. [Install](#install)
3. [Quick start](#quick-start)
4. [Results at a glance](#results-at-a-glance)
5. [The five speedups](#the-five-speedups), one by one
6. [Behaviour bundled with the merged pass](#behaviour-bundled-with-the-merged-pass): tail hold, per-row seeds, fewer host syncs
7. [The rollback guard](#the-rollback-guard): what each guard detects, its thresholds, and why
8. [Example server](#example-server) and its decoding defaults
9. [Tests](#tests)
10. [Experimental: FP8 decoder weights](#experimental-fp8-decoder-weights)
11. [Weight modes: standard and best](#weight-modes-standard-and-best): 8-bit FP8 or bf16, one load-time setting, chosen automatically by default
12. [Measurement notes](#measurement-notes)
13. [Ideas not yet done](#ideas-not-yet-done)
14. [Licence](#licence)

---

## Tested on

| | |
|---|---|
| GPU | an NVIDIA GB10-class GPU (Blackwell generation, CPU and GPU share one unified memory; aarch64 host) |
| CUDA / PyTorch | PyTorch 2.11.0, CUDA 13.0 wheel (`cu130`) |
| transformers | **4.51.3** (pinned: the speedups mirror code paths of this version) |
| accelerate | 1.6.0 |
| VibeVoice source | `vibevoice-community/VibeVoice` at commit `952326d` |
| Weights | `vibevoice/VibeVoice-7B` on the Hugging Face Hub (revision `505114a`), a re-upload of the 7B ("Large") model |
| Precision / attention | bf16, `attn_implementation="sdpa"` (no flash-attn) |

The 7B's bf16 weights are about 18 GB on disk. Unless a figure says otherwise, the speed figures below are from the 7B
on this machine. On a discrete GPU with a different memory system the balance between weight reads, KV handling and
Python overhead will differ, so measure on your own hardware (see [Tests](#tests)).

A second machine ran VibeVoice-1.5B:

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 3060 Laptop, 6 GB, compute capability 8.6 (Linux under WSL2) |
| PyTorch / Triton | PyTorch 2.11.0, CUDA 12.6 wheel (`cu126`); Triton 3.6.0 |
| Weights | `microsoft/VibeVoice-1.5B`, bf16 (this GPU cannot run the 8-bit mode, so `auto` picks `best`) |

VibeVoice-1.5B runs the same code paths as the 7B. It was tested on both machines: the guard tests (tail hold, per-voice
floor, lead-in limit), the parity test and the served renders on the laptop, and the tail hold in both weight modes on
the GB10. [By machine and model](#by-machine-and-model) has the figures and [Release checks](#release-checks) the test
results.

**Version coupling.** `merged_pass` and the rollback guard patch upstream's `generate()` by anchored text edits:
each edit must find its anchor exactly once in the installed upstream source. If upstream changes that method, they
raise `upstream generate() changed; anchor found Nx` at install time instead of guessing. Re-derive the edits
against the new source, or pin the commit above.

## Install

```bash
# 1. PyTorch for your platform (tested with torch 2.11.0, cu130), then upstream VibeVoice at the tested commit:
git clone https://github.com/vibevoice-community/VibeVoice
cd VibeVoice && git checkout 952326d && pip install -e . --no-deps && cd ..
pip install "transformers==4.51.3" "accelerate==1.6.0" diffusers tqdm numpy scipy librosa ml-collections absl-py av soundfile

# 2. This repository (no packaging needed: put it on the path)
git clone https://github.com/tedinoue/VibeVoice-turbo.git vibevoice-turbo
export PYTHONPATH="$PWD/vibevoice-turbo:$PYTHONPATH"
```

`--no-deps` keeps pip from replacing your PyTorch build. What each part needs beyond upstream VibeVoice:

| part | extra dependencies |
|---|---|
| `vv_fast` (four of the speedups) | none |
| `vv_voicecache` (voice cache) | `huggingface_hub`, `safetensors` (installed with transformers) |
| `vv_rollback` (guard) | `numpy`, `scipy`; `soundfile` for `scan()` and for saving rejected attempts; the optional AST music guard downloads `MIT/ast-finetuned-audioset-10-10-0.4593` from the Hub on first use |
| `vv_fast.weights` mode `standard` (chosen by the default `auto` where the GPU allows) | `triton` (ships with PyTorch on Linux) and a GPU of compute capability 8.9 or newer; `--weights best` runs without either |
| `experimental/vv_fp8.py` | a GPU with FP8 matmul support (`torch._scaled_mm`, compute capability 8.9 or newer) |

**Voices.** No voice files ship with this repository. Use reference clips of your own (and of people who agreed to
it), or upstream's demo voices in `VibeVoice/demo/voices/` (for example `en-Alice_woman.wav`, `en-Carter_man.wav`,
`en-Frank_man.wav`).

## Quick start

```python
import torch
from vibevoice.modular.modeling_vibevoice_inference import VibeVoiceForConditionalGenerationInference
from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor
from vibevoice_turbo import vv_fast, vv_voicecache

MODEL = "vibevoice/VibeVoice-7B"
proc = VibeVoiceProcessor.from_pretrained(MODEL)
model = VibeVoiceForConditionalGenerationInference.from_pretrained(
    MODEL, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
model.eval(); model.set_ddpm_inference_steps(num_steps=7)

# all five speedups (each line can be left out on its own; see below)
vv_fast.few_row_head(model, proc.tokenizer)       # 1. score only the tokens generate() can choose
vv_voicecache.install(model)                      # 2. voice cache (run the converter first, see below)
vv_fast.gqa_attention(True)                       # 4. GQA-folded decode attention (process-wide)
vv_fast.merged_pass(model, slab=True)             # 3. merged CFG pass + 5. preallocated KV slab

inputs = proc(text=["Speaker 1: Hello there.\nSpeaker 2: Hi."],
              voice_samples=[["VibeVoice/demo/voices/en-Carter_man.wav", "VibeVoice/demo/voices/en-Alice_woman.wav"]],
              padding=True, return_tensors="pt", return_attention_mask=True)
inputs = {k: (v.to("cuda") if torch.is_tensor(v) else v) for k, v in inputs.items()}
out = model.generate(**inputs, max_new_tokens=None, cfg_scale=1.3, tokenizer=proc.tokenizer,
                     generation_config={"do_sample": True, "temperature": 0.8, "top_p": 0.95},
                     verbose=False, is_prefill=True)
proc.save_audio(out.speech_outputs[0], output_path="out.wav")
```

Voice-cache converter (once per session, and again whenever a reference voice changes):

```bash
python -m vibevoice_turbo.vv_voicecache build path/to/voice.wav path/to/voice_dir ...
```

A file argument is one reference wav, with any name. A directory argument is read as a directory of reference wavs in
this package's own layout: one folder per voice, holding that voice's clip as `ref.wav`, found at any depth (for example
`voices/alice/ref.wav`, `voices/narrators/bob/ref.wav`). Other wavs in a directory are ignored; pass them as file
arguments. With no argument the converter reads `$VV_VOICE_DIR`, else the current directory. The cache lives in
`$VV_VOICECACHE` (default `~/.cache/vibevoice_turbo/voicecache`). The converter loads only the acoustic tokenizer of
`$VV_MODEL` (default `vibevoice/VibeVoice-7B`) from the local Hugging Face cache (`local_files_only=True`), so load the
model once first. A voice that was never converted still works: it is encoded live, saved, and logged as `MISS`.

For a complete serving loop with the guard, per-row seeds and batching, see [`examples/serve.py`](examples/serve.py).

---

## Results at a glance

**"Original VibeVoice" and "upstream" in this file mean the unmodified implementation this work started from:**
`vibevoice-community/VibeVoice` at commit `952326d`, with none of this repository's changes, measured by us on the
same machine as the figure it is compared with. Every baseline figure in the tables below is that implementation's.

**Setup for the headline:** VibeVoice-7B on the machine above; four long multi-speaker narration segments (307–498
words each, 3–4 voices each; the text is private and not distributed) rendered in one call (batch 4), 7 diffusion
steps, seed 1234, greedy decoding, cfg 1.3, an idle GPU, no profiler running, the same voices on both sides of each
comparison. Upstream rendered 717.4 s of audio for the four. Whether the tail hold was on in these runs is not
recorded. The figures come from two runs, and each saving is against a baseline from its own run:

| run | configuration | render s per audio s | baseline (same run) | saving |
|---|---|---|---|---|
| 1 | original VibeVoice (unmodified upstream) | 0.624 | — | — |
| 1 | 1 few-row head + 2 voice cache + 3 merged pass | 0.422 | original, 0.624 | −32% |
| 2 | 1–3 (re-measured) | 0.442 | — | — |
| 2 | 1–3 + 4 GQA-folded attention | 0.343 | 1–3, 0.442 | −22.4% |
| 2 | 1–3 + 4 + 5 preallocated KV slab | **0.332** | 1–3, 0.442 | −24.9% (−3% against 1–4) |

The same configuration (1–3) came out at 0.422 and 0.442 in the two runs, so read the run-to-run spread as about ±5%,
and read the end-to-end 0.624 → 0.332 (about 47% less time) as a comparison across runs. To get comparable numbers on
your hardware, run `tests/ab_test.py` (upstream vs 1–3) and `tests/test_kv.py` (1–3, +4, +4+5) on a jobs file of long
segments of your own: the shipped `tests/sample_jobs.json` is short, and the KV speedups grow with segment length.

**Short passages** (VibeVoice-7B, about 25 s of audio each, 7 steps; the kind of run `tests/test_merged2.py` part B
makes), speedups 1–3 together, render s per audio s:

| case | original VibeVoice | with 1–3 | saving |
|---|---|---|---|
| narration, batch 1 | 1.738 | 1.036 | 40.4% |
| dialogue, batch 1 | 1.809 | 1.071 | 40.8% |
| mixed batch of 4 | 0.595 | 0.372 | 37.5% |

Long segments gained less from 1–3 (32%) than short passages did. Their working-memory (KV cache) cost grows with
length, and that is what 4 and 5 then removed.

**Memory.** In the headline setup, peak GPU memory reserved at batch 4 was **27.8 GB** for upstream and for 1–3, and
**19.3–20.0 GB** with speedup 4 (with and without 5): the attention copies that speedup 4 removes were taking space as
well as time. Over 20 consecutive render calls in one long-running process on the same machine, reserved memory
stayed at 17.9–19.9 GB, so the voice cache does not grow memory.

### By machine and model

Which weights `auto` picks, the GPU memory allocated after load, and what was measured. The machines are the two under
[Tested on](#tested-on). Memory is at load: a render needs more, and the amount grows with the batch and the length
of the segment.

| machine | model | weights | GPU memory at load | measured |
|---|---|---|---|---|
| GB10 | VibeVoice-7B | `standard` (picked by `auto`) | 10.78 GiB | 81.3 ms per step at batch 1, 112.9 at batch 8 |
| GB10 | VibeVoice-7B | `best` (`--weights best`) | 17.40 GiB | 126.3 ms per step at batch 1, 153.6 at batch 8 |
| GB10 | VibeVoice-1.5B | `standard` (picked by `auto`) | 3.73 GiB | not timed (the GPU was shared during these renders) |
| RTX 3060 Laptop | VibeVoice-1.5B | `best` (picked by `auto`) | 5.04 GiB | 124.5 to 126.4 ms per step at batch 1; 0.944 to 0.958 render s per audio s |

The 7B step times are with heal off, the two modes interleaved in one process (`tests/bench_interleave.py`). The laptop
row is four renders of one 77 to 79 s passage with the guard on and no rollbacks (`tests/bench_bundle.py`). So the
1.5B fits a 6 GB card in bf16 and renders at about real time there.

**Original VibeVoice against speedups 1–3 on the laptop** (VibeVoice-1.5B, bf16, 7 steps, `tests/test_merged2.py` part B, render s
per audio s):

| case | original VibeVoice | with 1–3 | saving |
|---|---|---|---|
| medium passage, batch 1 | 1.266 | 0.958 | 24.3% |
| dialogue, batch 1 | 1.368 | 1.032 | 24.6% |
| mixed, batch 4 | 0.919 | 0.559 | 39.2% |

**With the guard and heal on, through the example server** (one run each; a guarded figure includes every rollback and
every row that heal renders again):

- GB10, VibeVoice-7B, `standard`: a book chapter of 8 segments (11 to 765 words each, 1 to 4 voices; the text is
  private) sent as one batch of 8 rendered 1252.8 s of audio in 370.8 s, 0.296 render s per audio s. The guard rolled
  back 11 times, heal rendered three rows again alone, and every row ended clean.
- RTX 3060 Laptop, VibeVoice-1.5B, `best`: six single takes (4.3 to 27.5 s of audio each) took 96.6 s to render 96.3 s
  of audio, with 11 rollbacks, all six clean.

### Where the time was going (the profile that drove the work)

Upstream VibeVoice-7B unless noted. `tests/prof_vv.py` reproduces the first and third points on your hardware:

- The GPU was busy about 90% of the time, and **matrix multiplies were 94% of that** (batch 1, short passage). The
  model was limited by *reading its own weights*, not by Python.
- Rendering four passages at once took about the same wall time as rendering one, so the waste was in reading the
  weights more often than needed.
- **Memory allocations were not the problem.** A 30-second render made about 1.2 million tensor allocations and
  frees, but only 18 reached the GPU driver; no retries, 17 MB fragmentation. PyTorch's caching allocator absorbs them.
- Late in a long segment a second cost appeared: **about 43% of GPU time went to handling the KV cache**
  (`copy_` 20.7% + attention 18.4% + `cat` 4.0%), not the weights. (Headline setup with speedups 1–3 installed, a
  profiled 40-step window late in a segment; `prof_vv.py` profiles only a short passage, so it will not show this.)

A rewrite in a compiled language would not have reduced the weight reads, which were the bottleneck. All five fixes
are design fixes in Python.

---

## The five speedups

Parity levels used below, all checked in PyTorch's deterministic mode (where the same input repeats bit for bit):
**bit-identical** (every output sample equal), **rounding only** (differences at bf16 rounding level, from a different
kernel shape or batched GEMM), and **intended change** (documented below).

| # | change | install | removes | parity | measured |
|---|---|---|---|---|---|
| 1 | few-row LM head | `vv_fast.few_row_head(model, tok)` | scoring all ~152k vocabulary rows when only 4–5 tokens can be chosen | bit-identical | ~5% (`test_chunks.py`, one voice, 10 steps) |
| 2 | voice cache | `vv_voicecache.install(model)` + converter | re-encoding every voice prompt on every request | bit-identical to encoding each voice alone (intended change for multi-voice requests) | ~1% or less; no ~0.5 GB spike per voice |
| 3 | merged CFG pass | `vv_fast.merged_pass(model)` | the second full read of the 7B's weights per step | bookkeeping bit-identical; rounding only | 23–34% (`test_merged.py`, batch 1–2, 10 steps) |
| 4 | GQA-folded attention | `vv_fast.gqa_attention(True)` | a 7x copy of K/V per layer per step | rounding only (bit-identical in the mixed batch) | 22.4% (headline setup, run 2) |
| 5 | preallocated KV | `vv_fast.merged_pass(model, slab=True)` | `torch.cat` of the whole KV cache per layer per step | bit-identical | a further ~3% (headline setup, run 2) |

Recommended order (as in `examples/serve.py`): 1, 2, 4, then 3+5 in one call.

### 1. Few-row LM head — `vv_fast.few_row_head(model, tokenizer)`

**What it removes.** At every step the LM head multiplies the hidden state by the whole vocabulary matrix (~152k rows,
a 1.09 GB read per forward), on both the positive and the negative CFG pass. But `generate()` masks every token except
`speech_start`, `speech_end`, `speech_diffusion`, `eos` (and `bos`) before choosing
(`VibeVoiceTokenConstraintProcessor`), and the negative pass never reads its logits at all, only its last hidden
state.

**How.** `FewRowHead` keeps a copy of only those 4–5 rows and returns a full-width logits tensor with `-inf` in every
other column. Every caller sees the same shape and the same choice.

**Parity.** Bit-identical: same hidden states, same choices.
**Measured.** About 5% (the single-voice case of `tests/test_chunks.py`, 10 steps, deterministic mode: 18.49 →
17.49 s).
**Undo.** `vv_fast.restore(model)`.
**Install alone.** Yes. It needs nothing else.

### 2. Voice cache — `vv_voicecache.install(model)` + converter

**What it removes.** Upstream re-encodes every reference voice through the acoustic tokenizer on every request.

**How.** The converter encodes each voice once, **alone, at its exact length**, and stores the tokenizer's mean latent
(`[frames, 64]` bf16, about 29 KB per 30 s of voice). The key is a sha256 of two things: a fingerprint of the
tokenizer's encoder weights, and the voice as the model sees it (dB-normalized, bf16, zero-filled to whole 3200-sample
frames). So a changed voice file gets a new key and a stale entry is never used, and VibeVoice-7B and VibeVoice-1.5B,
whose tokenizer weights differ, keep separate entries in a shared cache directory. Entries written by a version
without the fingerprint are never looked up; their voices are encoded again on first use, and the old files can be
deleted. At render time `install()` replaces the model's `_process_speech_inputs` (audio path) with a
cache lookup. The per-request noise (`mean + std * randn`, `gaussian`, `fix_std` 0.5) is still drawn at render time,
over a mean with upstream's memory layout. `randn_like` follows strides, so the layout matters for parity.

**Parity.** Bit-identical to encoding each voice alone. **Intended change for multi-voice requests:** upstream encodes
all voices of a request in one zero-padded batch, and padding changes the encoding (bf16-level differences on every
frame, the last frame by up to 7.9). So upstream, a voice's conditioning depends on which other voices share its
batch. With the cache each voice has one encoding, the one it gets when rendered alone. Single-voice output is
unchanged.

**Measured.** About 1% or less (a 13 s voice encodes in 0.10 s). It also removes a ~0.5 GB memory spike per voice and
makes each voice's encoding consistent.
**Undo.** `del model._process_speech_inputs`.
**Env.** `VV_VOICECACHE` (cache dir), `VV_MODEL` (model for the converter), `VV_VOICE_DIR` (the converter's directory
when given no argument), `VV_VOICECACHE_LIVE=1` (never use the cache: encode each voice alone, live; this is the parity
reference).
**Caveat.** On a miss the voice is encoded from the padded row, trimming trailing exact zeros. If a voice file itself
ends in digital silence, that silence is trimmed too, so run the converter, which keeps it. A later converter run
rebuilds any entry a miss created.
**Install alone.** Yes.

### 3. Merged CFG pass — `vv_fast.merged_pass(model)`

**What it removes.** Classifier-free guidance runs two full 7B forwards per speech frame, the positive pass and then
the negative pass, and each reads ~14 GB of weights.

**How.** Every decoder layer runs its projections, MLP and norms **once** over `[positive; negative]` stacked on the
batch axis. Attention and the two KV caches stay separate per side, so both caches keep upstream's layout and
upstream's in-place edits to them apply unchanged. The negative pass is only needed on steps where some row chose
a diffusion token, and upstream applies its `speech_start` reset before the negative forward. So the merged step
runs the negative pass **speculatively**, then either:

- **commits** it (some row diffuses: the reset targets the pre-append slot, index −2), or
- **rolls it back** (no row diffuses: `cache.crop()` to the old length, reset at −1 as upstream).

The first negative forward (empty cache) and the prefill step run upstream's way. `generate()` is upstream's own
source, read at run time and patched by anchored text edits (`vv_fast._EDITS`), then compiled.

**Parity.** Checked in two layers. First, with `vv_fast.EXACT_DUAL = True` the merged loop computes the two passes
separately, so only the commit / rollback / reset bookkeeping differs from upstream. The output was **bit-identical
to upstream in all three cases of `tests/test_merged2.py` part A** (medium narration, dialogue, a mixed batch of 3),
which shows the bookkeeping is exact. Second, the real merged pass differs only by
rounding from batching the two passes' matrix math (max 0.25 on hidden values up to 21; `vv_fast.DEBUG_STEPS`
records it per step).

**Measured.** 23–34% at 10 diffusion steps, deterministic mode, the three cases of `tests/test_merged.py` (narration
at batch 1 1.883 → 1.234; dialogue at batch 1 1.983 → 1.52; a batch of 2 1.28 → 0.90 s per audio s). Together with 1–2 at 7 steps: 37.5–40.8% on short passages, 32% on long segments (tables above).
**Undo.** `vv_fast.unmerge(model)`.
**Install alone.** Yes. It also carries the behaviour described in
[Behaviour bundled with the merged pass](#behaviour-bundled-with-the-merged-pass); read that first.

### 4. GQA-folded attention — `vv_fast.gqa_attention(True)`

**What it removes.** For Qwen2.5-7B's grouped-query attention (7 query heads per KV head), transformers 4.51's
`sdpa_attention_forward` expands K and V 7x with `repeat_kv` in every layer, every step, then calls `.contiguous()`
on them.

**How.** When decoding one token (query length 1), the 7 query heads that share a KV head are folded into a query
length of 7 on that KV head. It is the same math with no copies. Prefill (query length > 1) and models without
grouped KV keep the original path.

**Parity.** Rounding only, from a different kernel shape (bit-identical in the mixed-batch test).
**Measured.** 22.4% on long segments at batch 4 (headline setup, run 2: 0.442 → 0.343 s per audio s).
**Scope.** Process-wide: it replaces the `"sdpa"` entry of transformers' `ALL_ATTENTION_FUNCTIONS`, so the mask
logic that keys on the name `"sdpa"` is unchanged, but **every model in the process** that uses sdpa takes this
function. Only fold-eligible calls (query length 1, grouped KV) take the new path. Load the model with
`attn_implementation="sdpa"`.
**Undo.** `vv_fast.gqa_attention(False)`.
**Install alone.** Yes. It works with or without the merged pass.

### 5. Preallocated KV slab — `vv_fast.merged_pass(model, slab=True)`

**What it removes.** transformers' `DynamicCache` appends each step with `torch.cat`, re-copying the whole cache for
every layer on every step.

**How.** `SlabCache` (a `DynamicCache` subclass) writes each step into a preallocated buffer (2048 positions to
start, growing by doubling) and exposes views `[:, :, :len]`. Upstream's in-place edits of the negative cache land on
the views and so in the buffer. `crop()` just shortens the views, which the merged pass's rollback and the rollback
guard rely on. It is installed for both the positive and the negative cache.

**Parity.** Bit-identical.
**Measured.** A further ~3% on top of 1–4 (headline setup, run 2: 0.343 → 0.332 s per audio s).
**Install alone.** It needs the merged pass: the slab is created by one of the merged `generate()`'s edits.

---

## Behaviour bundled with the merged pass

`merged_pass()` installs upstream's `generate()` with all of `vv_fast._EDITS`. Besides the merged pass and the slab,
those edits carry the following. Know them before you call the merged pass a drop-in. The underscore names used to
control them here and in the guard section (`_TAIL`, `_ROWGEN`, `_VOICE_ROWS`, `_EDITS`, `vv_rollback._RB`) are
internal names and may change between versions.

### Tail hold (ON by default) — `vv_fast._TAIL = [6, -60.0]`

**Problem.** Some takes stop mid-word. The cause is the model choosing `speech_end` while its last frame is still
loud. The streaming decoder holds nothing back (a streamed decode equals a full decode of the same latents to −61..−69 dB), and appending a silent frame
only adds a cliff.

**Rule.** When a row picks `speech_end` with its last 20 ms over `_TAIL[1]` dB, it gets a `speech_diffusion` frame
instead: at most `_TAIL[0]` in a row and `3 * _TAIL[0]` per call. At `[6, -60]` one run of holds adds at most 0.8 s
(6 frames of 133 ms). The in-a-row count restarts whenever the model does not pick `speech_end`, so a take can run longer
than 0.8 s past its first stop: up to 18 held frames per call, plus any frames the model then chooses itself. In
`tests/test_tail_hold.py` (VibeVoice-1.5B, 20 cases) the longest addition was 0.4 s. `vv_fast._TAIL_LOG` lists the held
`(step, row)` pairs of the last call made with the hold on; a call with the hold off leaves it unchanged, so clear it
yourself (`vv_fast._TAIL_LOG.clear()`) if you read it after such a call.

**Evidence** (measured in development with VibeVoice-7B on private narration; the lines and segments are not
distributed):
- At `[3, -40]`, on 5 lines × 6 seeds, the last 20 ms was over −40 dB in 21 of 30 takes without the hold and 0 of 30
  with it.
- Endings that faded only to −55..−40 dB still sounded cut, so the hold now renders until the tail is almost silent.
  On a sample of 61 segments whose last line ended at −55..−40 dB, the last 20 ms was above −60 dB in 15 of 61 takes
  at `[3, -40]` and 0 of 61 at `[6, -60]`. 29 takes were held, 35 frames in all, and the cap was never reached. One
  listener judged the longer hold perceptibly better.
- 3 held takes show a quiet late rise (−43..−46 dB).

**Turn it off** with `vv_fast._TAIL[0] = 0` (upstream behaviour). The tests in `tests/` that use the merged pass do
this unless you pass `--tail-hold`, because the hold renders frames upstream does not.

### Per-row random streams (off unless you set them) — `vv_fast._ROWGEN`, `vv_fast._VOICE_ROWS`

Upstream draws every random number for the whole batch from the global RNG: the diffusion noise, the token sampling
(one `torch.multinomial` over the batch) and the voice-prompt noise. So a row's take depends on how many rows it shares
a batch with, and on when they finish. With `_ROWGEN[0] = [torch.Generator("cuda") per row]` (seeded from each job's
own seed) and `_VOICE_ROWS[0]` = the batch row of each voice sample, each row draws all three from its own generator.
A job's random draws are then the same at batch 1 or batch 4, so one seed maps to one take. `None` (the default)
leaves upstream's behaviour unchanged. Also in this path: the diffusion solver steps only the N rows it reads, not
2N (upstream draws and steps a second half of noise it never reads).

**Caveat, measured.** In deterministic mode the same job and seed alone vs in a batch still differ: the first frames
by 1–3 LSB (batch-shaped GPU arithmetic), and the takes diverge within about 0.5 s. One row's rollback or heal also
changes the other rows after it, through kernel shapes and the batch-level negative commit/crop. Per-row streams remove
the RNG coupling only. "The same take" has to be measured, not assumed.

### Step-cap flag

Upstream's loop can run out of steps while a row is still speaking, without flagging it. The merged `generate()`
sets `reach_max_step_sample` for every row still unfinished when the loop ends, so the caller can see a take that may
be cut short.

### Fewer host syncs (values unchanged)

- The audio-chunk loop made two GPU→CPU syncs per row per frame (`.item()`, `bool(tensor)`). It now makes one per frame.
- `VibeVoiceTokenizerStreamingCache.get/set` call `sample_indices.tolist()` on a CUDA tensor in every streaming conv
  layer of both tokenizers (~136 device syncs per frame). `merged_pass()` patches the class (process-wide) so that the
  list is computed once per decode/encode call and reused while the same index tensor comes back.

With per-row streams off, the output is bit-identical to the code without these two changes, and about 3% faster on
identical audio. Setup: VibeVoice-7B, four long multi-speaker segments (private text) in one batch-4 call,
deterministic mode; wall time 97.2 → 94.0 s with the guards off, 109.6 → 106.5 s with the guards on (5 rollbacks).

---

## The rollback guard

`vibevoice_turbo/vv_rollback.py`. VibeVoice sometimes produces music, stings after sentences, tones, hum, static,
clicks, dropouts, long blanks or murmur instead of speech. Every 0.133 s frame the model generates is decoded,
re-encoded and fed back as its next input, so **a glitch in its own output makes it continue the pattern**. Remove the
first one and the take usually stays clean. In one development take (72 s, a sting after every sentence, 21 of them),
**one** rollback at the first sting gave a take with none.

The guard does this during generation. It snapshots the decode loop's state every few frames and listens to the
audio as it streams out. When a guard fires, it restores the latest snapshot before the estimated onset, reseeds, and
carries on. That re-renders a few seconds instead of the whole passage. The alternative is re-rendering the whole
passage until it is clean: 1/(1 − p) full renders on average, where p is the share of bad takes, plus the listening
needed to find each glitch.

**About the numbers in this section.** The guard was developed on private long-form narration rendered with
VibeVoice-7B: the counts of takes, the listening labels and the costs below come from that material, which is not
distributed. `tests/test_rollback_guard.py` checks the guard's mechanics on public material, but not these figures, so
they cannot be reproduced from this repository alone. Read them as the reasons behind each threshold, and treat the
thresholds as starting points to refit on your own voices. `vv_rollback.py` is research code: long lines, and
upstream's `generate()` patched as source text and compiled at run time. Read it alongside this section.

### Install and use

```python
from vibevoice_turbo import vv_fast, vv_rollback
vv_fast.merged_pass(model, slab=True)          # required: restoring the KV caches is SlabCache.crop()
vv_rollback.install(model)                      # replaces model.generate; inert while no watcher is set
vv_rollback.Watch.SAVE_EVERY = 2                # snapshot every 2 frames (0.27 s); the class default 8 is 1.07 s

# batch 1
vv_rollback._RB[0] = vv_rollback.Watch(mode="live", seed=1234, back=0.5)
out = model.generate(**inputs, ...)
report = vv_rollback._RB[0].report()
vv_rollback._RB[0] = None

# batch of n
W = vv_rollback.BatchWatch(n, mode="live", seed=1234, back=0.5, heal=False)
vv_rollback._RB[0] = W
out = model.generate(**inputs, ...)
reports = [W.rows[r].report() for r in range(n)]
vv_rollback._RB[0] = None
```

`examples/serve.py` shows the full pattern: guarded and unguarded `generate` side by side, per-row seeds, the heal
continuation, and the report in each result.

**Modes.** `live` (detect and roll back), `dry` (detect and log only), `replay` (a forced rollback at step `force_at`
with the RNG restored, as an identity check: the output must equal the no-rollback output; `tests/test_rollback_guard.py`
runs it at batch 1).
**Guards.** Every guard is its own switch: pass `guards=(...)`. `vv_rollback.DEFAULT_GUARDS` = `floor, gap, lowband,
deadair, music, lead, speech, click, dropout, endcliff`; `ast` is opt-in. `VV_RB_DEBUG=1` logs every pause the `gap`
guard judges.

### What is snapshotted

Everything the decode loop carries: `input_ids`, both `model_kwargs` (attention masks cloned), `negative_input_ids`,
`inputs_embeds`, `finished_tags`, `correct_cnt`, `reach_max_step_sample`, the audio-chunk counts, both tokenizer
streaming caches (dicts of tensors that are replaced, never edited, so a shallow copy is a full snapshot), the tail-hold
counters, the CPU and CUDA RNG states and the per-row generators. The KV caches are not copied: restoring them is
`SlabCache.crop()` to the saved length. At batch > 1, upstream also edits the **negative** KV cache in place, inside the
kept history: it shifts a non-diffusing row while another row diffuses, and pokes one position per row at speech start.
The guard keeps an undo log of those writes (`nlog`) and applies it newest-first before the crop. **Identity check**
(measured in development on private material; `tests/test_rollback_guard.py` repeats it at batch 1): a forced rollback
with the RNG restored was bit-identical to the no-rollback output, at batch 1 and 2 (rolled back to 0.0 s) and on every
row at batch 4.

A **start snapshot** is taken at the top of step 0, before the prefill (the prompt ends in `speech_start`, so step 0
already emits the first chunk). Restoring it re-reads the prompt, so a bad opening can be redrawn from the very first
frame.

### The guards

Levels are dBFS of 24 kHz audio. Clean VibeVoice audio sits around −94..−90 dBFS between sentences, which is what
makes most of these rules possible. Checks run on odd steps every `CHECK_EVERY` (4) frames, so a check never
coincides with an even-step snapshot.

| guard | detects | rule (constants in `Watch`) | why these numbers |
|---|---|---|---|
| `floor` | static or noise that never clears | 5 s windows; a window's floor is its quietest 20 ms frame. Fires when the last floor is > −60, or the last two are both > −70. Onset = the last 20 ms frame under −70 dB (the last clean pause). **Per voice** (on by default): a row whose reference clip has an audible floor of its own gets both limits raised to that floor + 5 dB ([below](#per-voice-floor-limit-on-by-default--vv_rollbackfloor_limitsvoices)). | Clean takes reach about −94 between sentences. The rule agreed with 7 of 7 listening labels. |
| `gap` | stings, gongs, music **in the pauses** | 60 Hz high-pass. A pause is a run under −35 dB lasting ≥ 0.4 s (slivers < 0.1 s apart are joined). Count the frames 0.14–1.2 s into it that are above −70 dB **and** tonal (spectral flatness < 0.02). Fires at ≥ `GAP_HI` 30, or ≥ `GAP_FRAMES` 15 at two pauses in a row. Each pause is judged once, when it closes or reaches 1.2 s. | Stings decay before a 5 s floor window closes. Breath and room noise are spectrally flat; stings are tonal. The high-pass removes an inaudible DC offset that read as "tonal". Fitted on listening labels: one sting take 21/21 pauses, a gong take 20/25, a take judged clean 0/28. Clean pauses between filler words ("um", "er") scored up to 39, which is why `GAP_HI` is 30. **Off by default in `examples/serve.py`**: it reads quiet speech under its −35 dB line as a sting (in one long render every remaining flag was normal speech), and its rollbacks cost a lot of render time. |
| `lowband` | loud low effects and hums that fill a pause | ≥ 0.25 s of 20 ms frames above −45 dB with > 70% of the energy below 80 Hz (85 ms window, DC dropped). | Hums and effects at 40–70 Hz carry 80–100% of their energy under 150 Hz and can be loud enough (−25..−35 dB) to fill a pause, so `gap` never sees them. A voice spreads its energy over its overtones. On 9 ear-labelled takes it found both such sounds that `gap` had missed and fired on none of the 8 clean ones. **Caveat:** deep voices with a median pitch near 90 Hz reach 65–75 Hz. It fired on 1 of 88 first takes; not yet ear-checked for deep voices. |
| `deadair` | a blank that runs on | A blank (frames under −60 dB) reaching `DEAD_CAP` 2.0 s inside a take rolls back to `DEAD_KEEP` 0.8 s into it. | Typical pause lengths in narration are about 0.6 to 1.0 s. On 88 first takes: blanks median 0.58 s, p99 1.70 s, 22 over 2.0 s in 13 takes, longest 11.4 s. One cap for every blank, because the guard cannot see punctuation. Leading silence is left to `lead`. |
| `music` | music or a tone **under the words**, or loud enough to fill a pause | 4096-sample frames every 1024. (1) **Music:** ≥ 6 narrow spectral peaks (6 dB over their neighbours, 300–5000 Hz, over −20 dB) held on one frequency (±1 bin) for 0.6 s. (2) **Pure tone:** one peak over 85% of the 80–8000 Hz energy, harmonics 2–4 at least 25 dB under it, above −45 dBFS, held 0.25 s within 20 Hz. (3) **Quiet chord:** in a run of pause frames (−85 to −38 dBFS), ≥ 3 distinct lines 10 dB over the 17-bin median held 0.6 s. | Speech harmonics glide; music holds still. As an offline check on finished files, rule 1 flagged both takes known by ear to contain music and nothing else in 33 min; rule 2 found three 440 Hz tones known by ear (4 spans in ~4 h). Rule 3 caught a 3–4 note chord at −43..−55 dB that both others missed; on 228 takes it fires in 10 files (the miss plus 9 the other rules flag). Streamed through the guard, the rules flag exactly what they flag on the finished files (one take and nothing else in 18 renders; the same 7 of 33 batch-1 takes). CPU: 32 s for 76 min of audio. |
| `ast` (opt-in) | music by a classifier | `MIT/ast-finetuned-audioset-10-10-0.4593` scores AudioSet's music classes on each row's last 2 s, once per second of new audio; fires at `AST_THR` 0.15. Shares music's retries. | On 148 raw takes with listening notes, at a 0.1 threshold: 16 of 16 takes whose note named music, 18 of 26 noise, 0 of 39 natural with no complaint. The default 0.15 was not separately evaluated. Cost at batch 4, 16 takes: 1.451 → 1.476 s per audio s, about 2%. |
| `lead` | a sound at full level on the first sample; anything before the first word | The first 10 ms frame over `LEAD_F0` −45 dB → retake from the start. Live only, the opening too: the first word is the first 60 ms over −35 dB. Sound over `LEAD_AIR` −50 dB before it, a rise into it longer than `LEAD_RISE` 0.3 s, or under `LEAD_MIN` 80 ms of silence → retake. Own budget: `LEAD_TRIES` 6. **Lead-in limit setting** (`strict` = those fixed levels, a margin in dB for the dead-air rule (default 8), or `off` = no lead-in rule fires at all): [below](#lead-in-limit-setting-strict-a-margin-in-db-default-8-or-off--vv_rollbacklead_limitsvoices-limit). | No voice starts from a non-zero level at sample 0: even s and f come on fast but not instantaneously. Built for a pop at −25 dB, and for a tone with partials over a 60–70 Hz hum that the music guard missed. On 1,002 raw takes the first 10 ms is clean silence in most (633 at −95..−90), a second group sits at −45..−15 (87 takes, 8.7%), and the trough between is −55..−45 (18 takes). Five takes between −31 and −25 dB, checked by ear, all had spurious noises or tones. A false alarm costs under a second. |
| `speech` | a take with no speech in it (murmur) | Over the first 1.0 s, no 20 ms frame reaches −30 dB **and** none falls under −60 dB → restart from the start with a new seed. After `SPEECH_TRIES` 5 restarts the row is **ended** and reported as a hard error (`status: "error"`). | Built for a take that produced 375 s of murmur at −40..−48 dB instead of speech. A clean take is at −95..−90 before its first word; speech onset over −35 dB: median 0.62 s, p99 1.30 s, latest 1.76 s. On 1,714 raw takes it fires on 2 (the murmur and one shout with a full second of noise before it). Three restarts are too few to rule out bad luck; failing five in a row points to a bug, so the error is not re-rolled. |
| `click` | a click or tick in a pause | 60 Hz high-pass, 10 ms frames. A burst of ≤ 100 ms above −48 dB, with ≥ 150 ms under −48 dB on **both** sides, peaking ≥ 20 dB over the median of the quiet around it, and rising from 10% to its peak sample in ≤ 3 ms. | The click this guard was written for rose in 0.8 ms; a short word takes ~10 ms. A /t/ or /k/ burst is followed by its vowel within ~0.1 s, so the 150 ms of trailing quiet keeps consonants out. Offline on 99.5 min of raw takes: 7 reported (23 before the rise test was added). Not yet ear-checked. |
| `dropout` | speech that stops dead mid-word and comes back | 160-sample frames (6.7 ms). A fall from ≥ −40 dB to ≤ −80 dB between two adjacent frames, with sound ≥ −50 dB back within 0.3 s. | Built for a word cut to its first half, with one whole 3200-sample token at −93..−97 dB. 160-sample frames tile the token exactly, so a token boundary is always a frame boundary; a natural word end decays over tens of ms and never falls 40 dB in one frame. Offline over 545 raw takes (16.40 h): 3 places, all bad by ear; two of them mid-token. A wider window added a hit that was heard as fine, so it stays one step. |
| `endcliff` | a word cut off by a gate | 160-sample frames. A pause onset (≥ 0.3 s at ≤ −80 dB, or the take's end) whose fall from the last frame ≥ −40 dB to the first ≤ −80 dB takes ≤ 3 frames (20 ms). At the take's end it is judged where the model picks `speech_end`: the row is held one step so the next check can roll it back (at most `CLIFF_HOLDS` 6). | Reference clips with gated pauses (floors near −92 dB) make takes with gated pauses, and the gate can shut on a word still sounding (−32, −38, −92 dB in 10 ms steps). On takes a listener accepted, the fall is p1 40 ms, p50 100 ms; 10 of 5,482 onsets fall in ≤ 20 ms (0.18%). In a batch-1 A/B (19 lines × 3 seeds) 54 of 57 pairs were bit-identical, and the 3 that fired each ended on a cliff without the guard and clean with it; render +1%. A line that ends in a dash ("Your machine is--") is a scripted cut-off and still trips it. Off in `scan()` unless asked (0.46–0.55% of onsets on files that went through a noise gate after rendering). |

Figures in this table come from an internal corpus of raw takes of long-form narration (not distributed); the
thresholds are starting points, refit them on your voices.

### Per-voice floor limit (ON by default) — `vv_rollback.floor_limits(voices)`

The `floor` guard's fixed limits assume a reference clip whose pauses are near-silent, so that takes fall to about
−94 dB between sentences. VibeVoice reproduces the floor of the clip it is given. A clip recorded with audible room
tone, or with breaths between words, gives takes with the same floor, and the fixed limits then read the voice itself
as noise. A rollback cannot remove it, because every re-render has the same floor.

Example: upstream's `en-Maya_woman.wav`. As the model hears it (after the processor's level normalization), the
median of its frames under −50 dB is −57.3 dBFS and its quietest 20 ms frame is −71.6. In batch-8 renders on
VibeVoice-7B with the guard and heal on, both Maya rows were carried out of the batch and healed alone, every time; in
one render their two heals took 175 s of 403. With the guard's log on, both rows fired the floor guard at 10.1 s
(window floors −69.7 / −68.2 and −68.8 / −63.2 dB), fired it again in their heals, and ended `unresolved` with the
same floor. On listening, what the guard read as room noise was her breathing between words.

So each row gets its own limits, from its own reference clips:

- Each clip is measured **as the model hears it** (mono, 24 kHz, scaled to −25 dBFS RMS like upstream's
  `AudioNormalizer`) and **with the guard's own statistic**: 20 ms frames, a 5 s window's floor is its quietest frame,
  at every window position. `rule1` = the loudest single-window floor; `rule2` = the loudest value of the lower of two
  adjacent windows, which is what rule 2 compares. A clip under 10 s has `rule2` = `rule1`.
- Rule 1 limit = max(−60, `rule1` + margin); rule 2 limit = max(−70, `rule2` + margin), margin
  `VOICE_FLOOR_MARGIN` = **5 dB**. The onset search (the last frame under the rule 2 limit) uses the row's limit too.
- A row with several speakers uses the loudest floor among its voices.
- A clip whose floor + 5 dB stays under both fixed limits keeps them exactly: the same code path, decisions and audio.

**Why 5 dB.** For every take of an upstream demo voice whose limit the voice floor raises (rule by rule), the take's
own floor statistic minus its clip's (the same statistic; the take is not normalized). Takes: VibeVoice-1.5B on a laptop
RTX 3060 (production decoding, unguarded, 35–85 s, passages written for a speed benchmark, not in this repository),
plus VibeVoice-7B from the
batch-8 render above: two final Maya takes, the four 10 s Maya openings the guard rolled back, two Alice takes. One
Bowen take with music in it is left out.

| rule | takes (voices) | take − clip: largest | next | median |
|---|---|---|---|---|
| 1 (one window) | 22 (Maya 18, Xinran 2, Samuel 2) | **+3.42** (Maya: a 5 s run of speech whose gaps never fell under −55.7) | +1.25 | −2.13 |
| 2 (two windows) | 29 (Maya 18, Alice 6, Frank 2, Xinran 2, Bowen 1) | **+3.32** (Xinran) | −0.15 | −5.81 |

5 dB is the larger excess rounded up to a whole dB, plus 1 dB. A take can sit above its clip's floor (Xinran's clip has
a few deeper dips than her takes), or far below it (VibeVoice-7B rendered Alice at −87..−92 dB from a clip at −66.6).
Six voices is thin data; if your own voices still trip the guard on their natural floor, raise
`vv_rollback.VOICE_FLOOR_MARGIN`.

**What it costs.** With a raised limit, noise has to be louder than the voice's own floor + 5 dB before the floor guard
hears it: a quieter noise bed is masked by the room tone anyway. Limits for the upstream demo voices:

| voice | clip `rule1` / `rule2` (dB) | limits (rule 1 / rule 2) |
|---|---|---|
| en-Carter_man | −74.0 / −180 (digital silence) | −60 / −70 (fixed) |
| en-Frank_man | −69.1 / −74.1 | −60 / −69.1 |
| en-Alice_woman (9.3 s clip) | −66.6 / −66.6 | −60 / −61.6 |
| in-Samuel_man | −64.1 / −84.0 | −59.1 / −70 |
| zh-Bowen_man | −65.2 / −71.5 | −60 / −66.5 |
| zh-Xinran_woman | −58.8 / −67.2 | −53.8 / −62.2 |
| en-Maya_woman | −59.1 / −61.7 | −54.1 / −56.7 |
| zh-Anchen_man_bgm | −54.1 / −57.0 | −49.1 / −52.0 |
| en-Mary_woman_bgm | −37.6 / −39.3 | −32.6 / −34.3 |

The two `_bgm` clips have background music under the voice, so their "floor" is the music and the floor guard is in
effect off for them; the `music` and `ast` guards still listen.

Measured with `tests/test_voice_floor.py` on VibeVoice-1.5B (laptop RTX 3060, batch 1, deterministic mode; 6 Maya
renders, 2 texts × 3 seeds). With the fixed limits the floor guard fired 28 times and all 6 takes ended `unresolved`.
With Maya's limits it fired 0 times and all 6 ended `clean`, in 225.7 s of render against 321.9 s. A pink noise bed
added to the finished takes from 6 s on (levels tried: −75, −70, −67, −64, −62, −60, −58, −56, −55, −53, −50) was
caught at −55 dBFS RMS on 1 of the 6 Maya takes, at −53 on 4 and at −50 on all 6. On the voices with quiet pauses it was caught from −64 (Carter, both takes), −70 and −64 (Frank) and −56 (Alice,
whose rule 2 limit is raised to −61.6). Heard live by the guard (the model never hears it), a −50 dB bed fired the floor
guard on a Maya take and on a Carter take.

**Switch.** `floor_limits(voices, on=False)`, or `Watch(floor=None)` / `BatchWatch(floors=None)` (the defaults when
you build a watcher yourself), gives the fixed −60 / −70. `examples/serve.py` turns it on (`settings.VOICE_FLOOR =
True`); a call's `"voice_floor": false` turns it off. Measuring a 24 kHz clip took 6–12 ms (longer when a clip has to
be resampled first); `voice_floor()` keeps the result per file (path, size, modification time) for the life of the process. It is not stored in the voice cache, which
sits inside the model's input path; the limits are worked out by the caller, from the same wav paths.

```python
fl = vv_rollback.floor_limits(["voices/maya.wav"])        # one row: its speakers' clips
W = vv_rollback.Watch(mode="live", seed=1234, back=0.5, floor=fl)
W = vv_rollback.BatchWatch(n, mode="live", seed=1234, back=0.5, floors=[vv_rollback.floor_limits(v) for v in voices_per_row])
```

### Lead-in limit setting: `strict`, a margin in dB (default 8) or `off` — `vv_rollback.lead_limits(voices, limit)`

The `lead` guard retakes an opening when any 10 ms frame before the first word is over `LEAD_AIR` −50 dB (the
*dead-air rule*) or when the first 10 ms frame is over `LEAD_F0` −45 dB (the *first-10 ms rule*). A voice whose
reference clip breathes audibly in its pauses can open with the same breath, and the fixed limit then retakes the voice
itself. Example: in a `test_voice_floor.py` render with upstream's `en-Maya_woman.wav`, one take was retaken four times
before its first word, twice for sound in the dead air (−44 and −29 dB) and twice for its first 10 ms. Some users want
none of those quiet sounds in a take, others want to let them all through and cut them by hand. So the limit is one
setting with three modes, the same everywhere (`lead_limits(voices, limit=...)`, `settings.LEAD_LIMIT`, a call's
`"lead_limit"`, the report):

| `limit` | what it does |
|---|---|
| `"strict"` | The fixed −50 dB dead-air limit: every quiet sound before the first word is retaken. This is the guard as it was before per-voice limits. |
| a number, the margin in dB (**default 8**) | Each row's dead-air limit = max(−50, the loudest breath-like sound in its reference clips' pauses + margin). A clip whose pauses are dead air keeps −50. |
| `"off"` | **No lead-in rule fires**: not the dead-air rule, not the first-10 ms rule, not the rules for a sound that runs into the first word. Whatever comes before the first word (a breath, a cough, a pop) stays in the take for manual editing. |

The older switch still works: `"voice_lead": false` (and `lead_limits(voices, on=False)`) means `"strict"`, `true` means
the default margin. A call's `"lead_limit"` wins over `"voice_lead"`, which wins over `settings.LEAD_LIMIT`. Anything
else (a word, `NaN`) is refused (HTTP 400 from `serve.py`; `ValueError` from `lead_mode()`).

**What stays the same in `strict` and margin modes.** Where the first word starts (the first 60 ms over `LEAD_ON` −35 dB), its rise
(the frames over −50 joined to it, at most `LEAD_RISE` 0.3 s) and the `LEAD_MIN` 80 ms of silence keep their fixed
values. A sound that runs straight into the first word (a rise longer than 0.3 s, or under 80 ms of silence before it)
is retaken in both, and so is a sound held continuously from sample 0 into the word. With the limit `off`, none of these is retaken. A sound at word level (60 ms
over −35 dB) is read as the first word, whatever the limit.

**How a clip is measured** (margin mode), **as the model hears it** (as for the floor limit) and **the way the guard
reads an opening**: 10 ms frames; a word starts at the first 60 ms over `LEAD_ON` −35 dB and its rise is the frames
over −50 joined to it, walked back as the guard does. Between two words, the frames joined to the previous word, and
any sound that follows it after less than `LEAD_MIN` 80 ms of quiet (a final consonant after its closure), are that
word's tail; the guard never sees a previous word. What is left of each pause is the dead air. A sound in it (a run of
frames over −50) counts when it lasts `LEAD_SOUND_MIN` 50 ms or more and stays under −35 dB: a breath or room noise,
not a click or a fragment as loud as a word. The clip's **lead-in level** is the loudest counted sound's loudest
frame; `null` when there is none. A row with several speakers uses the loudest level among its voices.

Lead-in levels and limits for upstream's demo voices:

| voice | counted sounds in its pauses | lead-in level | limit at 8 dB (default) | at 1 dB |
|---|---|---|---|---|
| en-Alice_woman, en-Carter_man, in-Samuel_man, zh-Bowen_man, en-Mary_woman_bgm | none (Alice: four 10–30 ms sounds at −48.8..−49.6; Samuel: one 110 ms sound reaching −19.5, word level) | null | −50 (fixed) | −50 |
| en-Frank_man | 1 (0.15 s) | −46.48 | −38.48 | −45.48 |
| zh-Xinran_woman | 2 (0.14, 0.20 s) | −45.08 | −37.08 | −44.08 |
| en-Maya_woman | 3 (0.12–0.17 s) | −44.68 | −36.68 | −43.68 |
| zh-Anchen_man_bgm | 6 (music under the voice) | −38.46 | −30.46 | −37.46 |

**What each setting does to the openings.** Raw openings of every demo voice (VibeVoice-1.5B, laptop RTX 3060,
production decoding, unguarded; 8 short lines whose first words include sh, ch and soft onsets, × 4 seeds = 32 per
voice), judged by `Watch._lead` itself. Each cell is how many of the 32 the lead guard retakes:

| voice | lead-in level | `strict` | 1 dB | **8 dB** | `off` |
|---|---|---|---|---|---|
| en-Maya_woman | −44.68 | 25 | 23 | **17** | 0 |
| zh-Xinran_woman | −45.08 | 25 | 21 | **14** | 0 |
| en-Frank_man | −46.48 | 20 | 18 | **14** | 0 |
| zh-Anchen_man_bgm | −38.46 | 32 | 25 | **22** | 0 |
| en-Alice_woman | null | 20 | 20 | **20** | 0 |
| en-Carter_man | null | 9 | 9 | **9** | 0 |
| in-Samuel_man | null | 16 | 16 | **16** | 0 |
| zh-Bowen_man | null | 28 | 28 | **28** | 0 |
| en-Mary_woman_bgm | null | 29 | 29 | **29** | 0 |

The `off` column is 0 for every voice because the code returns before any lead-in rule at `off` (the rise rule and the 80 ms rule, a
sound running into the word, included; `tests/test_lead_setting.py` checks both). On Maya, 8 of the 25 strict
retakes are the first-10 ms rule (a −32..−35 dB sound at sample 0 that decays, one seed on every line): a margin does not
touch them, `off` does. Of the dead-air sounds on Maya, the ones at her own clip level sat at most 0.3 dB over it (−44.4
and −45.9 against −44.68), hence the 1 dB row; her seed-1 openings open with a 0.19–0.23 s sound at −38.5 and −37.6 dB
(6.2 and 7.1 dB over her clip), which 8 dB clears and 1 dB does not. The same louder sounds come at the same levels from voices
whose clips have no breath in their pauses at all (Alice, Carter, Samuel, Bowen: −49 to −28 dB), so a clip's level does
not explain them, and a margin wide enough to pass them is a general loosening of the guard.

**What each setting costs.** In finished audiobook takes (VibeVoice-7B, our own voices, not in this repository), a
listener zeroed 30 lead-in sounds by hand in two chapters, about two thirds of them short non-speech sounds quieter than
speech running into a word. Rebuilt as openings (silence, the sound, the first word) and judged by `Watch._lead`, the
fixed limit catches 18 of the 30. Of the other 12, 11 have sound at word level inside the stretch the listener zeroed,
which the guard reads as the first word (blind by design; some of those stretches may also hold the start of a real
word), and one is a −40.7 dB sound joined to the word's rise within 0.3 s. Of the 18, how many each setting still catches
(the real `Watch._lead`):

| setting | Frank | Xinran | Maya | Anchen_bgm |
|---|---|---|---|---|
| `strict` | 18 | 18 | 18 | 18 |
| 1 dB | 16 | 16 | 15 | 9 |
| 2 dB | 16 | 14 | 14 | 7 |
| 3 dB | 15 | 14 | 13 | 5 |
| 5 dB | 13 | 11 | 11 | 1 |
| **8 dB (default)** | **9** | **7** | **7** | **1** |
| `off` (no lead-in rule) | 0 | 0 | 0 | 0 |

**The levels do not separate breaths from effects:** the effects a listener removed sit at −47 to −34 dB, the same
range as the opening sounds above. Any margin that clears more of a breathy voice's openings lets more effects through,
and on a clip with music under the voice (`_bgm`) the lead-in level is the music's, so nearly all of the effects pass at
8 dB. At the 8 dB default 9 to 11 of the 18 effects that `strict` retakes stay in the take on Frank, Xinran and Maya;
whoever wants them retaken sets `"strict"` or a smaller margin, and whoever wants to hear and cut everything by hand sets
`"off"`.

Measured with `tests/test_lead_setting.py` on VibeVoice-1.5B (laptop RTX 3060, batch 1, deterministic mode; 17 text:seed
cases on Maya (8), Frank (5) and Xinran (4), each rendered under `strict`, 1 dB, 8 dB and `off`, and 4 renders on Alice and
Carter). At 8 dB the limits are Maya −36.68, Frank −38.48, Xinran −37.08 and −50 for Alice and Carter. Maya's two seed-1
inhales (−38.5 and −37.6 dB before the first word) are retaken under `strict` and pass at 8 dB and `off`, as raw openings
and as renders. With `strict` the lead guard fired 10 times on dead air at a level at or under the 8 dB limit, in 9 of the
renders; with 8 dB, 0 times. With `off` no render had a dead-air or first-10 ms fire (`strict`: 11 dead-air and 3 first-10
ms fires in 10 of the 17 renders). `strict` was bit-identical, with identical guard events, to the code before the setting
in 21 of 21 renders, and a 1 dB margin to that code's per-voice path in 17 of 17. Where `strict` fired no lead-in rule (5 of
17 cases), 1 dB, 8 dB and `off` were bit-identical to it (15 of 15), and on Alice and Carter 8 dB was bit-identical to
`strict` in 4 of 4. A 40 ms noise burst 6 dB over the 8 dB limit, heard live by the guard only, was caught on all three
voices. `tests/test_voice_leadin.py` tests the margin mechanism at 1 dB (`--margin`), where its renders matched the code
before the setting bit for bit.

**Where to set it.** `examples/serve.py` reads `settings.LEAD_LIMIT` (8) and a call's `"lead_limit"`; a call's `"voice_lead"`
(bool) is the older form. When you build a watcher yourself, `Watch(lead=None)` / `BatchWatch(leads=None)` (the defaults)
mean `strict`. Measuring a 24 kHz clip took 7–17 ms (longer when it has to be resampled first); `voice_lead()` keeps the
result per file (path, size, modification time) for the life of the process.

```python
ll = vv_rollback.lead_limits(["voices/maya.wav"])                  # the default: an 8 dB margin over her clip's breath
ll = vv_rollback.lead_limits(["voices/maya.wav"], limit="strict")  # the fixed -50 dB
ll = vv_rollback.lead_limits(["voices/maya.wav"], limit="off")     # no lead-in retake of any kind
W = vv_rollback.Watch(mode="live", seed=1234, back=0.5, floor=vv_rollback.floor_limits(["voices/maya.wav"]), lead=ll)
W = vv_rollback.BatchWatch(n, mode="live", seed=1234, back=0.5, leads=[vv_rollback.lead_limits(v, limit=5) for v in voices_per_row])
```

### Retries, escalation and budgets

- **Rollback target** = onset − `back`, then the nearest earlier snapshot. The class default `Watch.BACK` is 2.0 s;
  the examples here and `examples/serve.py` pass `back=0.5`. Each rollback
  reseeds with `seed + 7919 * n`.
- **Escalation.** If a rollback fails to clear the issue, the problem likely starts earlier. A trigger within `INC_S`
  (8 s) of the last rollback point is the same incident, and its n-th retry goes back `back * 2**n` from the incident's
  **first** onset (0.5, 1, 2 s). `INC_S` is 8 s, not 5: the floor guard needs a whole 5 s window to re-detect, so a
  repeat shows ~5.5–6 s after the rollback point.
- **Accept / give up.** After `MAX_TRIES` (3) the incident is accepted and reported. With `GIVE_UP = True` (default)
  the guard then stops rolling back for that take and only reports. It also gives up once rollbacks have redone more
  than `REDONE_CAP` (25%) of the take, at least `REDONE_MIN` (10 s). One take without these limits made 43 rollbacks at
  2.2x render time with the music still there. An unbounded walk-back once cascaded from 38 s to 8 s.
- **Music has its own retries:** back `MUS_DEPTHS` (2, 5, 10 s) from the incident's first onset, because music can
  start deeper back in the segment than other glitches. It spends neither `MAX_TRIES` nor the redo budget, and it
  still acts after another guard gave up. Past the last depth, or after `MUS_TOTAL` (8) music rollbacks, the music is
  left in and flagged (`music_left`), and the take runs to its end.
- **Lead-in and no-speech restarts** go to the start snapshot with their own budgets (6 and 5).
- **Step budget.** Redone frames do not count against VibeVoice's step cap (it counts net progress), and the loop has
  room for 8x the steps. The progress bar's total stays `max_steps`.

### Heal (batches)

`BatchWatch(..., heal=True)`: when a row would give up (`MAX_TRIES` on one incident, or the redo budget spent), the
batch is restored to that incident's deepest retry point. The row's state is carried out (its slices of ids, masks,
both KV caches, audio chunks, tokenizer caches and RNG) into `healq[r]`, and the row is marked finished. After the call,
a fresh batch-1 `generate` with `Watch(mode="live", inject=healq[r])` loads that state at step 1 and continues the same
generation with guards on. Nothing is spliced. A row whose opening is bad leaves the batch at once and is redrawn alone
from 0.0 s: in development runs, restarting inside a batch rarely helped, while a row redrawn alone usually got a clean
start within a couple of tries.

Measured in development on private segments (VibeVoice-7B; no test for this ships yet): carried out at 28.5 s and
continued at batch 1, the result was bit-identical over 65.3 s; batch 4 → batch 1 was identical up to the join. On a
live batch-4 run of four long segments, an offline checker (not included) raised 5 flags, against 19 at batch 4 with
guards off. Cost: 0.600 render s per audio s, against 0.381 at batch 4 unguarded and ~1.10 at batch 1.

### The report

`Watch.report()`:

```text
{status: "clean" | "unresolved" | "error", issues: [{t0, t1, rule, fixed}], error, rollbacks, redone_s, gave_up,
 guards, stopped, music_tries, music_left, lead_tries, lead_left, ast_s,
 floor: {applied: "voice" | "fixed", limit_db: [rule 1, rule 2], fixed_db: [-60, -70], margin_db,
         voices: [{voice, floor_db: [rule1, rule2], clip_s}], fires},
 lead: {mode: "strict" | "margin" | "off", applied: "voice" | "fixed" | "off", limit_db, fixed_db: -50, margin_db,
         voices: [{voice, lead_db, clip_s}], fires}}
```

`floor` is the floor guard's decision for the row: the limits that applied and why (`applied` is `voice` when a clip's
floor raised either limit), and `fires`, how many logged events were floor triggers (each a rollback in `live` mode).
`lead` is the same for the lead guard's lead-in limit (`mode` is the setting: `strict`, `margin` or `off`; `limit_db` is `null` for `off`;
`lead_db` is a clip's lead-in level, `null` when its pauses are dead air), and `fires` counts every lead-in event, whichever of the lead
guard's rules fired.

`clean` means nothing left that the guards can hear. `unresolved` lists each remaining issue with time codes. `stopped`
means the speech guard ended the row (re-roll it with another seed). `error` means no speech after 5 fresh restarts,
which points to a bug: do not re-roll. **The engine never re-rolls a segment by itself; the caller decides.**

### Cost

Development measurements on private takes (VibeVoice-7B; texts and voices not distributed):

- Monitoring alone: **0.4%** (75.0 → 75.3 s for a 72 s take), output bit-identical to the unguarded run, +1.4 GB
  peak memory.
- With rollbacks: +2–5% on a phonetic test text; +6% and +11% on two-voice narration (two seeds, 3 rollbacks each,
  none accepted). On one 190 s four-voice segment whose unguarded take had 5 flagged pauses, the guarded take made
  1 rollback, left 0, and ran at 1.080 vs 1.084 s per audio second.
- Rollback depth: `back` 1.0, 0.5 and 0.25 s all ended clean on the 72 s sting take (1, 1, 2 rollbacks). 0.5 is the
  default, not proven best (one seed per depth).

### Scanning finished files — `vv_rollback.scan(path)`

Streams a finished wav through a dry-mode `Watch` in 0.133 s chunks, exactly as the engine streams a take, and
returns every detection in `report()["issues"]` shape. CPU only, no model. On 151 finished segments of private
narration (320.5 min) it took 252 s and found: dead air 24 (including deliberate long silences the caller added), gap
27, music 8 in 6 segments, floor 7, lead-in 3, pure tone 2, low band 2. In a finished file `lead` and `speech` judge
its first 10 ms / 1 s, and pauses that were zeroed after rendering read as clean silence.

### Designed behaviour: is it supposed to do that?

- **A rollback replaces audio, not just time.** The re-rendered stretch is a different take of the same words.
  False positives are cheap (a few seconds); a miss costs a passage.
- **Shorter takes after a rollback.** Removing stings shortens pauses. This is not faster speech (measured).
- **`dry` mode consumes detections.** A simulation that calls a detector itself must use `mode="replay"`, or the
  watcher's own checks judge each pause first.
- **A batch rollback redoes every row** from the triggering row's snapshot. Rows that did not trigger keep their
  snapshot RNG streams and re-render what they had (with per-row seeds on). Rows that finished are not judged.
- **The guards hear audio only.** A dropped, repeated or garbled *word* that sounds like speech needs a transcript
  check after rendering; that is not part of this release.

---

## Example server

[`examples/serve.py`](examples/serve.py) keeps the model loaded behind a small HTTP API (`/render`, `/batch`,
`/health`) with all five speedups, the guard with heal, per-row seeds, a priority queue, and per-result reports
(`guard`, `tail`, `capped`, `seed`).

A request names files on the server, so the server confines them. It writes `out` only inside `--out-dir` (required)
reads `speakers` wavs only inside `--voices-dir` (required) and `script` only inside `--in-dir` (without `--in-dir`,
send `text`); a relative path is taken inside that
directory, and anything that resolves outside it is refused. It accepts a POST only with `Content-Type:
application/json`, which a web page cannot send cross-site without a CORS preflight the server never answers, so a page
open in your browser cannot drive it. Bound to a loopback address, it also answers only a request whose `Host` header is a
loopback name (`localhost`, `127.0.0.1`, `[::1]`), so a web page cannot reach it through a DNS name it re-points at 127.0.0.1. With `--token SECRET` (or the
environment variable `VV_TOKEN`, which keeps the secret out of the process list), every request must carry `Authorization: Bearer SECRET`.
It also limits what a request may ask: a body over 8 MiB is refused (413), as is a batch over `settings.MAX_JOBS` jobs (400), a script over
200,000 characters (400), a job of the wrong shape, a speaker number with no voice (`Speaker 0`, or past the last voice) and a number out of
range (`temperature`, `top_p`, `cfg`, `priority`; 400, with a short message); POST goes only to `/render` and `/batch` (404 otherwise); a
connection that stalls for 60 s is dropped; an internal error returns a fixed 500 body and writes its detail to the server's log.
It binds to 127.0.0.1 by default. It is an example, not a hardened service: do not expose it to an untrusted network.

```bash
python examples/serve.py --out-dir renders --voices-dir VibeVoice/demo/voices --port 8000
curl -s localhost:8000/render -H 'Content-Type: application/json' \
  -d '{"text": "Speaker 1: Hello there.", "speakers": ["en-Carter_man.wav"], "out": "hello.wav"}'
```

Its script parser applies three error-removal steps:
- **Colons.** VibeVoice reads `Word:` inside a line as a speaker label and switches voice, so inside a line a colon
  becomes ` - ` and at the end of a line it is dropped. A colon between digits (`3:00`) stays.
- **Trailing commas.** A line that ends in a comma can be followed by a long stretch of babble, so a final comma is
  spoken as a period (after `? ! … — -` it is just dropped).
- **Tags.** `[tags]` and bare `[tag]` lines are removed: VibeVoice has no tag or pause markup.

### Its decoding defaults ([`examples/settings.py`](examples/settings.py))

Chosen by ear on a small set of passages with VibeVoice-7B; tune them to taste.

| setting | value | why |
|---|---|---|
| diffusion steps | **7** | Upstream's file-inference demo uses 10. 7 was chosen by ear on one passage (more consistent delivery than at 10), and is about 8% faster (the diffusion head re-reads 1.34 GB of weights per step; 7B, batch 1: 1.83–1.87 → 1.68–1.73 s per audio s). |
| sampling | **temperature 0.8, top-p 0.95** | Chosen by ear on one passage, from a sweep of temperature 0 (greedy), 0.5, 0.8, 1.0 and 1.3. Top-p 0.95 is the top of the commonly recommended 0.9–0.95 range. Greedy is never the default. |
| cfg scale | **1.3** | Background music appeared less often at 1.3 and above than at 1.2 (a small, anecdotal sample). |
| guards + heal | on | Every call, unless a job sets `"autocorrect": false`. |
| `gap` guard | off | See the guard table: false alarms on quiet speech, and costly. |
| AST music guard | on | About 2% (batch 4, 16 takes: 1.451 → 1.476 s per audio s). |
| per-row seeds | on | One seed → one take, regardless of batch-mates. |
| `WEIGHTS` (`--weights`) | **auto** | `standard` (8-bit FP8 weights: step time -35.6% at batch 1 and 10.78 GiB of GPU memory against 17.40 GiB, 7B, GB10) where the GPU can run it, else `best` (bf16). See [Weight modes](#weight-modes-standard-and-best). |
| per-voice floor limit | on | A voice's own room tone and breaths are not read as noise ([floor guard](#per-voice-floor-limit-on-by-default--vv_rollbackfloor_limitsvoices)). `"voice_floor": false` per call. |
| lead-in limit (`LEAD_LIMIT`) | 8 (dB margin) | `"strict"` (the fixed -50 dB), a margin in dB, or `"off"` (no lead-in retake of any kind) ([lead guard](#lead-in-limit-setting-strict-a-margin-in-db-default-8-or-off--vv_rollbacklead_limitsvoices-limit)). At 8 dB a voice that breathes in its clip's pauses is not retaken for the same breath, and some quieter lead-in effects pass: the cost is measured there. `"lead_limit"` per call (the older `"voice_lead": false` means strict). |
| `max_length_times` | 4 | Upstream stops a row at 2x its prompt length in steps; long segments can hit that cap and lose their last words. 4x fits an 11-minute segment. |

A job may override `cfg`, `do_sample`, `temperature` and `top_p` for an experiment. Clients normally send none,
so a stale client cannot put the engine back on an old setting.

---

## Tests

The parity and speed tests in `tests/`. They need a CUDA GPU and the model (`test_serve_requests.py` needs neither: it runs on
a CPU with no model; `test_fuse_bias.py` runs on a CPU with a small random model); each writes `result.json` (and wavs to listen to) into the output directory. The parity tests run in PyTorch's deterministic mode
(`CUBLAS_WORKSPACE_CONFIG=:4096:8`, `torch.use_deterministic_algorithms(True)`), where the same input repeats bit for
bit. Without it the same seed does not repeat on GPU: that is upstream behaviour, not a bug.

| test | checks | run |
|---|---|---|
| `test_chunks.py` | few-row head and voice cache parity; converter tokenizer == in-model tokenizer; misses = 0 after build | `python tests/test_chunks.py OUT --voices V1.wav V2.wav` |
| `test_merged.py` | anchors build; per-step hidden-state parity of the merged pass; end-to-end merged vs upstream; repeatability | `python tests/test_merged.py OUT --voices V1.wav V2.wav` |
| `test_merged2.py` | `EXACT_DUAL` bookkeeping proof (must be bit-identical); speed at 7 steps, batch 1 and 4 | `python tests/test_merged2.py OUT --voices V1.wav V2.wav` |
| `test_kv.py` | GQA and slab parity (including a batch whose rows finish at different steps); speed on a jobs file | `python tests/test_kv.py OUT --voices V1.wav V2.wav --jobs tests/sample_jobs.json` |
| `ab_test.py` | controlled A/B, upstream vs speedups 1–3, plus profiled windows (never used as speed numbers) | `python tests/ab_test.py OUT --jobs tests/sample_jobs.json` |
| `prof_vv.py` | profile of upstream: GPU busy fraction, kernel launches, syncs, allocator counters | `python tests/prof_vv.py OUT --voice V1.wav` |
| `test_tail_hold.py` | the tail hold against upstream: upstream's samples unchanged, audio added only where a hold fired, its length and level | `python tests/test_tail_hold.py OUT --voices V1.wav V2.wav` |
| `test_rollback_guard.py` | the live guard at batch 1: no change when nothing fires; natural triggers re-scanned after their rollback; replay identity; an injected fault rolled back to the right snapshot | `python tests/test_rollback_guard.py OUT --voices V1.wav [V2.wav ...]` |
| `test_voice_floor.py` | the per-voice floor limit: no floor fire on a voice's own room tone; identical to the fixed limit where the limit does not move; a noise bed over the limit still fires; switch off identical to the code before it | `python tests/test_voice_floor.py OUT --noisy MAYA.wav --clean V1.wav [V2.wav ...] [--baseline DIR]` |
| `test_lead_setting.py` | the lead-in limit setting: the parser; each mode's limits (strict, a margin, off); the default 8 dB keeps Maya's two seed-1 inhales and strict retakes them; off fires no lead-in rule; strict and a 1 dB margin bit-identical to the code before the setting; a burst over the 8 dB limit still fires; the hand-zeroed effects judged by the real guard | `python tests/test_lead_setting.py OUT --breathy MAYA.wav [V2.wav ...] --clean V1.wav [...] --cases "MAYA=0:1,2:1" [--baseline S1C_TREE] [--openings DIR] [--effects DIR --spots JSON]` |
| `test_voice_leadin.py` | the per-voice lead-in limit mechanism at a fixed margin (`--margin`, default 1 dB): no dead-air fire at or under a voice's own lead-in level; identical to the fixed limit for clips whose pauses are dead air; a noise burst over the limit still fires; switch off identical to the code before it; optional: effect openings judged at every limit | `python tests/test_voice_leadin.py OUT --breathy MAYA.wav [V2.wav ...] --clean V1.wav [...] [--cases ...] [--baseline DIR] [--effects DIR]` |
| `test_bundle.py` | the opt-in speedups whose output is not bit-identical by design: fused RMSNorm (per module, and end to end), the row sampler against `torch.multinomial` (chi-square, syncs), fused q/k/v and gate/up projections (step parity, per-layer outputs) | `python tests/test_bundle.py OUT --voices V1.wav V2.wav [--parts norm sampler fuse]` |
| `test_bundle_parity.py` | a code change leaves the rendered audio bit for bit the same: fixed cases at batch 1 and 3, guarded and plain, against a reference run made with an older tree (`--lib`, `--ref`); `--syncs` counts the synchronizing CUDA calls per step | `python tests/test_bundle_parity.py OUT --voices V1.wav V2.wav [--lib OLD_TREE] [--ref REF_OUT] [--syncs]` |
| `bench_bundle.py` | render speed with the speedups and the guard as `examples/serve.py` sets them, for a before and after comparison: per passage at batch 1, then all in one batch; step times, rollbacks | `python tests/bench_bundle.py OUT --texts TEXTS.json [--voice-dir DIR] [--lib TREE] [--extra ...]` |
| `bench_interleave.py` | a lever's speed gain against its neighbouring baseline runs in one process (baseline, lever, baseline, ...), so drift shows up on both sides; levers: fused norms, fused projections, standard (8-bit) weights | `python tests/bench_interleave.py OUT --texts TEXTS.json [--rounds 4] [--batch 4] [--levers ...]` |
| `lever_check.py` | what an opt-in lever does to the audio: whether takes stay bit-identical and where they first differ (`diverge`), and glitches per audio minute in detection-only mode, paired by text and seed (`glitch`) | `python tests/lever_check.py OUT --texts TEXTS.json --voice-dir DIR [--parts diverge glitch] [--levers ...]` |
| `ast_agreement.py` | whether the AST music guard decides the same in float16 or bfloat16 as in float32, batched against single scoring, and what a slower cadence misses, over a list of takes | `python tests/ast_agreement.py OUT.json --takes LIST.txt [--dtypes float16] [--thr 0.1 0.15] [--every 2]` |
| `w8_prefill_check.py` | the 8-bit weights on calls of 16 to 2688 rows: cosine, relative error and time of each linear against bf16, and the whole LLM on a prefill-sized input | `python tests/w8_prefill_check.py OUT.json [--model PATH]` |
| `listen_serve.py` | whole takes for a listening check, rendered through a running `examples/serve.py` (guards and heal on, as the example server runs them), once per weights arm | `python tests/listen_serve.py ARM OUT.json --texts TEXTS.json [--url URL]` |
| `test_serve_requests.py` | the request handling of `examples/serve.py`, with no model and no GPU: body and batch limits, routing and job shapes, number ranges, the fixed 500 body, the Host check, the token, `parse()` against the regex version it replaced, and the result loop for a job with no audio (its own `"error"` result, no file, an older file at its path removed, the other jobs saved) | `python tests/test_serve_requests.py` |
| `test_serve_live.py` | `examples/serve.py`'s `render_batch` on a real model, called directly (uses `serve_harness.py`, which loads `serve.py` without starting the server): result keys and wavs of a two-job batch, twice (voice cache miss, then hit); a job whose audio is `None` gets its own `"error"` result while the other job is saved; synchronizing CUDA calls per decode step, guards off and on | `python tests/test_serve_live.py OUT --model PATH --voices-dir DIR --tree .` |
| `test_nan_row.py` | a row whose token probabilities turn NaN inside a real batched render: an unfinished row raises a `RuntimeError` naming the row and the step, the same process then renders again bit for bit; a NaN in a row that has already finished changes nothing | `python tests/test_nan_row.py OUT --model PATH --voices-dir DIR --tree .` |
| `test_row_multinomial.py` | the row sampler alone, on a GPU: valid rows draw the same tokens as the version before the bad-row mark (20,000 draws at the real vocabulary width; `--ref-src` points at that version's `vv_fast.py`); a row with NaN, inf, no mass or a negative total returns `BAD_ROW` and leaves the other rows' draws unchanged | `python tests/test_row_multinomial.py [--ref-src OLD/vibevoice_turbo/vv_fast.py]` |
| `test_voicecache_tok.py` | the voice cache key follows the tokenizer's weights: a copy of the tokenizer with one encoder weight changed gets its own key and a miss; converter and live entries share a key; an entry without a fingerprint is never served; the entry and `index.json` name the loaded checkpoint and the fingerprint | `python tests/test_voicecache_tok.py OUT --model ID --voices V1.wav V2.wav --phase main` |
| `test_fuse_bias.py` | `fuse_projections` when gate/up carry a bias (a small random Qwen2 model on the CPU; the VibeVoice checkpoints have none): fused equals unfused | `python tests/test_fuse_bias.py` |

All take `--model` (a Hub id or local path; default `$VV_MODEL` or `vibevoice/VibeVoice-7B`) and
`--short/--med/--dialog` to replace the default texts. The default texts are public-domain passages from Charles
Dickens' *A Christmas Carol* (1843) and a short dialogue written for this repository. `tests/sample_jobs.json` points
at upstream's demo voices; edit the paths to where your VibeVoice clone is. The KV speedups grow with segment length,
so use long segments for speed numbers: the sample jobs are short. The tail hold is off in these tests unless you pass
`--tail-hold`, because it renders frames upstream does not. The two tests below set it themselves.

### Release checks

What these tests returned on the two machines under [Tested on](#tested-on) for this release. A count is the number of
the test's checks that passed; none failed.

| test | GB10 | RTX 3060 Laptop (VibeVoice-1.5B, `best`) |
|---|---|---|
| `test_rollback_guard.py` | VibeVoice-7B: 10 of 10 in `standard` and 10 of 10 in `best` | 10 of 10 |
| `test_tail_hold.py` | VibeVoice-1.5B: 6 of 6 in `standard` and 6 of 6 in `best` | 6 of 6 |
| `test_lead_setting.py` | not run | 16 of 16 |
| `test_voice_floor.py` | not run | 10 of 10 |
| `test_voice_leadin.py` | not run | 9 of 9 |
| `test_merged2.py` part A | not run | bit-identical to upstream in every case |
| `w8_prefill_check.py` | VibeVoice-7B: cosine against the bf16 linear at least 0.99963 at every row count | cannot run (no FP8 on this GPU) |
| served render, no `--weights` flag | VibeVoice-7B: `weights auto: standard`, 212 linears changed, take clean | `weights auto: best`, take clean |

`test_serve_requests.py` needs no GPU: 172 of 172 checks pass on a CPU.

### `test_tail_hold.py`

Renders short single-speaker scripts (by default `--short` and each line of `--dialog`) for every voice and seed
(`--seeds`, default 1234 and 7) three times, in deterministic mode at batch 1: upstream; the merged loop with
`EXACT_DUAL` and the hold off; the same with the hold on at its shipped setting. `EXACT_DUAL` runs the two CFG passes
separately, so the hold is the only difference between the last two renders. Checks: `control` (hold off is
bit-identical to upstream), `prefix` (with the hold on, the first `len(upstream)` samples are bit-identical), `extra`
(audio past upstream's end appears exactly where `_TAIL_LOG` shows a hold), `trigger` (a hold fires exactly when
upstream's last 20 ms is over `_TAIL[1]`), `bound` (the added audio is at most `_TAIL[0]` frames), `tail` (a held take
ends at or under `_TAIL[1]` unless a cap was reached). `result.json` holds, per case, the held steps, the length of the
added audio and its RMS and peak level, overall and per added frame.

### `test_rollback_guard.py`

Sets up the guard as `examples/serve.py` does, at batch 1 (merged pass with the slab, `SAVE_EVERY` 2, `back` 0.5,
`DEFAULT_GUARDS` without `gap`, sampling at temperature 0.8 / top-p 0.95, 7 diffusion steps), in deterministic mode.

- **Part A (natural triggers).** Each voice × line × seed is rendered unguarded and guarded from the same seed. A
  render in which no guard acted must be bit-identical to the unguarded one. A render in which a guard fired must
  have rolled back and finished, and match the unguarded render before its earliest rollback point. Its final take is
  re-scanned with the same guards (`vv_rollback.scan()` plus the lead guard's opening rule). A take the guard reports
  `clean` must show no issue of the kind that fired. A take that still has one must list it in the guard's report,
  because after its retries the guard accepts an issue and reports it. `result.json` counts the fired renders whose
  fault is gone and those where it was left in. Whether a guard fires depends on the voice, line and seed. A
  reference clip with background music (for example upstream's `en-Mary_woman_bgm.wav`) is a likely source. When
  nothing fires, the part-A fired-render checks print `NOT RUN`.
- **Part B (injected; does not depend on a natural trigger).** B1 is the replay identity check: a rollback forced at
  `--force-at` with the RNG state restored must reproduce the unguarded render bit for bit. B2 injects a fault through
  a test subclass of `Watch` whose dropout detector reports onset `--inject-onset` once, at the first check from
  `--inject-step`. Only the dropout guard is on for B2, so no other guard acts on that render. The render must roll
  back to the latest snapshot at or before onset − `back`, finish, be unchanged before that snapshot, and differ
  after it.

Each check prints `PASS`, `FAIL` or `NOT RUN`.

### `test_voice_floor.py`

Same setup as `test_rollback_guard.py` (batch 1, deterministic mode, the `examples/serve.py` guard settings). "Voice
limit" is `Watch(floor=floor_limits([voice]))`; "fixed" is the switch off.

- **U (CPU).** The switch off gives −60 / −70; a row's limit is the loudest of its voices' floors + margin; the clip
  statistic equals what `Watch`'s own frame levels give.
- **A (`--noisy`, e.g. `en-Maya_woman.wav`).** Each text × seed is rendered with the voice limit and with the fixed
  limit. With the voice limit the floor guard must not fire, and the final take's floors must sit under the limit.
  `result.json` has the clip floors, both limits, each take's floors and the floor fires both ways.
- **B (`--clean`).** Voice limit against fixed limit. A voice whose limit stays fixed must give bit-identical audio and
  identical guard events. A voice whose clip raises its limit is reported (identical or not), not required.
- **C (noise bed).** A pink noise bed at `--noise-db` (default −50 dBFS RMS) from `--noise-from` (6 s), heard by the guard
  only, on the first noisy and the first clean voice, live: the floor guard must fire. Offline, every A and B take is
  re-scanned at its voice limit with the bed (must fire) and without it (reported), and a sweep of bed levels gives the
  quietest bed that fires on each take.
- **D (`--baseline DIR`, a checkout of the code before per-voice limits).** A child process renders the A cases with
  the old `Watch` first; the fixed-limit renders must equal them bit for bit, with identical events.

### `test_lead_setting.py`

Same setup as `test_voice_leadin.py` (merged pass, back 0.5 s, `DEFAULT_GUARDS` without `gap`, 0.8 / 0.95, cfg 1.3, 7 steps,
batch 1, deterministic mode, per-voice floor limit on). The setting is passed as `lead_limits([voice], limit=...)`.

- **U (CPU).** The parser accepts `"strict"`, `"off"` (any case), a number or a numeric string, `True`, `False` and refuses
  anything else; the default margin is 8; per voice, `strict` gives −50, 8 dB gives the clip's lead-in level + 8 (Maya −36.68,
  Frank −38.48, Xinran −37.08; Alice and Carter −50), `off` gives no limit, and the older `on=False` / `margin=1` forms still mean
  strict and 1 dB.
- **W (CPU).** Two raw first draws (`--openings`, `--raw`; Maya's two seed-1 inhales) are judged by `Watch._lead` under
  strict (must fire on dead air), 8 dB (must pass) and off (must pass). Synthetic openings: a 0.2 s sound at −40 dB (strict fires;
  8 dB and off pass), a 40 ms click at −25 dB and a pop in the first 10 ms (strict and 8 dB fire; off passes), a 40 ms burst 6 dB
  over the 8 dB limit (strict and 8 dB fire) and 6 dB under it (strict only), a rise longer than 0.3 s and a sound with under 80 ms
  of silence before it (fire under strict and 8 dB; `off` passes them: no lead-in rule fires).
- **E (`--effects DIR --spots JSON`).** The hand-zeroed effects (the spots with `before_cal`) as openings, judged by the real
  `Watch._lead` under strict, each raised voice's 8 dB limit and off: how many each catches. Reported; checked only for
  consistency (whatever 8 dB or off catches, strict catches).
- **G (GPU).** `--cases` text:seed per breathy voice, each rendered under strict, 1 dB, 8 dB and off. With `--baseline` (a checkout
  of the commit before the setting, with `lead_limits(voices, on=...)`) a child process renders the same cases there, and strict
  must be bit-identical to its fixed path and 1 dB to its voice path, with identical guard events. At 8 dB no dead-air fire at or
  under the limit, and Maya's two inhales pass; with off no render has a dead-air or first-10 ms fire; where strict fires no lead-in rule at all, 1 dB, 8 dB and off are bit-identical to strict; on the clean voices 8 dB
  is bit-identical to strict; a 40 ms noise burst 6 dB over the 8 dB limit, heard live by the guard only, ending 0.05 s before the
  word's rise, still fires after the burst. A wav of each mode's opening (first max(3 s, first word + 2 s)) is saved to listen to.

### `test_voice_leadin.py`

Same setup as `test_voice_floor.py`, with the per-voice floor limit on in every render. "Voice limit" is
`Watch(lead=lead_limits([voice], limit=MARGIN))` with `--margin` (default 1 dB, what its cases were chosen for); "fixed" is `limit="strict"`. The default texts are eight short lines written for this
repository whose first words include sh, ch and soft onsets.

- **U (CPU).** The switch off gives −50; a row's limit is the loudest of its voices' lead-in levels + margin; the clip
  statistic equals what `Watch._lead` decides on the same audio (a `Watch` fed the clip from the quiet before its
  loudest counted sound to past the next word fires with its limit 0.01 dB under the clip's level, and not 0.01 dB over).
- **A (`--breathy`, voices whose clip raises the limit).** Each `--cases` text:seed (default every text × `--seeds`) is
  rendered with the voice limit and with the fixed limit. Every dead-air fire of the fixed path at or under the voice
  limit must be gone with the voice limit, and no voice-path dead-air fire may be at or under it. Where the fixed
  path retook an opening that the voice limit kept, both are saved to listen to: `A_<key>_kept.wav` and
  `A_<key>_retaken.wav`, each the first max(3 s, first word + 2 s).
- **B (`--clean`, voices whose clip's pauses are dead air).** The limit must stay −50, with bit-identical audio and
  identical guard events.
- **C (a noise burst).** 150 ms of noise `--burst-db` (6) over the voice limit, in the dead air ending 0.05 s before the
  word's rise. Live (heard by the guard only), on a case whose first draw passed at the voice limit: the guard must
  fire, after the burst. Offline, on every A opening the voice limit kept: must fire, plus the quietest burst that does.
- **D (`--baseline DIR`, a checkout of the code before per-voice lead-in limits).** A child process renders the A cases
  with the old `Watch` first; the fixed-limit renders must equal them bit for bit, with identical events.
- **E (`--effects DIR`, optional).** Every wav in DIR is an opening (dead air, an effect, the first word), judged by
  `Watch._lead` at −50 and at every raised voice limit: how many each catches. Reported, not required.

---

## Experimental: FP8 decoder weights

`experimental/vv_fp8.py` swaps the q/k/v/o and gate/up/down linears of all 28 decoder layers for FP8 (e4m3). Scaling
is per output row for weights and per token for activations. The LM head, embeddings, diffusion head and tokenizers
stay bf16. The decoder weights go from 14 GB to about 7 GB. There is no uninstall: reload the model.

- **Kernel micro-benchmark** at the 7B's shapes: row-wise FP8 x1.37–1.39 on one layer's linears, relative error
  0.038 on random weights. Per-tensor scaling was x1.42–1.45, but one scale for a whole tensor is fragile against
  Qwen's outlier tokens.
- **End to end:** 13.2% faster (0.457 → 0.397 s per audio s, first takes only, against the bf16 render of the same
  long multi-speaker text; every one of the five sections was faster). The text is private and not distributed.
- **Quality:** on 44 raw first-take pairs of private long multi-speaker segments, an automated checker (not included)
  raised 129 flags on the bf16 takes and 58 on the FP8
  takes. But pair by pair it was 9 worse vs 12 better (sign test p = 0.66): the flags were concentrated in a few bf16
  takes. Precision is not shown to change the glitch rate either way.
- **Status: not adopted.**
- NVFP4 was tried kernel-only and not shipped: its error was too high for its gain. If you build a JIT kernel for it,
  cap `MAX_JOBS`, or an uncapped build can exhaust the machine's memory.

---

## Weight modes: standard and best

`vv_fast.weights(model, mode)` sets the precision of the decoder weights once, at load. `examples/serve.py` reads `settings.WEIGHTS` or
`--weights`: `auto` (the default), `standard` or `best`. `auto` picks `standard` when the GPU can run the 8-bit kernel (triton importable and compute
capability 8.9 or newer) and `best` otherwise, and prints one line at load that says which and why, for example `weights auto: standard (GPU compute
capability 12.1 supports FP8 e4m3)`. `weights()` returns the mode it applied, the number of linears changed and that reason. The two modes:

| mode | what it is | step ms, batch 1 | step ms, batch 8 | GPU memory at load (7B) | notes |
|---|---|---|---|---|---|
| **standard** (what `auto` picks where the GPU allows) | FP8 e4m3, one scale per output channel, for the 196 LLM linears and the 16 trunk linears of the diffusion head; Triton W8A16 kernel (`vibevoice_turbo/vv_w8w4.py`); the bf16 weights are freed | 81.3 (-35.6%) | 112.9 (-26.5%) | 10.78 GiB | needs triton; a different take of the same line than `best`; the first pass over a script costs about 0.55 s per take; no undo (reload); not combinable with `fuse_projections` |
| **best** | bf16, as loaded | 126.3 | 153.6 | 17.40 GiB | bf16 numerics as upstream computes them; `test_tail_hold.py` and `test_merged*.py` compare with upstream's bf16 and run in this mode |

Step times: 7B, GB10, heal off, `tests/bench_interleave.py` with the two modes interleaved. Both modes were measured on the GB10 only; on another GPU,
compare the two before relying on the gain.

Quality of `standard` against `best` on 48 paired takes (seeds 55, 66, 77, 88; four passages; per-voice limits; `tests/lever_check.py`
with `--save-wavs`), scored with the Chatterbox speaker encoder and Whisper small.en:

- glitch counts 27 for `best` and 30 for `standard` (6 pairs worse, 3 better, 39 tie): no measured change at n=48;
- speaker similarity to the reference clip 0.9448 for `best` and 0.9491 for `standard`;
- Whisper word recall 0.9915 for `best` and 0.994 for `standard`;
- none of these is a measured difference.

What `standard` does, in detail:

- **Layers.** The 196 LLM linears and the 16 trunk linears of the diffusion head (adaLN, gate, up, down of each head layer). The head's input, condition
  and timestep projections and final layer, the LM head, embeddings and tokenizers stay bf16.
- **Kernel.** bf16 activations, fp32 accumulation, split-K; step time is flat from 1 to 16 rows on the GB10.
- **Prefill.** Calls of 128 rows or more (the first pass over a script) dequantize the layer to bf16 on the call and use cuBLAS: output matches bf16
  (per-linear cosine 0.9996) and costs about 0.55 s per take. `tests/w8_prefill_check.py` measures cosine, relative error and time against the bf16
  linear at row counts from 16 to 2688.
- **17 to 127 rows** (a batch over 8 in the merged pass, short prompts) run through the same kernel in more than one 16-row tile. 7B, GB10,
  layers 3 and 17, all seven linears: cosine against the bf16 linear 0.99964 to 0.99969 at 17, 32, 33, 64 and 127 rows. Median time against the bf16
  linear (8-bit over bf16): 0.875 at 17 rows, 0.833 at 32, 0.697 at 33, 0.878 at 64, 1.296 at 127; the gate linear of layer 17 is 1.05 at 17 and 32 rows,
  1.40 at 33, 1.83 at 64 and 3.64 at 127, and the dequantizing path takes a median 9.5 times the bf16 time per linear at 128 rows, falling to 2.45 times at 2688
  (`tests/w8_prefill_check.py`).
- **GPU generation.** The kernel converts FP8 e4m3 inside Triton, and Triton's NVIDIA backend enables that type only from compute capability 8.9
  (`backends/nvidia/compiler.py` in Triton 3.6.0). Measured: on the GB10 (12.1) it runs; on an RTX 3060 Laptop (8.6, VibeVoice-1.5B) a model with the
  8-bit weights loaded and its first render failed with `type fp8e4nv not supported in this architecture`. So on a GPU below 8.9 `auto` picks `best`
  by itself (it ran on that laptop at 124.5 to 126.4 ms per step, batch 1, 5.04 GiB allocated), and an explicit `--weights standard` stops at load
  with a message that names `--weights best`. `auto` also picks `best`, and `standard` stops at load, for a ROCm build of PyTorch, a model that is not on a
  CUDA device and a model whose weights are not bf16 (`vv_fast.w8_supported(device, model)` says which).
- **No triton.** `auto` picks `best`; an explicit `weights(model, "standard")` raises an ImportError that names `--weights best` (`settings.WEIGHTS = "best"`).
- **Credit.** The 8-bit W8A16 Triton kernel (`vibevoice_turbo/vv_w8w4.py`) was written by Google Gemini Neon; the file carries the MIT identifier.

---

## Measurement notes

- **A profiled call is not a speed number.** The profiler's own trace processing runs inside the call and inflates it.
  Every speed figure here comes from runs with no profiler; `ab_test.py` times and profiles in separate runs.
- **Different voices change the length and pace of the audio**, so speed comparisons across voices are rough. The
  controlled figures use the same voices on both sides.
- **The same seed does not repeat by default on GPU.** Parity tests use deterministic mode. In the example server,
  `VV_DET=1` turns it on: repeated runs (batch 1 ×6, batch 3 ×2) were identical, and it was about 4% slower at batch 1
  in one comparison.
- **Run-to-run spread** of the same configuration was about ±5% (speedups 1–3 in the headline setup, two runs: 0.422
  vs 0.442).

---

## Ideas not yet done

Not implemented or measured here, unless the entry says otherwise. Already in the code, and so not on this list: the diffusion head's
trunk in 8-bit (`vv_fast.w8_weights`, the default `standard` weights) and fused q/k/v and gate/up projections
(`vv_fast.fuse_projections`, opt-in, `settings.FUSE_PROJECTIONS`; not combinable with the 8-bit weights).

- **Weight-only int4** was built and measured (batch 1 88.3 ms, batch 8 127.9 ms per step, and more GPU memory, because the bf16 copy had to stay for
  prefill and for batches over 8); it was slower than the 8-bit mode at both batch sizes, so it is not included.
- **A 5-token sampler for top-p.** With the few-row head only 4–5 logits are finite, but sampling still runs softmax,
  sort and top-p over a full ~152k-wide tensor per row. Sampling over the 5 valid columns gives the same distribution.
- **Diffusion-loop cleanup.** The per-frame diffusion loop (7 steps) runs many small kernels, concatenates and splits
  tensors at each step, and calls the scheduler in Python.
- **CUDA graphs** for the decode step and the diffusion loop, to remove launch overhead. The remaining host syncs
  would have to go first.
- **Per-row rollback.** A rollback is whole-batch today: one row's glitch re-renders every row from that snapshot.
  Rolling back one row alone needs per-row KV crop and per-row loop state.

Other leads (unmeasured estimates):
- The acoustic tokenizer's `ConvTranspose` recomputes a 15-frame context on every frame (estimated, not measured, at
  about 22% of the decoder's FLOPs).
- Smaller remaining speedups were estimated (not measured) at about 5% for long renders and 10–15% for single-line
  re-renders.
- Guard ideas: a detector for loud non-speech that fills a pause (`gap` only hears pauses under −35 dB); a text-aware
  exemption for scripted hums ("Mm", "Ugh"); a speaker-coherence check (voice and pitch drift).

---

## Licence

MIT, see [LICENSE](LICENSE). Parts of `vibevoice_turbo/` adapt upstream VibeVoice (MIT, Copyright (c) 2025 Microsoft)
and Hugging Face transformers 4.51.3 (Apache-2.0); [NOTICE](NOTICE) lists each part, and the licence texts are in
[LICENSES/](LICENSES). The parts adapted from transformers remain under the Apache License 2.0. The optional AST music guard downloads a BSD-3-Clause model at run time. The 8-bit W8A16 Triton kernel
`vibevoice_turbo/vv_w8w4.py` was written by Google Gemini Neon (MIT).

Use reference voices you have the right to use. A synthetic voice of a real person needs that person's consent.
