# VibeVoice-TurboC (Experimental)

A standalone C++/CUDA inference engine for **VibeVoice-1.5B** with zero Python, PyTorch, cuDNN, or Triton runtime dependencies.

- **Binary size:** ~2.4 MB compiled executable (links only `libcublas` / `libcublasLt` + standard Linux libs).
- **Speed (RTX 3060 Laptop 6 GB, 1.5B bf16, single stream):** ~3.6x–4.8x real time (`0.21–0.28` render seconds per audio second).
- **Parity:** Matches upstream VibeVoice's generation math, `vv_fast` speedups, and `vv_rollback` guards (including in-place heal and native C++/CUDA fp16 AST music classification).
- **Defaults:** Guards default to `--guards off` so baseline generation matches upstream VibeVoice; callers can toggle guards, healing, and AST on or off per CLI invocation or per `/render` HTTP request.

> **Experimental status:** Tested on NVIDIA Ampere (`sm_86`, VibeVoice-1.5B, batch size 1, bf16 weights). 7B, 8-bit weights, and batch > 1 are not yet supported in TurboC.

## Build

Requires `nvcc` (CUDA Toolkit 12+) and `libcublas`:

```bash
cd native/turboc
nvcc -O3 -std=c++17 -arch=sm_86 turboc.cu -o turboc -lcublas
```

Replace `sm_86` with your GPU architecture (e.g. `sm_89` for Ada, `sm_90` for Hopper, `sm_121` for GB10).

## One-Shot CLI

```bash
./turboc \
  --model /path/to/VibeVoice-1.5B \
  --tokenizer /path/to/Qwen2.5-1.5B \
  --script script.txt \
  --voice speaker1_24k.wav \
  --out output.wav
```

Voice clips must be 24 kHz WAV (`ffmpeg -i in.wav -ar 24000 out.wav`).

### Optional Guards, Heal, and AST Music Classifier

```bash
./turboc \
  --model /path/to/VibeVoice-1.5B \
  --tokenizer /path/to/Qwen2.5-1.5B \
  --ast-dir /path/to/MIT-ast-finetuned-audioset-10-10-0.4593 \
  --script script.txt \
  --voice speaker1_24k.wav \
  --out output.wav \
  --guards live --heal --ast
```

- `--guards off|live|dry` (default: `off`)
- `--heal` (with `--guards live`): in-place continuation from the deepest rollback point when a guard gives up
- `--ast-dir DIR` + `--ast`: native C++/CUDA fp16 Audio Spectrogram Transformer music guard (~27 ms per 2s window on RTX 3060)
- `--fixed-floor`, `--lead-limit strict|off|DB`, `--guards-off a,b`

## Resident HTTP Server (`turboc serve`)

Loads weights once and serves `GET /health` and `POST /render` (compatible with `examples/serve.py` JSON fields):

```bash
./turboc serve \
  --model /path/to/VibeVoice-1.5B \
  --tokenizer /path/to/Qwen2.5-1.5B \
  --ast-dir /path/to/MIT-ast-finetuned-audioset-10-10-0.4593 \
  --voices-dir /path/to/voices_24k \
  --out-dir /path/to/output \
  --host 127.0.0.1 --port 8000
```

Per-request toggles in `POST /render`: `"autocorrect": true|false`, `"heal": true|false`, `"ast": true|false`, `"voice_floor": true|false`, `"lead_limit": "strict"|"off"|8`, `"guards_off": [...]`.
