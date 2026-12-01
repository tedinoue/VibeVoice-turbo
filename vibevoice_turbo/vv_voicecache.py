#!/usr/bin/env python
"""vv_voicecache.py: encode each voice once, reuse it on every render.

Run the converter when a session starts or a reference voice changes, and save the converted voices; the
renderer never has to encode them again, barring a voice change.

What is cached: the acoustic tokenizer's MEAN latent for a voice, [frames, 64] bf16 (~29 KB per 30 s),
encoded from the voice ALONE at its exact length. Upstream encodes every voice of a request in one padded
batch, and padding changes the encoding (bf16-level everywhere, the last frame a lot), so upstream a
voice's conditioning depends on which voices share its batch. The cache gives each voice one
encoding: the one it gets when rendered alone. The per-request noise (mean + std*randn, 'gaussian',
fix_std 0.5) is still drawn at render time from the seeded generator, over a mean with upstream's
memory layout ([B,64,F] permuted: randn_like follows strides), so the draw is the same as upstream's.
Key: sha256 of the voice as the model sees it (db-normalized, bf16, zero-filled to whole 3200-sample
frames). A changed voice file gets a new key, so a stale entry is never used. On a miss the voice is
encoded live alone, saved, and logged as MISS: a render never fails.

Converter (run at session start or after a voice changes; loads only the acoustic tokenizer):
    python -m vibevoice_turbo.vv_voicecache build [wav or dir ...]
    Each argument is a reference wav (any file name) or a directory of reference wavs. In a directory, this package's own
    convention applies: one folder per voice, holding that voice's clip as ref.wav, searched recursively, e.g.
        voices/alice/ref.wav
        voices/narrators/bob/ref.wav
    (other wav files in a directory are ignored; pass them as file arguments instead).
    No argument: the directory $VV_VOICE_DIR, else the current directory.
In the renderer, after the model loads:
    from vibevoice_turbo import vv_voicecache; vv_voicecache.install(model)
Cache dir: $VV_VOICECACHE (default ~/.cache/vibevoice_turbo/voicecache).
Model: $VV_MODEL (default vibevoice/VibeVoice-7B), used by the converter to load the processor and tokenizer weights.
VV_VOICECACHE_LIVE=1: never read or write the cache, encode each voice alone live (the parity reference).

install() re-implements the audio branch of VibeVoice's _process_speech_inputs (MIT, Copyright (c) 2025 Microsoft).
"""
import glob, hashlib, json, math, os, sys, time
import torch

CACHE = os.environ.get("VV_VOICECACHE", os.path.expanduser("~/.cache/vibevoice_turbo/voicecache"))
MODEL = os.environ.get("VV_MODEL", "vibevoice/VibeVoice-7B")
RATIO = 3200
_mem = {}          # key -> (mean on device, exact length)
STATS = {"hit": 0, "miss": 0, "live": 0}
LIVE_LENGTHS = None   # test hook: exact sample length of each voice row, in row order, for the LIVE reference


def key_of(row_bf16_cpu, n_frames):
    """row: 1-D bf16 waveform as the model receives it (may carry batch padding). n_frames: its valid frames."""
    want = n_frames * RATIO
    x = row_bf16_cpu[:want]
    if x.numel() < want:
        x = torch.cat([x, x.new_zeros(want - x.numel())])
    return hashlib.sha256(x.contiguous().view(torch.int16).numpy().tobytes()).hexdigest()[:32]


def _path(k):
    return os.path.join(CACHE, k + ".pt")


def _save(k, mean, length, src):
    os.makedirs(CACHE, exist_ok=True)
    tmp = _path(k) + f".tmp{os.getpid()}"
    torch.save({"mean": mean.detach().to("cpu").contiguous(), "frames": mean.shape[0], "length": length, "src": src,
                "model": MODEL, "built": time.strftime("%Y-%m-%d %H:%M:%S")}, tmp)
    os.replace(tmp, _path(k))


def _load(k, device):
    if k in _mem:
        return _mem[k]
    p = _path(k)
    if not os.path.exists(p):
        return None
    d = torch.load(p, map_location="cpu", weights_only=True)
    _mem[k] = (d["mean"].to(device), d["length"])
    return _mem[k]


@torch.no_grad()
def encode_one(tokenizer, wav_bf16_cpu, device, dtype):
    """Encode one voice alone at its exact length. Returns mean [frames, 64]; frames = ceil(len / 3200)."""
    n = math.ceil(wav_bf16_cpu.numel() / RATIO)
    mean = tokenizer.encode(wav_bf16_cpu.to(device=device, dtype=dtype).view(1, 1, -1)).mean[0]
    if mean.shape[0] != n:
        raise RuntimeError(f"encoder gave {mean.shape[0]} frames for {wav_bf16_cpu.numel()} samples, expected {n}")
    return mean


def _exact(row, n):
    """The voice inside a padded row: drop trailing exact zeros, but keep at least (n-1)*3200+1 samples so
    the frame count stays n. Exact for the batch's longest voice; for the others it also drops any digital
    silence the file itself ended with (the converter keeps it, so this is only the miss/LIVE path)."""
    x = row[: n * RATIO]
    nz = (x != 0).nonzero()
    end = int(nz[-1]) + 1 if nz.numel() else 1
    return x[: max(end, (n - 1) * RATIO + 1)]


def install(model):
    """Replace model._process_speech_inputs (audio path) with a cache lookup."""
    from vibevoice.modular.modular_vibevoice_tokenizer import VibeVoiceTokenizerEncoderOutput
    inner = model.model
    tok = inner.acoustic_tokenizer
    live = os.environ.get("VV_VOICECACHE_LIVE") == "1"

    @torch.no_grad()
    def process(speech_tensors, speech_masks, speech_type="audio"):
        if speech_type != "audio":
            raise NotImplementedError(speech_type)
        B, F = speech_masks.shape
        ns = speech_masks.sum(1).tolist()
        rows = speech_tensors.to("cpu", torch.bfloat16)
        means = []
        for i in range(B):
            n = int(ns[i])
            if live:
                STATS["live"] += 1
                w = rows[i][: LIVE_LENGTHS[i]] if LIVE_LENGTHS else _exact(rows[i], n)
                means.append(encode_one(tok, w, speech_tensors.device, speech_tensors.dtype)); continue
            k = key_of(rows[i], n); got = _load(k, speech_tensors.device)
            if got is None:
                STATS["miss"] += 1
                w = _exact(rows[i], n)
                m = encode_one(tok, w, speech_tensors.device, speech_tensors.dtype)
                _save(k, m, w.numel(), "live-miss"); _mem[k] = (m, w.numel())
                print(f"vv_voicecache MISS {k} ({n} frames): encoded live and saved; run the converter after voice changes", flush=True)
            else:
                STATS["hit"] += 1; m = got[0]
            means.append(m)
        D = means[0].shape[-1]
        mean = torch.zeros(B, D, F, device=speech_tensors.device, dtype=speech_tensors.dtype).permute(0, 2, 1)
        for i, m in enumerate(means):
            mean[i, : m.shape[0]] = m.to(mean.dtype)
        enc = VibeVoiceTokenizerEncoderOutput(mean=mean, std=tok.fix_std)
        from . import vv_fast; lat = vv_fast.row_sample(enc, tok)   # per-row voice noise when vv_fast._ROWGEN is set; else enc.sample() as upstream
        feats = (lat + inner.speech_bias_factor.to(lat.device)) * inner.speech_scaling_factor.to(lat.device)
        return feats, inner.acoustic_connector(feats)[speech_masks.cpu()]

    model._process_speech_inputs = process
    return model


def _load_tokenizer(device="cuda", dtype=torch.bfloat16):
    """Only the acoustic tokenizer of MODEL, from its safetensors shards."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from vibevoice.modular.configuration_vibevoice import VibeVoiceConfig
    from transformers import AutoModel
    import vibevoice.modular.modular_vibevoice_tokenizer  # registers the tokenizer classes  # noqa: F401
    d = snapshot_download(MODEL, local_files_only=True)
    cfg = VibeVoiceConfig.from_pretrained(d)
    tok = AutoModel.from_config(cfg.acoustic_tokenizer_config)
    idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
    pre = "model.acoustic_tokenizer."
    sd = {}
    for f in sorted({v for k, v in idx.items() if k.startswith(pre)}):
        with safe_open(os.path.join(d, f), "pt") as s:
            for k in s.keys():
                if k.startswith(pre):
                    sd[k[len(pre):]] = s.get_tensor(k)
    missing, unexpected = tok.load_state_dict(sd, strict=False)
    missing = [m for m in missing if not m.endswith("fix_std")]
    if missing or unexpected:
        raise RuntimeError(f"tokenizer weights: missing {missing[:5]} unexpected {unexpected[:5]}")
    return tok.to(device=device, dtype=dtype).eval()


def build(paths, tok=None, proc=None):
    from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor
    proc = proc or VibeVoiceProcessor.from_pretrained(MODEL)
    tok = tok or _load_tokenizer()
    dev = next(tok.parameters()).device
    out = {}
    for p in paths:
        wav = proc.audio_processor._load_audio_from_path(p)
        if proc.db_normalize and proc.audio_normalizer:
            wav = proc.audio_normalizer(wav)
        row = torch.tensor(wav, dtype=torch.float32).to(torch.bfloat16)
        n = math.ceil(row.numel() / RATIO); k = key_of(row, n)
        if os.path.exists(_path(k)) and torch.load(_path(k), map_location="cpu", weights_only=True).get("src") != "live-miss":
            out[p] = {"key": k, "frames": n, "status": "cached"}; continue   # a live-miss entry may be trimmed: rebuild it from the file
        _save(k, encode_one(tok, row, dev, torch.bfloat16), row.numel(), p)
        out[p] = {"key": k, "frames": n, "status": "built"}
    os.makedirs(CACHE, exist_ok=True)
    idx = os.path.join(CACHE, "index.json")
    old = json.load(open(idx)) if os.path.exists(idx) else {}
    old.update({p: dict(v, at=time.strftime("%Y-%m-%d %H:%M:%S")) for p, v in out.items()})
    json.dump(old, open(idx + ".tmp", "w"), indent=1); os.replace(idx + ".tmp", idx)
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] != "build":
        sys.exit(__doc__)
    args = sys.argv[2:] or [os.environ.get("VV_VOICE_DIR", ".")]
    paths = []
    for a in args:
        paths += sorted(glob.glob(os.path.join(a, "**", "ref.wav"), recursive=True)) if os.path.isdir(a) else [a]  # a directory: <voice>/ref.wav at any depth (see the module docstring)
    t = time.time(); r = build(paths)
    built = sum(v["status"] == "built" for v in r.values())
    print(f"vv_voicecache: {len(r)} voices, {built} built, {len(r) - built} already cached, {time.time() - t:.1f}s -> {CACHE}")
