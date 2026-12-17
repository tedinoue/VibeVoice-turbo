"""vv_fast.py: VibeVoice speedups applied to a loaded model in place.

few_row_head(model, tokenizer): the LM head scores the whole vocabulary (~152k rows, 1.09 GB read per
  forward, positive AND negative pass), but generate() masks every token except speech_start /
  speech_end / speech_diffusion / eos (/ bos) before choosing (VibeVoiceTokenConstraintProcessor), and the
  negative pass never reads its logits at all (only last_hidden_state). This computes only those rows
  and returns a full-width tensor with -inf elsewhere, so every caller sees the same shape and the same
  choice. Undo: restore(model).

merged_pass(model, slab=False): the CFG positive and negative LM passes share one read of the weights per
  step; slab=True also installs SlabCache (preallocated KV). Undo: unmerge(model). Its generate() also computes the diffusion
  tables once (_sample_rows), samples per-row tokens with no host sync (row_multinomial), and keeps the loop's bookkeeping in host
  lists (one device-to-host copy for the tokens per step).
gqa_attention(on=True): GQA-folded decode attention, process-wide. Undo: gqa_attention(False).
fused_norms(model): every RMSNorm through torch.nn.functional.rms_norm. Undo: fused_norms(model, False).
fuse_projections(model): q/k/v and gate/up as one GEMM each in the merged pass.
weights(model, mode="auto"): standard (w8_weights: FP8 per channel, LLM + head trunk, Triton; the bf16 weights are freed) | best (bf16) | auto
  (standard where w8_supported() says the GPU can run the 8-bit kernel, best otherwise). Returns (mode applied, linears changed, reason).

Parts of this file adapt upstream code: the anchored edits patch VibeVoice's own generate() source
(MIT, Copyright (c) 2025 Microsoft); _sample_rows and row_sample follow VibeVoice's sample_speech_tokens and
VibeVoiceTokenizerEncoderOutput.sample; _dual_forward follows transformers' Qwen2 decoder-layer and attention
forward, _gqa_sdpa its sdpa_attention_forward, and SlabCache its DynamicCache.update/crop (transformers
4.51.3, Apache-2.0, Copyright The HuggingFace Team). See NOTICE.
"""
import torch
import torch.nn.functional as F


class FewRowHead(torch.nn.Module):
    def __init__(self, full, ids):
        super().__init__()
        self.full = full
        self.register_buffer("ids", torch.tensor(sorted(set(ids)), device=full.weight.device), persistent=False)
        self.register_buffer("w", full.weight.detach()[self.ids].clone(), persistent=False)
        self.V = full.weight.shape[0]

    def forward(self, h):
        out = h.new_full((*h.shape[:-1], self.V), float("-inf"))
        out[..., self.ids] = F.linear(h, self.w)
        return out


def valid_ids(tok):
    ids = [tok.speech_start_id, tok.speech_end_id, tok.speech_diffusion_id, tok.eos_token_id]
    if getattr(tok, "bos_token_id", None) is not None:
        ids.append(tok.bos_token_id)
    return ids


def few_row_head(model, tok):
    if not isinstance(model.lm_head, FewRowHead):
        model.lm_head = FewRowHead(model.lm_head, valid_ids(tok))
    return model


def restore(model):
    if isinstance(model.lm_head, FewRowHead):
        model.lm_head = model.lm_head.full
    return model


# ---------------------------------------------------------------------------------------------------------
# fused_norms(model): every RMSNorm in the model (the LLM's Qwen2RMSNorm, the prediction head's and the tokenizers') runs as 8 separate
# kernels: to fp32, pow, mean, add eps, rsqrt, mul, back to the input dtype, mul by the weight (S0, 7B batch 8: 1577 of ~4550 kernel
# launches per step). torch.nn.functional.rms_norm does the middle six in one kernel on CUDA. The cast to fp32 before it and the
# cast back plus the weight multiply after it are kept, so each norm computes what upstream computes, in the same order and dtypes;
# only the reduction inside the fused kernel may round differently (measured in tests/test_bundle.py, part "norm").
# Undo: fused_norms(model, False).
# ---------------------------------------------------------------------------------------------------------
def _rms_qwen2(self, x):          # transformers' Qwen2RMSNorm.forward
    return self.weight * F.rms_norm(x.to(torch.float32), (x.shape[-1],), None, self.variance_epsilon).to(x.dtype)


def _rms_vv(self, x):             # VibeVoice's RMSNorm.forward (prediction head and tokenizers)
    y = F.rms_norm(x.float(), (x.shape[-1],), None, self.eps).type_as(x)
    return y * self.weight if self.weight is not None else y


def _rms_vv_conv(self, x):        # VibeVoice's ConvRMSNorm.forward, native path (channels moved last and back)
    return _rms_vv(self, x.transpose(1, 2)).transpose(1, 2)


def _norm_kinds():
    from transformers.models.qwen2.modeling_qwen2 import Qwen2RMSNorm
    from vibevoice.modular import modular_vibevoice_diffusion_head as DH, modular_vibevoice_tokenizer as TK
    # ConvRMSNorm first: it subclasses the tokenizer's RMSNorm. Its apex branch (fused_rms_norm_affine) is left alone.
    return [(TK.ConvRMSNorm, _rms_vv_conv, lambda m: not (TK.APEX_AVAILABLE and m.elementwise_affine)),
            (TK.RMSNorm, _rms_vv, None), (DH.RMSNorm, _rms_vv, None), (Qwen2RMSNorm, _rms_qwen2, None)]


def fused_norms(model, on=True):
    """Swap the forward of every RMSNorm module whose forward is still upstream's own (an instance patch is left alone)."""
    kinds = _norm_kinds(); n = 0
    for m in model.modules():
        for cls, fn, ok in kinds:
            if type(m) is cls:
                if on and "forward" not in m.__dict__ and (ok is None or ok(m)):
                    m.forward = types.MethodType(fn, m); m._vv_norm = True; n += 1
                elif not on and getattr(m, "_vv_norm", False):
                    del m.forward; del m._vv_norm; n += 1
                break
    return n


# ---------------------------------------------------------------------------------------------------------
# merged_pass(model): the CFG positive and negative LM passes share ONE read of the weights per step.
# Upstream runs two full 7B forwards per speech frame (positive, then negative), each reading ~14 GB of
# weights. Here every decoder layer runs its projections, MLP and norms once over [pos; neg] stacked on the
# batch axis; attention and the KV caches stay separate per side, so both caches keep upstream's layout and
# its in-place edits (speech_start reset, non-diffusion correction) apply unchanged.
# The negative pass is needed only on steps whose positive output chose a diffusion token, and upstream
# applies the speech_start reset BEFORE the negative forward. So the merged step runs the negative pass
# speculatively, then either commits it (some row diffuses: the reset targets the pre-append slot, -2) or
# rolls it back (no row diffuses: crop the cache, reset at -1 as upstream).
# The first negative forward (empty cache) and the prefill step run upstream's way.
# generate() is upstream's own source with anchored text edits (_EDITS); an anchor that moved raises, never guesses.
# ---------------------------------------------------------------------------------------------------------
import inspect, sys, textwrap, types

DEBUG_STEPS = None   # test hook: a list; each merged step appends (max|dpos|, max|dneg|) vs separate forwards
EXACT_DUAL = False   # test hook: run the two passes separately inside the merged loop, so only the commit /
                     # rollback / reset bookkeeping differs from upstream: the output must then be bit-identical


def _dual_forward(model, pin, nin):
    import copy
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, eager_attention_forward
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from vibevoice.modular.modeling_vibevoice_inference import VibeVoiceCausalLMOutputWithPast
    if EXACT_DUAL:
        po = model(**pin, logits_to_keep=1, return_dict=True, output_attentions=False, output_hidden_states=False)
        no = model(**nin, logits_to_keep=0, return_dict=True, output_attentions=False, output_hidden_states=False)
        return po, no
    lm = model.model.language_model
    cfg = lm.config
    attn_fn = eager_attention_forward if cfg._attn_implementation == "eager" else ALL_ATTENTION_FUNCTIONS[cfg._attn_implementation]
    ref = None
    if DEBUG_STEPS is not None:
        cp_in = lambda d: {k: (copy.deepcopy(v) if k == "past_key_values" else v) for k, v in d.items()}
        rp = model(**cp_in(pin), logits_to_keep=1, return_dict=True, output_attentions=False, output_hidden_states=False)
        rn = model(**cp_in(nin), logits_to_keep=0, return_dict=True, output_attentions=False, output_hidden_states=False)
        ref = (rp.last_hidden_state, rn.last_hidden_state)
    sides = []
    for d in (pin, nin):
        emb = d.get("inputs_embeds")
        if emb is None:
            emb = model.model.get_input_embeddings()(d["input_ids"])
        pkv = d["past_key_values"]
        cp = d.get("cache_position")
        if cp is None:
            s = pkv.get_seq_length(); cp = torch.arange(s, s + emb.shape[1], device=emb.device)
        pid = d.get("position_ids")
        if pid is None:
            pid = cp.unsqueeze(0)
        mask = lm._update_causal_mask(d.get("attention_mask"), emb, cp, pkv, False)
        sides.append((emb, pkv, cp, pid, mask, lm.rotary_emb(emb, pid)))
    if sides[0][0].shape[1:] != sides[1][0].shape[1:]:
        raise RuntimeError(f"merged pass needs equal step shapes, got {tuple(sides[0][0].shape)} vs {tuple(sides[1][0].shape)}")
    B = sides[0][0].shape[0]
    h = torch.cat([sides[0][0], sides[1][0]], 0)
    for layer in lm.layers[: cfg.num_hidden_layers]:
        at = layer.self_attn
        sw = cfg.sliding_window if (cfg.use_sliding_window and getattr(cfg, "sliding_window", None) is not None
                                    and at.layer_idx >= cfg.max_window_layers) else None
        res = h; x = layer.input_layernorm(h)
        fq = getattr(at, "_vv_qkv", None)   # fuse_projections: q, k and v from one GEMM
        q, k, v = F.linear(x, fq[0], fq[1]).split(fq[2], -1) if fq is not None else (at.q_proj(x), at.k_proj(x), at.v_proj(x))
        outs = []
        for j, (emb, pkv, cp, pid, mask, (cos, sin)) in enumerate(sides):
            sl = slice(0, B) if j == 0 else slice(B, 2 * B)
            ishape = x[sl].shape[:-1]; hs = (*ishape, -1, at.head_dim)
            qs, ks = apply_rotary_pos_emb(q[sl].view(hs).transpose(1, 2), k[sl].view(hs).transpose(1, 2), cos, sin)
            ks, vs = pkv.update(ks, v[sl].view(hs).transpose(1, 2), at.layer_idx, {"sin": sin, "cos": cos, "cache_position": cp})
            o, _ = attn_fn(at, qs, ks, vs, mask, dropout=0.0, scaling=at.scaling, sliding_window=sw,
                           position_ids=pid, output_attentions=False, use_cache=True, cache_position=cp)
            outs.append(o.reshape(*ishape, -1).contiguous())
        h = res + at.o_proj(torch.cat(outs, 0))
        res = h; y = layer.post_attention_layernorm(h); mlp = layer.mlp; fg = getattr(mlp, "_vv_gu", None)
        if fg is not None:                   # fuse_projections: gate and up from one GEMM (Qwen2MLP.forward otherwise)
            g_, u_ = F.linear(y, fg[0], fg[1]).split(fg[2], -1); h = res + mlp.down_proj(mlp.act_fn(g_) * u_)
        else:
            h = res + mlp(y)
    h = lm.norm(h)
    hp, hn = h[:B], h[B:]
    if ref is not None:
        DEBUG_STEPS.append((float((hp - ref[0]).abs().max()), float((hn - ref[1]).abs().max()), float(ref[0].abs().max())))
    po = VibeVoiceCausalLMOutputWithPast(logits=model.lm_head(hp[:, -1:, :]), past_key_values=sides[0][1], last_hidden_state=hp)
    no = VibeVoiceCausalLMOutputWithPast(logits=None, past_key_values=sides[1][1], last_hidden_state=hn)
    return po, no


def _fuse(lins):
    """One weight (and bias) for several Linear layers that read the same input, stacked on the output axis. Each layer's weight
    becomes a view into it, so the model holds one copy and every other caller of those layers sees the same values."""
    if len({l.bias is None for l in lins}) != 1:
        raise RuntimeError("fuse_projections: the layers must all have a bias or all have none")
    W = torch.cat([l.weight.data for l in lins], 0)
    b = None if lins[0].bias is None else torch.cat([l.bias.data for l in lins], 0)
    sizes, o = [], 0
    for l in lins:
        k = l.weight.shape[0]
        l.weight = torch.nn.Parameter(W[o: o + k], requires_grad=False)
        if b is not None:
            l.bias = torch.nn.Parameter(b[o: o + k], requires_grad=False)
        sizes.append(k); o += k
    return W, b, sizes


def fuse_projections(model):
    """merged pass: q, k, v in one GEMM and gate, up in one GEMM per decoder layer (3 -> 1 and 2 -> 1 launches, the input read once).
    Used by _dual_forward only; the weights are shared with the original layers (no extra memory once built). Measured in
    tests/test_bundle.py, part "fuse". The fused tensors are plain attributes of the modules, not parameters or buffers, so Module.to(),
    .cuda() and .half() do not move or convert them: call this after the model is on its final device and dtype, and do not move it afterwards."""
    for layer in model.model.language_model.layers:
        at, mlp = layer.self_attn, layer.mlp
        if hasattr(at.q_proj, "w_fp8"):
            raise RuntimeError("fuse_projections: the 8-bit weights are on (w8_weights); the fused GEMMs need bf16 weights")
        if getattr(at, "_vv_qkv", None) is None:
            at._vv_qkv = _fuse([at.q_proj, at.k_proj, at.v_proj])
        if getattr(mlp, "_vv_gu", None) is None:
            mlp._vv_gu = _fuse([mlp.gate_proj, mlp.up_proj])
    return model


def w8_supported(device=None, model=None):
    """(ok, why): can the 8-bit kernel run here? Needs triton, an NVIDIA CUDA build of PyTorch (not ROCm), a CUDA device whose Triton target
    supports FP8 e4m3 (compute capability 8.9 or newer: Triton's NVIDIA backend adds "fp8e4nv" to the supported fp8 dtypes only when the
    capability is at least 89) and, when a model is given, bf16 weights (the kernel's activations are bf16; w8_weights does not convert)."""
    try:
        import triton  # noqa: F401
    except ImportError:
        return False, "triton is not installed; standard needs it (it ships with PyTorch on Linux)"
    if getattr(torch.version, "hip", None):
        return False, "this PyTorch is a ROCm build; the 8-bit kernel is written for NVIDIA GPUs"
    if not torch.cuda.is_available():
        return False, "no CUDA GPU"
    if device is not None and torch.device(device).type != "cuda":
        return False, f"the model is on {torch.device(device).type}, not on a CUDA GPU"
    if model is not None:
        dt = next(model.parameters()).dtype
        if dt != torch.bfloat16:
            return False, f"the model's weights are {str(dt).replace('torch.', '')}; standard needs bfloat16 (load with torch_dtype=torch.bfloat16)"
    cc = torch.cuda.get_device_capability(device)
    if cc < (8, 9):
        return False, f"GPU compute capability {cc[0]}.{cc[1]} lacks FP8 e4m3 in Triton; standard needs 8.9 or newer"
    return True, f"GPU compute capability {cc[0]}.{cc[1]} supports FP8 e4m3"


def w8_weights(model, head=True):
    """FP8 (e4m3, per output channel, bf16 activations, fp32 accumulation) weights for the 196 LLM linears and, with head=True, the 16 trunk
    linears of the diffusion head (per layer: adaLN, gate, up, down), through the W8A16 split-K Triton kernel in vv_w8w4.py (Gemini; flat
    from 1 to 16 rows on the GB10; calls of 128 rows or more dequantize that layer to bf16 and use cuBLAS). The bf16 weights are freed.
    The head's input and condition projections, timestep embedder and final layer stay bf16, and so do the LM head, embeddings and
    tokenizers. Needs triton, an NVIDIA GPU with FP8 e4m3 in Triton (compute capability 8.9 or newer) and bf16 weights (w8_supported()), else it raises before changing
    anything. No undo (reload the model). Refused after fuse_projections. Returns (llm, head) counts."""
    try:
        from vibevoice_turbo import vv_w8w4
    except ImportError as e:
        raise ImportError("standard weights need triton (it ships with PyTorch on Linux); it could not be imported. "
                          "Use --weights best (settings.WEIGHTS = \"best\") to run in bf16 without it.") from e
    ok, why = w8_supported(next(model.parameters()).device, model)
    if not ok:
        raise RuntimeError(f"standard weights cannot run here (they need an NVIDIA GPU with FP8 e4m3 support in Triton, compute capability 8.9 or newer, and a bf16 model): {why}. "
                           "Use --weights best (settings.WEIGHTS = \"best\") to run in bf16.")
    lm = model.model.language_model; layers = lm.layers
    if any(getattr(L.self_attn, "_vv_qkv", None) is not None or getattr(L.mlp, "_vv_gu", None) is not None for L in layers):
        raise RuntimeError("w8_weights: fuse_projections is on (its fused GEMMs read bf16 weights and would skip the 8-bit kernel)")
    if hasattr(layers[0].self_attn.q_proj, "w_fp8"):
        raise RuntimeError("w8_weights: already on")
    n_llm = vv_w8w4.replace_linears(layers, mode="w8a16", group_size=0)
    n_head = sum(vv_w8w4.replace_linears(L, mode="w8a16", group_size=0) for L in model.model.prediction_head.layers) if head else 0
    vv_w8w4.reserve_splitk_workspace(max_split_k=8, max_m=16, max_n=37888, device=next(model.parameters()).device)
    return n_llm, n_head


WEIGHT_MODES = ("auto", "standard", "best")


def weights(model, mode="auto"):
    """Weight precision, one load-time choice: "standard" = 8-bit (w8_weights: LLM and head trunk, FP8 per channel, Triton; the bf16 weights
    are freed), "best" = bf16 (as loaded), "auto" = standard where w8_supported() says the GPU can run it, best otherwise. An explicit
    "standard" on a GPU that cannot run it raises. Returns (mode applied, linears changed, reason); the reason is w8_supported()'s text for auto."""
    if mode not in WEIGHT_MODES:
        raise ValueError(f"weights: {mode!r} is not one of {WEIGHT_MODES}")
    why = ""
    if mode == "auto":
        ok, why = w8_supported(next(model.parameters()).device, model)
        mode = "standard" if ok else "best"
    return mode, (sum(w8_weights(model)) if mode == "standard" else 0), why


_FWD = """            # Forward pass through the model
            outputs = self(
                **model_inputs, **prefill_inputs, logits_to_keep=1, return_dict=True, output_attentions=False, output_hidden_states=False,
            )
"""
_FWD_NEW = """            # Forward pass through the model (vv_fast merged: positive + speculative negative share the weights)
            _npkv = negative_model_kwargs.get('past_key_values')
            _merged = (kwargs.get('refresh_negative', True) and prefill_inputs.get('inputs_embeds') is not None
                       and _npkv is not None and _npkv.get_seq_length() > 0)
            if _merged:
                _neg_len = _npkv.get_seq_length()
                negative_model_inputs = self.prepare_inputs_for_generation(negative_input_ids, **negative_model_kwargs)
                if negative_model_inputs['inputs_embeds'] is None and inputs_embeds is not None:
                    negative_model_inputs['inputs_embeds'] = inputs_embeds
                    negative_model_inputs['input_ids'] = None
                outputs, _spec_neg = _dual_forward(self, {**model_inputs, **prefill_inputs}, negative_model_inputs)
            else:
                outputs = self(
                    **model_inputs, **prefill_inputs, logits_to_keep=1, return_dict=True, output_attentions=False, output_hidden_states=False,
                )
"""
_BEGIN = "            # speech_begin\n"
_BEGIN_NEW = """            # vv_fast merged: commit the speculative negative pass if any row diffuses, else roll it back
            _ro = -1
            if _merged:
                if any(_t == generation_config.speech_diffusion_id and not _f for _t, _f in zip(_nt, _fh)):   # vv_fast: host lists
                    negative_outputs = _spec_neg
                    negative_model_kwargs = self._update_model_kwargs_for_generation(
                        negative_outputs, negative_model_kwargs, is_encoder_decoder=False,
                    )
                    negative_input_ids = torch.cat([negative_input_ids, next_tokens[:, None]], dim=-1)
                    _ro = -2
                else:
                    negative_model_kwargs['past_key_values'].crop(_neg_len)
            # speech_begin
"""
_EDITS = [
    (_FWD, _FWD_NEW),
    (_BEGIN, _BEGIN_NEW),
    ("""                    negative_model_kwargs['attention_mask'][sample_idx, :] = 0
                    negative_model_kwargs['attention_mask'][sample_idx, -1] = 1
""", """                    negative_model_kwargs['attention_mask'][sample_idx, : (None if _ro == -1 else -1)] = 0
                    negative_model_kwargs['attention_mask'][sample_idx, _ro] = 1
"""),
    ("""                        k_cache[sample_idx, :, -1, :] = k_cache[sample_idx, :, 0, :].clone()
                        v_cache[sample_idx, :, -1, :] = v_cache[sample_idx, :, 0, :].clone()
""", """                        k_cache[sample_idx, :, _ro, :] = k_cache[sample_idx, :, 0, :].clone()
                        v_cache[sample_idx, :, _ro, :] = v_cache[sample_idx, :, 0, :].clone()
"""),
    ("""                    negative_input_ids[sample_idx, -1] = generation_config.speech_start_id
""", """                    negative_input_ids[sample_idx, _ro] = generation_config.speech_start_id
"""),
    ("""            if diffusion_indices.numel() > 0:
                if kwargs.get('refresh_negative', True):
""", """            if diffusion_indices.numel() > 0:
                if kwargs.get('refresh_negative', True) and not _merged:
"""),
]
# Tail hold: some takes stop mid-word because the MODEL picks speech_end while the last frame is still loud. The streaming
# decoder holds nothing back (streamed == full decode, -61..-69 dB difference), and a silent frame appended after it only adds a
# cliff. So a row that picks speech_end with its last 20 ms over _TAIL[1] dB gets a speech_diffusion frame instead: at most
# _TAIL[0] in a row, 3*_TAIL[0] per call. -60 dB (rather than e.g. -40) because endings that faded only to -55..-40 dB still
# sound cut; the hold renders until the tail is almost silent. _TAIL[0] = 0 is upstream behaviour. Evidence: README, "Tail hold".
_TAIL = [6, -60.0]


def _tail_loud(chunk):
    x = chunk.reshape(-1)[-480:].float()
    return bool(20 * torch.log10(x.pow(2).mean().sqrt() + 1e-9) > _TAIL[1])


_EDITS.append(("""            next_tokens[finished_tags] = generation_config.eos_token_id
""", """            _nt = next_tokens.tolist()   # vv_fast: the step's one device-to-host copy; the bookkeeping below reads _nt and _fh
            _bad = [_r for _r in range(batch_size) if _nt[_r] < 0 and not _fh[_r]]   # vv_fast: row_multinomial's BAD_ROW mark, read from the same copy
            if _bad: raise RuntimeError(f"vv_fast: the token probabilities of row(s) {_bad} are not a distribution at step {step} (NaN, inf or no mass); no token can be sampled")
            if _TAIL[0] > 0:   # vv_fast tail hold: see vv_fast._TAIL
                try: _held
                except NameError: _held = [0] * batch_size; _held_n = [0] * batch_size; _held_log = []
                _se = [_r for _r in range(batch_size) if _nt[_r] == generation_config.speech_end_id and not _fh[_r]]
                for _r in range(batch_size):
                    if _held[_r] and _r not in _se: _held[_r] = 0
                for _r in _se:
                    if _held[_r] < _TAIL[0] and _held_n[_r] < 3 * _TAIL[0] and audio_chunks[_r] and _tail_loud(audio_chunks[_r][-1]):
                        next_tokens[_r] = generation_config.speech_diffusion_id; _nt[_r] = generation_config.speech_diffusion_id
                        _held[_r] += 1; _held_n[_r] += 1; _held_log.append((step, _r))
                _TAIL_LOG[:] = _held_log
            next_tokens.masked_fill_(finished_tags, generation_config.eos_token_id)   # vv_fast: as next_tokens[finished_tags] = eos, no sync
            _nt = [generation_config.eos_token_id if _f else _t for _t, _f in zip(_nt, _fh)]
"""))
_TAIL_LOG = []   # (step, row) of every held speech_end in the last generate call (for tests and reports)

# Per-row random streams, so that a single seed maps to a single result. Upstream draws every random number for the whole batch
# from the GLOBAL RNG: the diffusion noise (torch.randn over 2N rows, sample_speech_tokens), the token sampling (one
# torch.multinomial over the batch) and the voice-prompt noise (enc.sample over every voice in the batch). So a row's take depended
# on how many rows it shared a batch with and when they finished. With _ROWGEN[0] = [torch.Generator('cuda') per row] (the caller
# sets it, seeded from each job's own seed; see examples/serve.py), each row draws all three from its own generator, in its own
# order, so a job's random draws are the same at batch 1 or batch 4.
# vv_rollback snapshots the generator states: a batch rollback restores them for the rows that did not trigger it (they re-render
# what they had) and reseeds only the triggering row. _VOICE_ROWS[0]: the batch row of each voice sample, in processor order.
# None (the default) = upstream's global-RNG behaviour, unchanged. Numerics can still differ in the last bits between batch shapes
# (bf16 GEMM kernels), so "the same take" must be measured, not assumed.
_ROWGEN = [None]
_VOICE_ROWS = [None]


def _sample_rows(model, condition, neg_condition, cfg_scale, rows):
    """sample_speech_tokens with per-row noise (see _ROWGEN). Also steps the scheduler over the N used rows, not 2N: upstream draws
    and steps a second half of noise it never reads (each step takes speech[:N]); the solver is elementwise per row, so the N rows are
    the same computation. With _ROWGEN unset this is upstream's computation (global RNG, 2N rows), with the same tables below.
    rows: the diffusing batch rows, a list or a tensor.
    Efficiency (bit-identical; see _diff_tables): upstream calls set_timesteps on every frame and, on each of the 7 diffusion steps,
    copies the timestep to the GPU and rebuilds the embedder's frequency table on the CPU and copies it too (14 host-to-device copies per
    frame, each followed by a stream sync), and projects the condition again although it does not change between steps."""
    sch = model.model.noise_scheduler; head = model.model.prediction_head
    cond = torch.cat([condition, neg_condition], dim=0).to(head.device)
    D = model.config.acoustic_vae_dim; N = cond.shape[0] // 2
    if _ROWGEN[0] is None:   # upstream: 2N rows from the global (CPU) generator; the second half is stepped and never read
        speech = torch.randn(cond.shape[0], D).to(cond)
    else:
        rl = rows if isinstance(rows, list) else rows.tolist()
        speech = torch.cat([torch.randn(1, D, generator=_ROWGEN[0][r], device=cond.device, dtype=torch.float32) for r in rl]).to(cond)
    st, temb = _diff_tables(model, head, cond)
    _sch_reset(sch, st)
    plain = _plain_head(head); cproj = head.cond_proj(cond) if plain else None
    for k, t in enumerate(st[2]):
        half = speech[:N] if _ROWGEN[0] is None else speech
        combined = torch.cat([half, half], dim=0)
        if plain:   # VibeVoiceDiffusionHead.forward with the timestep embedding and the condition projection computed once
            x = head.noisy_images_proj(combined); c = cproj + temb[k]
            for layer in head.layers:
                x = layer(x, c)
            eps = head.final_layer(x, c)
        else:
            eps = head(combined, t.repeat(combined.shape[0]).to(combined), condition=cond)
        cond_eps, uncond_eps = torch.split(eps, len(eps) // 2, dim=0)
        g = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
        speech = sch.step(torch.cat([g, g], dim=0) if _ROWGEN[0] is None else g, t, speech).prev_sample
    return speech[:N] if _ROWGEN[0] is None else speech


_DIFF = {"sch": None, "head": None, "emb": {}}


def _diff_tables(model, head, like):
    """What every frame used to recompute, computed once: set_timesteps(S) (its timesteps and sigmas; nothing steps them in place),
    and, per number of rows, the head's timestep embeddings t_embedder(t.repeat(rows).to(like)) for each t: the same ops on the same
    inputs as inside the head's forward, so the same values. Rebuilt when the scheduler, the step count or the head changes."""
    sch = model.model.noise_scheduler; S = model.ddpm_inference_steps; st = _DIFF["sch"]
    if st is None or st[0] is not sch or st[1] != S:
        sch.set_timesteps(S); ts = sch.timesteps
        st = _DIFF["sch"] = (sch, S, ts, sch.sigmas, sch.num_inference_steps, len(set(ts.tolist())) == len(ts))
        _DIFF["emb"] = {}
    if _DIFF["head"] is not head:
        _DIFF["head"] = head; _DIFF["emb"] = {}
    key = (like.shape[0], like.dtype, like.device)
    e = _DIFF["emb"].get(key)
    if e is None:
        with torch.no_grad():
            e = _DIFF["emb"][key] = [head.t_embedder(t.repeat(like.shape[0]).to(like)) for t in st[2]]
    return st, e


def _sch_reset(sch, st):
    """The scheduler state set_timesteps(S) leaves, without recomputing it. With unique timesteps the first step's index is 0, which
    is what step() would find by searching for timesteps[0]; begin_index 0 skips that search."""
    _, _, ts, sig, n, uniq = st
    sch.timesteps, sch.sigmas, sch.num_inference_steps = ts, sig, n
    sch.model_outputs = [None] * sch.config.solver_order; sch.lower_order_nums = 0
    sch._step_index = None; sch._begin_index = 0 if uniq else None


def _plain_head(head):
    """True when the head's forward is upstream's own (no subclass override, instance patch or hook), so it can be inlined."""
    from vibevoice.modular.modular_vibevoice_diffusion_head import VibeVoiceDiffusionHead as _H
    return (type(head).forward is _H.forward and "forward" not in head.__dict__
            and not head._forward_hooks and not head._forward_pre_hooks)


def row_sample(enc, tok):
    """The voice-prompt noise per row (see _ROWGEN): enc.sample(dist_type='gaussian') drawn voice by voice from the generator of the
    row that voice belongs to. Same distribution as upstream (std = randn * fix_std/0.8 per voice, then mean + std * randn)."""
    G, vr = _ROWGEN[0], _VOICE_ROWS[0]
    if G is None or vr is None or len(vr) != enc.mean.shape[0] or tok.std_dist_type != "gaussian":
        return enc.sample(dist_type=tok.std_dist_type)[0]
    m = enc.mean; lat = torch.empty(m.shape, device=m.device, dtype=m.dtype); value = enc.std / 0.8
    for i in range(m.shape[0]):
        g = G[vr[i]]
        sd = torch.randn(1, generator=g, device=m.device, dtype=torch.float32).to(m.dtype) * value
        lat[i] = m[i] + sd * torch.randn(m[i].shape, generator=g, device=m.device, dtype=torch.float32).to(m.dtype)
    return lat

# The progress bar stays on, so callers that read its "Generating (active: n/m)" lines keep working. vv_rollback's step budget
# patches the tqdm branch too.
# Per-row random streams (_ROWGEN): token sampling and diffusion noise.
_EDITS.append(("""                next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)
""", """                if _ROWGEN[0] is not None:   # vv_fast: each row samples from its own generator (vv_fast.row_multinomial)
                    next_tokens = _vv_fast.row_multinomial(probs, _ROWGEN[0])
                else:
                    next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)
"""))


def row_multinomial(probs, gens):
    """One token per row of probs [B, V], row i drawn with its own generator gens[i], from the same distribution as
    torch.multinomial(probs[i:i+1], 1, generator=gens[i]) (a different draw for a given seed: inverse CDF, not that call's exponential
    race). Row i picks the first token whose cumulative probability exceeds u_i * (row total), u_i ~ U[0, 1) in float32 from gens[i];
    cumulative sums in float32, the precision torch.multinomial samples in (float64 measured 2x slower at batch 4 on GB10). A token with
    probability 0 is never picked (the cumulative sum does not rise there; if rounding puts u_i * total at the total, the last token
    with probability > 0 is taken).
    A row that is not a distribution (its total is NaN, inf, zero or negative: a NaN or inf anywhere in the row makes the total so)
    gets BAD_ROW instead of a token. torch.multinomial raises for such a row; here the search would return an index past the
    vocabulary (NaN) or token 0 (no mass), and an index past the vocabulary is a device-side assert at the next embedding lookup. The
    mark stays on the GPU; the generate loop reads it from the one host copy of the tokens it already makes each step and raises for
    an unfinished row. A caller outside that loop has to check for BAD_ROW itself. A negative entry inside a row with a positive
    total is not checked (softmax cannot produce one).
    Efficiency: torch.multinomial checks its input with two .item() calls (two host syncs) and draws one exponential per vocabulary
    entry (~152k), once per row. Here: one 1-element draw per row (each generator is its own stream, so one launch each), then one
    batched cumsum + searchsorted, with no host sync."""
    u = torch.cat([torch.rand(1, generator=g, device=probs.device, dtype=torch.float32) for g in gens[: probs.shape[0]]])
    cdf = probs.to(torch.float32).cumsum(-1); tot = cdf[:, -1:].contiguous()
    idx = torch.searchsorted(cdf, u.unsqueeze(1) * tot, right=True)
    last = torch.searchsorted(cdf, tot, right=False)   # the first index reaching the total = the last token with probability > 0
    ok = torch.isfinite(tot) & (tot > 0)
    return torch.minimum(idx, last).masked_fill(~ok, BAD_ROW).squeeze(1)


BAD_ROW = -1   # row_multinomial's mark for a row it could not sample
_EDITS.append(("""                speech_latent = self.sample_speech_tokens(
                    positive_condition,
                    negative_condition,
                    cfg_scale=cfg_scale,
                ).unsqueeze(1)
""", """                speech_latent = _sample_rows(self, positive_condition, negative_condition, cfg_scale, _dl).unsqueeze(1)
"""))
# A row still running when the loop runs out of steps hit the step cap too, but upstream never flags it (inside
# range(max_steps) the longest row cannot satisfy step >= max_step_per_sample). Flag every unfinished row, so the caller can see it.
_EDITS.append(("""            reach_max_step_sample=reach_max_step_sample,
""", """            reach_max_step_sample=reach_max_step_sample | ~finished_tags,   # vv_fast: a row the loop ran out on hit the cap too
"""))

# Efficiency: two per-row GPU->CPU syncs per row per frame in upstream's audio-chunk loop (.item(), bool(tensor)).
_EDITS.append(("""                for i, sample_idx in enumerate(diffusion_indices):
                    idx = sample_idx.item()
                    # Only append audio chunk if the sample is not finished
                    if not finished_tags[idx]:
                        audio_chunks[idx].append(audio_chunk[i])
""", """                for i, idx in enumerate(_dl):   # vv_fast: host lists, no sync
                    # Only append audio chunk if the sample is not finished
                    if not _fh[idx]:
                        audio_chunks[idx].append(audio_chunk[i])
"""))

# Host bookkeeping (vv_fast). Upstream's loop asks the GPU a yes/no question a dozen times per step (finished_tags.all(), .any(),
# .nonzero(), boolean-mask indexing, .item(), .tolist()), and each one waits for the GPU to finish everything queued before it, so
# the CPU never runs ahead. Here the loop reads finished_tags once at the top of the step (the guard hook may have changed it) into
# _fh, and next_tokens once after sampling into _nt, keeps both current on the host as it marks rows finished, and builds every
# index list from them. Index tensors the loop still needs on the GPU are copied there without a sync (_dev_index); index lists the
# loop only counts or lists stay host lists (_L). max_step_per_sample moves to the host once per call. Values and order of every
# operation on the model's tensors are unchanged (tests/test_bundle_parity.py checks the audio bit for bit).
_EDITS.append(("""        reach_max_step_sample = torch.zeros(batch_size, dtype=torch.bool, device=device)
""", """        reach_max_step_sample = torch.zeros(batch_size, dtype=torch.bool, device=device)
        max_step_per_sample = max_step_per_sample.cpu()   # vv_fast: compared with the step on the host (no sync per step)
"""))
_EDITS.append(("""            if finished_tags.all():
""", """            _fh = finished_tags.tolist()   # vv_fast: the host copy of finished_tags for this step (one sync)
            if all(_fh):
"""))
_EDITS.append(("""                active_samples = (~finished_tags).sum().item()
""", """                active_samples = _fh.count(False)
"""))
_EDITS.append(("""            if (next_tokens == generation_config.eos_token_id).any():
                eos_indices = (next_tokens == generation_config.eos_token_id).nonzero(as_tuple=False).squeeze(1)
                # Only print for samples that are newly finished (not already marked as finished)
                new_eos_indices = eos_indices[~finished_tags[eos_indices]]
                if new_eos_indices.numel() > 0:
                    finished_tags[new_eos_indices] = True
                    if verbose:
                        print(f"Samples {new_eos_indices.tolist()} reached EOS token at step {step + 1}.", flush=True)
                    if audio_streamer is not None:
                        audio_streamer.end(new_eos_indices)
""", """            _ne = [_r for _r in range(batch_size) if _nt[_r] == generation_config.eos_token_id and not _fh[_r]]   # vv_fast: host lists
            if _ne:
                for _r in _ne:
                    finished_tags[_r] = True; _fh[_r] = True
                if verbose:
                    print(f"Samples {_ne} reached EOS token at step {step + 1}.", flush=True)
                if audio_streamer is not None:
                    audio_streamer.end(torch.tensor(_ne, device=device))
"""))
_EDITS.append(("""            new_max_length_indices = torch.nonzero(max_length_reached & ~finished_tags, as_tuple=False).squeeze(1)
            if new_max_length_indices.numel() > 0:
                finished_tags[new_max_length_indices] = True
                reach_max_step_sample[new_max_length_indices] = True
                if verbose:
                    print(f"Samples {new_max_length_indices.tolist()} reached max generation length at step {step + 1}.", flush=True)
                if audio_streamer is not None:
                    audio_streamer.end(new_max_length_indices)
""", """            _ml = max_length_reached.tolist()   # vv_fast: a host tensor (max_step_per_sample is on the host)
            _nm = [_r for _r in range(batch_size) if _ml[_r] and not _fh[_r]]
            if _nm:
                for _r in _nm:
                    finished_tags[_r] = True; reach_max_step_sample[_r] = True; _fh[_r] = True
                if verbose:
                    print(f"Samples {_nm} reached max generation length at step {step + 1}.", flush=True)
                if audio_streamer is not None:
                    audio_streamer.end(torch.tensor(_nm, device=device))
"""))
_EDITS.append(("""            diffusion_end_indices = (next_tokens == generation_config.speech_end_id).nonzero(as_tuple=False).squeeze(1)
""", """            diffusion_end_indices = _vv_fast._L([_r for _r in range(batch_size) if _nt[_r] == generation_config.speech_end_id])   # vv_fast: host list
"""))
_EDITS.append(("""            diffusion_start_indices = torch.arange(batch_size, device=device)[~finished_tags & (next_tokens == generation_config.speech_start_id)]
""", """            diffusion_start_indices = _vv_fast._L([_r for _r in range(batch_size) if _nt[_r] == generation_config.speech_start_id and not _fh[_r]])   # vv_fast: host list
"""))
_EDITS.append(("""            diffusion_indices = torch.arange(batch_size, device=device)[~finished_tags & (next_tokens == generation_config.speech_diffusion_id)]
""", """            _dl = [_r for _r in range(batch_size) if _nt[_r] == generation_config.speech_diffusion_id and not _fh[_r]]   # vv_fast: host list
            diffusion_indices = _vv_fast._dev_index(_dl, device)
"""))
_EDITS.append(("""                if non_diffusion_mask.any():
""", """                if any(_t != generation_config.speech_diffusion_id and not _f for _t, _f in zip(_nt, _fh)):   # vv_fast: host lists
"""))
# On a step where some rows diffuse and others do not, upstream lists the non-diffusing rows and their start indices in every
# layer of the negative-cache correction (28 syncs per such step on a 28-layer model): list them once.
_EDITS.append(("""                    non_diffusion_indices = torch.arange(batch_size, device=device)[non_diffusion_mask]
                    start_indices = correct_cnt[non_diffusion_indices]
""", """                    _ndl = [_r for _r in range(batch_size) if _nt[_r] != generation_config.speech_diffusion_id and not _fh[_r]]   # vv_fast
                    non_diffusion_indices = _vv_fast._dev_index(_ndl, device, memo=False)
                    start_indices = correct_cnt[non_diffusion_indices]
                    _sil = start_indices.tolist()   # vv_fast: one sync on such a step, not one per layer
"""))
_EDITS.append(("""                    for i, (sample_idx, start_idx) in enumerate(zip(non_diffusion_indices.tolist(), start_indices.tolist())):
""", """                    for i, (sample_idx, start_idx) in enumerate(zip(_ndl, _sil)):
"""))
_EDITS.append(("""
                        for sample_idx, start_idx in zip(non_diffusion_indices.tolist(), start_indices.tolist()):
""", """
                        for sample_idx, start_idx in zip(_ndl, _sil):
"""))
_EDITS.append(("""
                    for sample_idx, start_idx in zip(non_diffusion_indices.tolist(), start_indices.tolist()):
""", """
                    for sample_idx, start_idx in zip(_ndl, _sil):
"""))


class _L(list):
    """A host list standing in for an index tensor that the loop only lists or counts (.tolist(), .numel())."""
    def tolist(self): return list(self)
    def numel(self): return len(self)


_MEMO = [None, None]   # stream_cache_lists: the last index tensor seen and its list


def _dev_index(lst, device, memo=True):
    """A long index tensor on `device` built from a host list with no sync (pinned memory, non-blocking copy), registered with
    stream_cache_lists' memo (memo=True: the diffusion indices) so the tokenizers' .tolist() of it is free."""
    t = torch.tensor(lst, dtype=torch.long)
    if torch.device(device).type == "cuda":
        t = t.pin_memory().to(device, non_blocking=True)
    if memo:
        _MEMO[0], _MEMO[1] = t, _L(lst)
    return t


def stream_cache_lists():
    """Efficiency: VibeVoiceTokenizerStreamingCache.get/set call sample_indices.tolist() on a CUDA tensor in every
    streaming conv layer of both tokenizers (~136 device syncs per frame). The same index tensor is passed to every layer of one
    decode/encode call, so its list is computed once and reused while that same tensor object comes back. Values are unchanged."""
    from vibevoice.modular import modular_vibevoice_tokenizer as T
    C = T.VibeVoiceTokenizerStreamingCache
    if getattr(C, "_vv_lists", False):
        return
    memo = _MEMO

    def lst(t):
        if torch.is_tensor(t):
            if memo[0] is not t: memo[0], memo[1] = t, _L(t.tolist())
            return memo[1]
        return t
    og, os_, oz = C.get, C.set, C.set_to_zero
    C.get = lambda self, layer_id, sample_indices: og(self, layer_id, lst(sample_indices))
    C.set = lambda self, layer_id, sample_indices, states: os_(self, layer_id, lst(sample_indices), states)
    C.set_to_zero = lambda self, sample_indices: oz(self, lst(sample_indices))
    C._vv_lists = True

_merged_generate = None


def _build_merged_generate():
    global _merged_generate
    if _merged_generate is not None:
        return _merged_generate
    import vibevoice.modular.modeling_vibevoice_inference as M
    M._vv_fast = sys.modules[__name__]   # the edited source calls helpers as _vv_fast.name; vv_rollback.build copies vars(M) after this
    src = textwrap.dedent(inspect.getsource(M.VibeVoiceForConditionalGenerationInference.generate))
    for old, new in _EDITS:
        k = src.count(_undent(old))
        if k != 1:
            raise RuntimeError(f"vv_fast.merged_pass: upstream generate() changed; anchor found {k}x:\n{old[:200]}")
        src = src.replace(_undent(old), _undent(new))
    g = dict(vars(M)); g.update(_dual_forward=_dual_forward, _SLAB=_SLAB, SlabCache=SlabCache, _DynamicCache=_DynamicCache, _TAIL=_TAIL, _tail_loud=_tail_loud, _TAIL_LOG=_TAIL_LOG,
             _ROWGEN=_ROWGEN, _sample_rows=_sample_rows)
    exec(compile(src, "<vv_fast merged generate>", "exec"), g)
    _merged_generate = g["generate"]
    return _merged_generate


def _undent(s):
    """Anchors are written at the method's 8-space body indent; getsource+dedent leaves the body at 4."""
    return "".join(l[4:] if l.startswith("    ") else l for l in s.splitlines(True))


def merged_pass(model, slab=False):
    _SLAB[0] = slab
    stream_cache_lists()   # one index list per call instead of a device sync per streaming layer
    model.generate = types.MethodType(_build_merged_generate(), model)
    return model


def unmerge(model):
    if "generate" in model.__dict__:
        del model.generate
    return model


# ---------------------------------------------------------------------------------------------------------
# KV handling. A profile late in a long segment (batch 4): copy_ 20.7% + attention 18.4% + cat 4.0% of GPU time,
# all from KV handling.
# gqa_attention(): transformers 4.51's sdpa_attention_forward expands K/V 7x (repeat_kv) for Qwen2.5-7B's
#   grouped-query attention, every layer, every step, then calls .contiguous() on them. When decoding one
#   token (q_len 1), the 7 query heads that share a KV head are folded into a query length of 7 on that KV
#   head. That's the same math with no copies. Prefill (q_len > 1) keeps the original path. Process-wide:
#   it replaces the "sdpa" entry, so the mask logic that keys on the name "sdpa" is unchanged.
# SlabCache: DynamicCache that writes each step into a preallocated buffer and exposes views [:, :, :len],
#   instead of torch.cat-ing the whole cache per layer per step. Upstream's in-place edits of the negative
#   cache (k_cache[i, :, -1] = ..., the start_idx shifts) land on the views and so in the buffer. Grows by
#   doubling. merged_pass(model, slab=True) installs it for both the positive and negative caches.
# ---------------------------------------------------------------------------------------------------------
import torch.nn.functional as _F
_ORIG_SDPA = None


def _gqa_sdpa(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kwargs):
    G = getattr(module, "num_key_value_groups", 1)
    if G == 1 or query.shape[2] != 1:
        return _ORIG_SDPA(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs)
    B, Hq, _, D = query.shape
    Hkv = key.shape[1]
    q = query.reshape(B, Hkv, G, D)                       # query head h = kv head h // G, as repeat_kv maps them
    mask = attention_mask
    if mask is not None and mask.ndim == 4:
        mask = mask[:, :, :, : key.shape[-2]]             # [B, 1, 1, L] broadcasts over (Hkv, G)
    out = _F.scaled_dot_product_attention(q, key, value, attn_mask=mask, dropout_p=dropout, scale=scaling, is_causal=False)
    return out.reshape(B, Hq, 1, D).transpose(1, 2).contiguous(), None


def gqa_attention(on=True):
    global _ORIG_SDPA
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    if _ORIG_SDPA is None:
        _ORIG_SDPA = ALL_ATTENTION_FUNCTIONS["sdpa"]
    ALL_ATTENTION_FUNCTIONS["sdpa"] = _gqa_sdpa if on else _ORIG_SDPA


from transformers import DynamicCache as _DynamicCache


class SlabCache(_DynamicCache):
    CAP0 = 2048

    def __init__(self):
        super().__init__()
        self._bk, self._bv, self._n = [], [], []

    def _view(self, i):
        self.key_cache[i] = self._bk[i][:, :, : self._n[i]]
        self.value_cache[i] = self._bv[i][:, :, : self._n[i]]

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        if layer_idx == 0:
            self._seen_tokens += key_states.shape[-2]
        L = key_states.shape[-2]
        if len(self._bk) <= layer_idx:
            if len(self._bk) != layer_idx:
                raise RuntimeError("SlabCache: layers must be filled in order")
            B, H, _, D = key_states.shape
            cap = max(self.CAP0, 2 * L)
            self._bk.append(key_states.new_empty(B, H, cap, D)); self._bv.append(value_states.new_empty(B, H, cap, D))
            self._n.append(0); self.key_cache.append(None); self.value_cache.append(None)
        n = self._n[layer_idx]
        if n + L > self._bk[layer_idx].shape[2]:
            cap = max(2 * self._bk[layer_idx].shape[2], n + L)
            for buf in (self._bk, self._bv):
                nb = buf[layer_idx].new_empty(*buf[layer_idx].shape[:2], cap, buf[layer_idx].shape[3])
                nb[:, :, :n] = buf[layer_idx][:, :, :n]; buf[layer_idx] = nb
        self._bk[layer_idx][:, :, n: n + L] = key_states
        self._bv[layer_idx][:, :, n: n + L] = value_states
        self._n[layer_idx] = n + L
        self._view(layer_idx)
        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def crop(self, max_length):
        if max_length < 0:
            max_length = self.get_seq_length() - abs(max_length)
        if self.get_seq_length() <= max_length:
            return
        self._seen_tokens = max_length
        for i in range(len(self._bk)):
            self._n[i] = min(self._n[i], max_length); self._view(i)


_SLAB = [False]
_EDITS.append(("""        acoustic_cache = VibeVoiceTokenizerStreamingCache()
""", """        if _SLAB[0]:   # vv_fast: preallocated KV for both CFG streams
            for _kw in (model_kwargs, negative_model_kwargs):
                _c = _kw.get('past_key_values')
                if not (type(_c) is _DynamicCache and _c.get_seq_length() == 0):
                    raise RuntimeError(f"vv_fast slab: expected an empty DynamicCache, got {type(_c).__name__}")
                _kw['past_key_values'] = SlabCache()
        acoustic_cache = VibeVoiceTokenizerStreamingCache()
"""))
