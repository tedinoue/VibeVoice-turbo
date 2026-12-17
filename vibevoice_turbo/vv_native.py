# SPDX-License-Identifier: MIT
"""vv_native.py: the native (C++/CUDA) decode step, loaded into this process from native/libvvnative.so (build: native/build.sh).

bind(model)                  give the library the language model's weights (device pointers of the tensors the model already
                             holds: nothing is copied) and build the RoPE table. Needs bf16 weights ("best"), no fused projections.
dual_forward(model, pin, nin) the native form of vv_fast._dual_forward for one new token per row at batch 1 with SlabCache on both
                             sides; returns None when the call is not of that shape, and the caller runs the Python step.
install(model)               make the merged generate (and the guarded one, if built) call the native step, falling back per call.
uninstall()                  put vv_fast._dual_forward back.
The key/value cache stays vv_fast.SlabCache: the library writes the new token's key and value at index n of each layer's slab and
this module then counts it, as SlabCache.update does. STATS counts native and fallback calls.
"""
import ctypes, os
import torch
from vibevoice_turbo import vv_fast

LIB = os.environ.get("VV_NATIVE_LIB") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "native", "libvvnative.so")
STATS = {"native": 0, "fallback": 0, "why": {}, "diff_native": 0, "diff_fallback": 0, "net_native": 0, "net_fallback": 0}
_S = {"lib": None, "model": None, "keep": None, "L": 0, "tab": 0, "patched": []}
_P = ctypes.c_void_p


def _lib():
    if _S["lib"] is None:
        torch.zeros(1, device="cuda")   # torch's context first
        lib = ctypes.CDLL(LIB)
        lib.vvn_lm_create.argtypes = [ctypes.c_int] * 5 + [ctypes.c_float, ctypes.c_int]
        lib.vvn_lm_set_layer.argtypes = [ctypes.c_int] + [_P] * 12
        lib.vvn_lm_set_final.argtypes = [_P, _P, _P, ctypes.c_int]
        lib.vvn_lm_step.argtypes = [_P, _P, _P, ctypes.c_int, _P, _P, _P, _P, _P, _P]
        lib.vvn_torch_rand.argtypes = [_P, ctypes.c_int, ctypes.c_ulonglong, ctypes.c_ulonglong, ctypes.c_int, ctypes.POINTER(ctypes.c_ulonglong)]
        lib.vvn_sample_token.argtypes = [_P, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_double, ctypes.c_float]
        lib.vvn_sample_tokens.argtypes = [_P, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_double, _P, _P]
        lib.vvn_solver_tables.argtypes = [ctypes.c_int, ctypes.c_int, _P, _P, _P]
        lib.vvn_temb.argtypes = [ctypes.c_longlong, _P, _P, _P, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.vvn_rope_table.argtypes = [_P, _P, ctypes.c_int, ctypes.c_int, _P]
        lib.vvn_lm_tokens.argtypes = [_P, _P, ctypes.c_int, _P, _P, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.vvn_diff_create.argtypes = [ctypes.c_int] * 4 + [ctypes.c_float, ctypes.c_int]
        lib.vvn_diff_set_layer.argtypes = [ctypes.c_int] + [_P] * 5
        lib.vvn_diff_set_final.argtypes = [_P] * 4
        lib.vvn_diff_run.argtypes = [_P, _P, _P, ctypes.c_int, ctypes.c_int, _P, _P, ctypes.c_float]
        lib.vvn_net_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_float]
        lib.vvn_net_add_conv.argtypes = [ctypes.c_int] * 7 + [_P, _P]
        lib.vvn_net_add_block.argtypes = [ctypes.c_int] * 5 + [_P] * 10
        lib.vvn_net_finish.argtypes = [ctypes.c_int]
        lib.vvn_net_run.argtypes = [ctypes.c_int, _P, _P, _P, _P, _P, _P]
        lib.vvn_net_run_T.argtypes = [ctypes.c_int, _P, ctypes.c_int, ctypes.c_int, _P, _P, _P, _P, _P, ctypes.POINTER(ctypes.c_int)]
        lib.vvn_connector.argtypes = [_P, _P, ctypes.c_int, ctypes.c_int, ctypes.c_int, _P, _P, _P, _P, _P, ctypes.c_float]
        rc = lib.vvn_init()
        if rc: raise RuntimeError(f"vv_native: vvn_init failed ({rc})")
        _S["lib"] = lib
    return _S["lib"]


def _table(model, n):
    lm = model.model.language_model
    like = torch.zeros(1, 1, 1, device=next(lm.parameters()).device, dtype=torch.bfloat16)
    cos, sin = lm.rotary_emb(like, torch.arange(n, device=like.device)[None])
    return cos[0].contiguous(), sin[0].contiguous()


def bind(model, max_rows=256, table=16384):
    lib = _lib(); lm = model.model.language_model; cfg = lm.config
    if _S["model"] is not None:
        if _S["model"] is model: return
        raise RuntimeError("vv_native: one model per process")
    w = lm.layers[0].self_attn.q_proj
    if not isinstance(w, torch.nn.Linear) or w.weight.dtype != torch.bfloat16:
        raise RuntimeError("vv_native: needs the bf16 weights (--weights best); the 8-bit modules are not supported yet")
    if any(getattr(L.self_attn, "_vv_qkv", None) is not None for L in lm.layers):
        raise RuntimeError("vv_native: fuse_projections is on")
    if getattr(cfg, "use_sliding_window", False):
        raise RuntimeError("vv_native: sliding-window attention is not supported")
    keep = []
    def p(t):
        if t is None: return None
        t = t.data
        if not t.is_contiguous() or t.dtype != torch.bfloat16: raise RuntimeError("vv_native: a weight is not contiguous bf16")
        keep.append(t); return t.data_ptr()
    rc = lib.vvn_lm_create(cfg.num_hidden_layers, cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.intermediate_size,
                           float(lm.layers[0].input_layernorm.variance_epsilon), max_rows)
    if rc: raise RuntimeError(f"vv_native: vvn_lm_create failed ({rc})")
    for i, L in enumerate(lm.layers[: cfg.num_hidden_layers]):
        a, m = L.self_attn, L.mlp
        if a.o_proj.bias is not None or any(x.bias is not None for x in (m.gate_proj, m.up_proj, m.down_proj)):
            raise RuntimeError("vv_native: o_proj or the MLP carries a bias; not supported")
        rc = lib.vvn_lm_set_layer(i, p(L.input_layernorm.weight), p(a.q_proj.weight), p(a.q_proj.bias), p(a.k_proj.weight), p(a.k_proj.bias),
                                  p(a.v_proj.weight), p(a.v_proj.bias), p(a.o_proj.weight), p(L.post_attention_layernorm.weight),
                                  p(m.gate_proj.weight), p(m.up_proj.weight), p(m.down_proj.weight))
        if rc: raise RuntimeError(f"vv_native: vvn_lm_set_layer {i} failed ({rc})")
    cos, sin = _table(model, table); keep += [cos, sin]
    rc = lib.vvn_lm_set_final(p(lm.norm.weight), cos.data_ptr(), sin.data_ptr(), table)
    if rc: raise RuntimeError(f"vv_native: vvn_lm_set_final failed ({rc})")
    _S.update(model=model, keep=keep, L=cfg.num_hidden_layers, tab=table, H=cfg.hidden_size, max_rows=max_rows,
              kp=(_P * (2 * cfg.num_hidden_layers))(), vp=(_P * (2 * cfg.num_hidden_layers))(), cap=(ctypes.c_int * 2)(), n=(ctypes.c_int * 2)(), pos=(ctypes.c_int * 2)(), ks=(ctypes.c_int * 2)())


def _reserve(c, extra=1):
    """Grow a SlabCache's buffers, as its update() would, so that `extra` more tokens fit."""
    for i in range(len(c._bk)):
        n = c._n[i]
        if n + extra > c._bk[i].shape[2]:
            cap = max(2 * c._bk[i].shape[2], n + extra)
            for buf in (c._bk, c._bv):
                nb = buf[i].new_empty(*buf[i].shape[:2], cap, buf[i].shape[3]); nb[:, :, :n] = buf[i][:, :, :n]; buf[i] = nb
            c._view(i)


def _no(why):
    STATS["fallback"] += 1; STATS["why"][why] = STATS["why"].get(why, 0) + 1
    return None


def prepare(model, pin, nin):
    """The step's inputs if this call can run natively, else None: (embs, caches, B, pos, kstart). pos: each side's position for
    the new token; kstart: each side's first visible key. Both come from the call's own position_ids and attention_mask (the
    loop masks the negative side's earlier keys and restarts its positions when a speech segment starts), read with one host
    copy per side; a mask that is not "zeros then ones" goes to the Python step."""
    if _S["model"] is not model: return _no("not bound")
    if vv_fast.EXACT_DUAL or vv_fast.DEBUG_STEPS is not None: return _no("a vv_fast test hook is on")
    embs, caches, pos, ks = [], [], [], []
    for d in (pin, nin):
        emb = d.get("inputs_embeds")
        if emb is None: emb = model.model.get_input_embeddings()(d["input_ids"])
        if emb.shape[1] != 1: return _no("more than one new token")
        c = d["past_key_values"]
        if type(c) is not vv_fast.SlabCache or len(c._bk) != _S["L"]: return _no("cache is not a filled SlabCache")
        if len(set(c._n)) != 1 or len({b.shape[2] for b in c._bk}) != 1: return _no("slab layers differ in length")
        if emb.shape[0] != 1: return _no("batch is not 1")
        if emb.dtype != torch.bfloat16 or not emb.is_cuda: return _no("inputs are not bf16 on the GPU")
        k0, v0 = c._bk[0], c._bv[0]
        if any(t.dtype != torch.bfloat16 or not t.is_cuda or t.shape[0] != 1 or not t.is_contiguous() for t in (k0, v0)): return _no("the slab is not one row of contiguous bf16 on the GPU")
        n = c._n[0]; am, pid = d.get("attention_mask"), d.get("position_ids")
        if pid is None and d.get("cache_position") is not None: return _no("cache_position without position_ids")
        if am is None:
            p_, s_ = (int(pid.reshape(-1)[-1]) if pid is not None else n), 0
        else:
            if am.dim() != 2 or am.shape[0] != 1 or am.shape[-1] != n + 1: return _no("attention mask is not one row of the cache length + 1")
            a0 = am[0].long(); q = [a0.sum(), a0.argmax(), a0.min(), a0.max()] + ([pid.reshape(-1)[-1].to(a0.device)] if pid is not None else [])
            v = torch.stack(q).tolist()
            if v[2] < 0 or v[3] != 1 or v[0] != n + 1 - v[1]: return _no("attention mask is not zeros then ones")
            s_ = v[1]; p_ = v[4] if pid is not None else n
        embs.append(emb.reshape(emb.shape[0], -1).contiguous()); caches.append(c); pos.append(p_); ks.append(s_)
    B = 1
    if max(pos) + 1 >= _S["tab"] or min(pos) < 0: return _no("position beyond the RoPE table")
    return embs, caches, B, pos, ks


def step(embs, caches, B, pos=None, kstart=None):
    """Run the native step on prepared inputs; writes the new key/value rows but does not count them. Returns out [2B, H]."""
    S = _S
    for c in caches: _reserve(c)
    for i in range(S["L"]):
        for s, c in enumerate(caches):
            S["kp"][2 * i + s] = c._bk[i].data_ptr(); S["vp"][2 * i + s] = c._bv[i].data_ptr()
    for s, c in enumerate(caches):
        S["cap"][s] = c._bk[0].shape[2]; S["n"][s] = c._n[0]; S["pos"][s] = c._n[0] if pos is None else pos[s]; S["ks"][s] = 0 if kstart is None else kstart[s]
    out = torch.empty(2 * B, S["H"], device=embs[0].device, dtype=torch.bfloat16)
    rc = S["lib"].vvn_lm_step(embs[0].data_ptr(), embs[1].data_ptr(), out.data_ptr(), B, S["kp"], S["vp"], S["cap"], S["n"], S["pos"], S["ks"])
    if rc: raise RuntimeError(f"vv_native: vvn_lm_step failed ({rc})")
    return out


def count(caches, k=1):
    """Count the token the native step wrote, as SlabCache.update does."""
    for c in caches:
        c._seen_tokens += k
        for i in range(len(c._bk)):
            c._n[i] += k; c._view(i)


def dual_forward(model, pin, nin):
    from vibevoice.modular.modeling_vibevoice_inference import VibeVoiceCausalLMOutputWithPast
    pr = prepare(model, pin, nin)
    if pr is None: return None
    embs, caches, B, pos, ks = pr
    out = step(embs, caches, B, pos, ks); count(caches); STATS["native"] += 1
    hp, hn = out[:B].unsqueeze(1), out[B:].unsqueeze(1)
    return (VibeVoiceCausalLMOutputWithPast(logits=model.lm_head(hp[:, -1:, :]), past_key_values=caches[0], last_hidden_state=hp),
            VibeVoiceCausalLMOutputWithPast(logits=None, past_key_values=caches[1], last_hidden_state=hn))


# ---- T5: torch's CUDA random streams ----
class Stream:
    """The stream of torch.Generator(device="cuda").manual_seed(seed), reproduced natively: randn(n) and rand(n) return what
    torch.randn(n, generator=g, device="cuda", dtype=torch.float32) and torch.rand(...) return, call for call."""
    def __init__(self, seed, offset=0): self.seed, self.offset = int(seed), int(offset)
    def _draw(self, n, kind):
        out = torch.empty(n, device="cuda", dtype=torch.float32); nxt = ctypes.c_ulonglong(0)
        rc = _lib().vvn_torch_rand(out.data_ptr(), n, self.seed, self.offset, kind, ctypes.byref(nxt))
        if rc: raise RuntimeError(f"vv_native: vvn_torch_rand failed ({rc})")
        self.offset = nxt.value; return out
    def randn(self, n): return self._draw(n, 0)
    def rand(self, n): return self._draw(n, 1)


def sample_tokens(logits, u, do_sample=True, temperature=1.0, top_p=1.0):
    """vv_loop.hpp's sampler on rows of valid-token logits: logits [rows, n] and u [rows], float32 on the host -> token indices."""
    import numpy as np
    lg = np.ascontiguousarray(logits, dtype=np.float32); uu = np.ascontiguousarray(u, dtype=np.float32); out = np.zeros(lg.shape[0], dtype=np.int32)
    _lib().vvn_sample_tokens(lg.ctypes.data, lg.shape[0], lg.shape[1], 1 if do_sample else 0, float(temperature), float(top_p), uu.ctypes.data, out.ctypes.data)
    return out


def solver_tables(steps, train=1000):
    """vv_loop.hpp's solver tables: (timesteps [S], sigmas [S + 1], coefficient rows [(a, b, c, d, e)] * S)."""
    ts = (ctypes.c_longlong * steps)(); sg = (ctypes.c_float * (steps + 1))(); co = (ctypes.c_float * (5 * steps))()
    rc = _lib().vvn_solver_tables(steps, train, ts, sg, co)
    if rc: raise RuntimeError(f"vv_native: vvn_solver_tables failed ({rc})")
    return list(ts), list(sg), [tuple(co[5 * k: 5 * k + 5]) for k in range(steps)]


def temb(head, t, rows=1):
    """The head's timestep embedding for timestep t natively: [rows, H] bf16."""
    w1, w2 = head.t_embedder.mlp[0].weight.data, head.t_embedder.mlp[2].weight.data
    out = torch.empty(rows, w2.shape[0], device=w1.device, dtype=torch.bfloat16)
    rc = _lib().vvn_temb(int(t), w1.data_ptr(), w2.data_ptr(), out.data_ptr(), w2.shape[0], w1.shape[1], rows)
    if rc: raise RuntimeError(f"vv_native: vvn_temb failed ({rc})")
    return out


def rope_table(n, D, inv_freq, device="cuda"):
    """cos, sin [n, D] bf16 natively from inv_freq (a list of D / 2 floats)."""
    cos = torch.empty(n, D, device=device, dtype=torch.bfloat16); sin = torch.empty_like(cos); inv = (ctypes.c_float * (D // 2))(*inv_freq)
    rc = _lib().vvn_rope_table(cos.data_ptr(), sin.data_ptr(), n, D, inv)
    if rc: raise RuntimeError(f"vv_native: vvn_rope_table failed ({rc})")
    return cos, sin


# ---- T4: prefill (the language model over many new tokens of one side) ----
def lm_tokens(model, emb, cache):
    """The language model over emb [T, H] (bf16, on the GPU) as T new tokens of one side, natively, in chunks of at most max_rows
    tokens. cache: a vv_fast.SlabCache, empty or already holding n tokens (every one visible); the new keys and values are
    written into its slabs and counted. Positions n .. n + T - 1. Returns the final-norm hidden states [T, H]."""
    bind(model); S = _S; lm = model.model.language_model; cfg = lm.config
    emb = emb.contiguous(); T, H = emb.shape
    if emb.dtype != torch.bfloat16 or not emb.is_cuda or H != S["H"] or type(cache) is not vv_fast.SlabCache: raise RuntimeError("vv_native.lm_tokens: wants bf16 on the GPU and a SlabCache")
    if not cache._bk:   # the slabs, as SlabCache.update makes them on its first call
        cap = max(cache.CAP0, 2 * T); D = cfg.hidden_size // cfg.num_attention_heads
        for _ in range(S["L"]):
            cache._bk.append(emb.new_empty(1, cfg.num_key_value_heads, cap, D)); cache._bv.append(emb.new_empty(1, cfg.num_key_value_heads, cap, D))
            cache._n.append(0); cache.key_cache.append(None); cache.value_cache.append(None)
    if len(cache._bk) != S["L"] or len(set(cache._n)) != 1 or cache._bk[0].shape[0] != 1: raise RuntimeError("vv_native.lm_tokens: unexpected slab state")
    n = cache._n[0]
    if n + T > S["tab"]: raise RuntimeError("vv_native.lm_tokens: beyond the RoPE table")
    _reserve(cache, T)
    kp, vp = (_P * S["L"])(), (_P * S["L"])()
    for i in range(S["L"]): kp[i] = cache._bk[i].data_ptr(); vp[i] = cache._bv[i].data_ptr()
    cap = cache._bk[0].shape[2]; out = torch.empty(T, H, device=emb.device, dtype=torch.bfloat16); step = S["max_rows"]
    for a in range(0, T, step):
        t = min(step, T - a)
        rc = S["lib"].vvn_lm_tokens(emb.data_ptr() + 2 * a * H, out.data_ptr() + 2 * a * H, t, kp, vp, cap, n + a, n + a)
        if rc: raise RuntimeError(f"vv_native: vvn_lm_tokens failed ({rc})")
    count([cache], T)
    return out


def prefill_args(model, kw):
    """(emb [T, H], cache) when a language-model call is one row of new tokens on an EMPTY SlabCache with nothing masked and
    default positions (the prompt's prefill, and the negative side's first token); else None."""
    emb, c = kw.get("inputs_embeds"), kw.get("past_key_values")
    if emb is None or type(c) is not vv_fast.SlabCache or c._bk or emb.dim() != 3 or emb.shape[0] != 1 or emb.dtype != torch.bfloat16 or not emb.is_cuda: return None
    if kw.get("output_attentions") or kw.get("output_hidden_states") or kw.get("input_ids") is not None: return None
    T = emb.shape[1]; am, pid, cp = kw.get("attention_mask"), kw.get("position_ids"), kw.get("cache_position")
    q = []
    if am is not None:
        if am.dim() != 2 or tuple(am.shape) != (1, T): return None
        q.append((am.long() != 1).sum())
    for x in (pid, cp):
        if x is not None:
            if x.numel() != T: return None
            q.append((x.reshape(-1).long() != torch.arange(T, device=x.device)).sum().to(emb.device))
    if q and int(torch.stack([x.to(emb.device) for x in q]).sum()) != 0: return None
    return emb[0], c


def install_prefill(model):
    """The language model's forward runs natively for a prefill-shaped call (see prefill_args); every other call is the original."""
    from transformers.modeling_outputs import BaseModelOutputWithPast
    bind(model); lm = model.model.language_model
    if "forward" in lm.__dict__: return
    orig = lm.forward
    def forward(*args, **kw):
        a = None if args else prefill_args(model, kw)
        if a is None: STATS["prefill_fallback"] = STATS.get("prefill_fallback", 0) + 1; return orig(*args, **kw)
        out = lm_tokens(model, a[0], a[1]); STATS["prefill_native"] = STATS.get("prefill_native", 0) + 1
        return BaseModelOutputWithPast(last_hidden_state=out.unsqueeze(0), past_key_values=a[1])
    lm.forward = forward


def uninstall_prefill(model):
    lm = model.model.language_model
    if "forward" in lm.__dict__: del lm.forward


# ---- N2: the diffusion head's sampling loop ----
_D = {"head": None, "keep": None, "coef": None, "coef_key": None, "temb_key": None, "temb": None}


def solver_coefficients(sch, st):
    """The solver's step k as a linear map, read off the scheduler itself by probing it in float64 with unit inputs:
    prev = a x + b g + c m_prev and m = d x + e g, where x is the sample, g the guided model output and m the solver's stored
    (converted) output. Returns steps rows of (a, b, c, d, e). Valid for a deterministic multistep solver of order <= 2."""
    import copy
    order = sch.config.solver_order
    if order > 2: raise RuntimeError("vv_native: solver order above 2 is not supported")
    if "sde" in str(getattr(sch.config, "algorithm_type", "")): raise RuntimeError("vv_native: a stochastic solver cannot be folded into coefficients")
    if getattr(sch.config, "thresholding", False) or getattr(sch.config, "clip_sample", False): raise RuntimeError("vv_native: thresholding or clipping makes the solver step nonlinear")
    s = copy.deepcopy(sch); rows = []
    for k, t in enumerate(st[2]):
        got = []
        for bx, bg, bm in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)):
            vv_fast._sch_reset(s, st); s._step_index = k; s._begin_index = 0; s.lower_order_nums = min(k, order)
            mo = [None] * order
            if k > 0: mo[-1] = torch.tensor([[bm]], dtype=torch.float64)
            s.model_outputs = mo
            prev = s.step(torch.tensor([[bg]], dtype=torch.float64), t, torch.tensor([[bx]], dtype=torch.float64)).prev_sample
            got.append((float(prev), float(s.model_outputs[-1])))
        rows.append((got[0][0], got[1][0], got[2][0] if k > 0 else 0.0, got[0][1], got[1][1]))
    return rows


def bind_diffusion(model, max_n=1):
    lib = _lib(); head = model.model.prediction_head
    if _D["head"] is not None:
        if _D["head"] is head: return
        raise RuntimeError("vv_native: one diffusion head per process")
    if not vv_fast._plain_head(head): raise RuntimeError("vv_native: the diffusion head's forward is not upstream's")
    keep = []
    def p(t):
        t = t.data
        if not t.is_contiguous() or t.dtype != torch.bfloat16: raise RuntimeError("vv_native: a head weight is not contiguous bf16 (--weights best)")
        keep.append(t); return t.data_ptr()
    L0 = head.layers[0]
    if not isinstance(L0.ffn.gate_proj, torch.nn.Linear): raise RuntimeError("vv_native: the head's linears are not nn.Linear (8-bit weights are not supported yet)")
    H, I, Dl = head.cond_proj.weight.shape[0], L0.ffn.gate_proj.weight.shape[0], head.noisy_images_proj.weight.shape[1]
    rc = lib.vvn_diff_create(H, I, Dl, len(head.layers), float(L0.norm.eps), max_n)
    if rc: raise RuntimeError(f"vv_native: vvn_diff_create failed ({rc})")
    for i, L in enumerate(head.layers):
        rc = lib.vvn_diff_set_layer(i, p(L.adaLN_modulation[1].weight), p(L.norm.weight), p(L.ffn.gate_proj.weight), p(L.ffn.up_proj.weight), p(L.ffn.down_proj.weight))
        if rc: raise RuntimeError(f"vv_native: vvn_diff_set_layer {i} failed ({rc})")
    F_ = head.final_layer
    if F_.norm_final.weight is not None or float(F_.norm_final.eps) != float(L0.norm.eps): raise RuntimeError("vv_native: unexpected final norm")
    lib.vvn_diff_set_final(p(head.noisy_images_proj.weight), p(head.cond_proj.weight), p(F_.adaLN_modulation[1].weight), p(F_.linear.weight))
    _D.update(head=head, keep=keep, Dl=Dl, max_n=max_n)


def sample_rows(model, condition, neg_condition, cfg_scale, rows):
    """The native form of vv_fast._sample_rows (per-row noise, one diffusing row); None when the call is not of that shape."""
    head = model.model.prediction_head
    rl = rows if isinstance(rows, list) else rows.tolist()
    if (_D["head"] is not head or vv_fast._ROWGEN[0] is None or condition.shape[0] != 1 or condition.dtype != torch.bfloat16 or len(rl) != 1
            or neg_condition.shape != condition.shape or neg_condition.dtype != torch.bfloat16):
        STATS["diff_fallback"] += 1; return None
    cond = torch.cat([condition, neg_condition], dim=0).to(head.device).contiguous()
    st, temb = vv_fast._diff_tables(model, head, cond)
    if _D["temb_key"] is not temb and any(t.shape != cond.shape or t.dtype != torch.bfloat16 for t in temb): STATS["diff_fallback"] += 1; return None   # before the noise: a fallback must not have drawn from the row's generator
    noise = torch.cat([torch.randn(1, _D["Dl"], generator=vv_fast._ROWGEN[0][r], device=cond.device, dtype=torch.float32) for r in rl]).to(cond).contiguous()
    if _D["coef_key"] is not st:
        co = solver_coefficients(model.model.noise_scheduler, st)
        _D["coef"] = (ctypes.c_float * (5 * len(co)))(*[v for r in co for v in r]); _D["coef_key"] = st; _D["coef_rows"] = co
    if _D["temb_key"] is not temb:
        tk = [t.contiguous() for t in temb]
        _D["temb"] = (tk, (_P * len(tk))(*[t.data_ptr() for t in tk])); _D["temb_key"] = temb
    out = torch.empty_like(noise)
    rc = _S["lib"].vvn_diff_run(cond.data_ptr(), noise.data_ptr(), out.data_ptr(), 1, len(_D["temb"][0]), _D["temb"][1], _D["coef"], float(cfg_scale))
    if rc: raise RuntimeError(f"vv_native: vvn_diff_run failed ({rc})")
    STATS["diff_native"] += 1
    return out


def patch_name(name, fn):
    """Point every built generate at `fn` for the helper it holds under `name` in its own globals; returns how many were changed."""
    import gc, types
    n = 0
    for f in gc.get_objects():
        if isinstance(f, types.FunctionType) and f.__name__ == "generate" and name in f.__globals__ and f.__globals__ is not vars(vv_fast):
            f.__globals__[name] = fn; n += 1
    return n


def install_diffusion(model):
    bind_diffusion(model); py = _D.setdefault("py", vv_fast._sample_rows)
    def native_or_python(m, condition, neg_condition, cfg_scale, rows):
        r = sample_rows(m, condition, neg_condition, cfg_scale, rows)
        return r if r is not None else py(m, condition, neg_condition, cfg_scale, rows)
    return patch_name("_sample_rows", native_or_python)


def uninstall_diffusion():
    if _D.get("py") is not None: patch_name("_sample_rows", _D["py"])


# ---- N3: the tokenizers' streaming conv networks (acoustic decoder, semantic encoder) ----
_N = {}   # name -> {"id", "slots": [(layer_id, C, ctx, kind, T_in)], "T0", "C0", "out", "keep", "orig"}


def bind_net(name, net, T0, C0):
    """Describe a TokenizerDecoder or TokenizerEncoder to the library, layer by layer, in the order its forward runs them."""
    from vibevoice.modular import modular_vibevoice_tokenizer as Tk
    if name in _N: return _N[name]
    lib = _lib(); keep = []; slots = []
    def p(t):
        if t is None: return None
        t = t.data
        if not t.is_contiguous() or t.dtype != torch.bfloat16: raise RuntimeError(f"vv_native: a {name} weight is not contiguous bf16")
        keep.append(t); return t.data_ptr()
    if type(net.norm) is not torch.nn.Identity: raise RuntimeError("vv_native: the network's last norm is not disabled")
    b0 = net.stages[0][0]; eps = float(b0.norm.eps)
    nid = lib.vvn_net_create(T0, C0, eps)
    if nid < 0: raise RuntimeError(f"vv_native: vvn_net_create failed ({nid})")
    T = [T0]
    def conv(m):
        if isinstance(m, Tk.SConv1d):
            c = m.conv.conv
            if type(c) is not torch.nn.Conv1d or c.groups != 1 or c.dilation[0] != 1 or not m.causal or type(m.conv.norm) is not torch.nn.Identity: raise RuntimeError("vv_native: unexpected conv")
            rc = lib.vvn_net_add_conv(nid, 0, c.in_channels, c.out_channels, c.kernel_size[0], c.stride[0], m.context_size, p(c.weight), p(c.bias))
            slots.append((m.layer_id, c.in_channels, m.context_size, 0, T[0])); T[0] = (T[0] + m.context_size - c.kernel_size[0]) // c.stride[0] + 1
        elif isinstance(m, Tk.SConvTranspose1d):
            c = m.convtr.convtr
            if (type(c) is not torch.nn.ConvTranspose1d or c.groups != 1 or not m.causal or float(m.trim_right_ratio) != 1.0 or m.context_size != c.kernel_size[0] - 1
                    or type(m.convtr.norm) is not torch.nn.Identity):
                raise RuntimeError("vv_native: unexpected transposed conv")
            rc = lib.vvn_net_add_conv(nid, 1, c.in_channels, c.out_channels, c.kernel_size[0], c.stride[0], m.context_size, p(c.weight), p(c.bias))
            slots.append((m.layer_id, c.in_channels, m.context_size, 1, T[0])); T[0] = T[0] * c.stride[0]
        else:
            raise RuntimeError(f"vv_native: unexpected layer {type(m).__name__}")
        if rc: raise RuntimeError(f"vv_native: vvn_net_add_conv failed ({rc})")
    def block(b):
        m = b.mixer.conv; c = m.conv.conv
        if (type(b.norm) is not Tk.ConvRMSNorm or type(b.ffn_norm) is not Tk.ConvRMSNorm or type(b.drop_path) is not torch.nn.Identity or type(m.conv.norm) is not torch.nn.Identity
                or c.groups != c.in_channels or b.gamma is None or b.ffn_gamma is None or float(b.norm.eps) != eps
                or float(b.ffn_norm.eps) != eps or type(b.ffn.gelu).__name__ != "GELUActivation"):
            raise RuntimeError("vv_native: unexpected block")
        rc = lib.vvn_net_add_block(nid, c.in_channels, c.kernel_size[0], m.context_size, b.ffn.linear1.weight.shape[0], p(b.norm.weight), p(c.weight), p(c.bias), p(b.gamma),
                                   p(b.ffn_norm.weight), p(b.ffn.linear1.weight), p(b.ffn.linear1.bias), p(b.ffn.linear2.weight), p(b.ffn.linear2.bias), p(b.ffn_gamma))
        if rc: raise RuntimeError(f"vv_native: vvn_net_add_block failed ({rc})")
        slots.append((m.layer_id, c.in_channels, m.context_size, 0, T[0]))
    samp = net.upsample_layers if hasattr(net, "upsample_layers") else net.downsample_layers
    for i in range(len(net.depths)):
        if len(samp[i]) != 1: raise RuntimeError("vv_native: unexpected resampling stage")
        conv(samp[i][0])
        for b in net.stages[i]: block(b)
    conv(net.head)
    out = lib.vvn_net_finish(nid)
    if out < 0: raise RuntimeError(f"vv_native: vvn_net_finish failed ({out})")
    n = len(slots)
    _N[name] = dict(id=nid, slots=slots, T0=T0, C0=C0, out=out, keep=keep, si=(_P * n)(), sil=(ctypes.c_int * n)(), so=(_P * n)(), sol=(ctypes.c_int * n)())
    return _N[name]


def run_net(name, x, cache, idx):
    """One frame through a bound network. x: [T0 * C0] bf16 (any shape with that memory). Reads row idx's states from the cache and
    returns (out, states): out a new flat bf16 tensor, states [(key, tensor [C, len])] to store; the cache itself is not changed."""
    N = _N[name]; lens = []; total = 0; held = []
    for i, (lid, C, ctx, kind, T) in enumerate(N["slots"]):
        st = cache.cache.get((lid, idx))
        if st is None:
            N["si"][i] = None; li = 0 if kind else ctx
        else:
            if not st.is_contiguous(): st = st.contiguous()
            held.append(st); N["si"][i] = st.data_ptr(); li = st.shape[-1]
            if st.shape[0] != C or st.dtype != torch.bfloat16: raise RuntimeError("vv_native: a streaming state has an unexpected shape or dtype")
        lo = min(ctx, li + T) if kind else ctx
        N["sil"][i] = li; N["sol"][i] = lo; lens.append((C, lo, total)); total += C * lo
    flat = torch.empty(total, device=x.device, dtype=torch.bfloat16); base = flat.data_ptr()
    for i, (C, lo, off) in enumerate(lens): N["so"][i] = base + 2 * off
    out = torch.empty(N["out"], device=x.device, dtype=torch.bfloat16)
    rc = _S["lib"].vvn_net_run(N["id"], x.data_ptr(), out.data_ptr(), N["si"], N["sil"], N["so"], N["sol"])
    if rc: raise RuntimeError(f"vv_native: vvn_net_run({name}) failed ({rc})")
    return out, [((lid, idx), flat[off: off + C * lo].view(C, lo)) for (lid, _, _, _, _), (C, lo, off) in zip(N["slots"], lens)]


def _row(sample_indices):
    """The single row index of a streaming call without a device sync when vv_fast's memo holds it; None if not one row."""
    lst = vv_fast._MEMO[1] if vv_fast._MEMO[0] is sample_indices else (sample_indices.tolist() if torch.is_tensor(sample_indices) else list(sample_indices))
    return lst[0] if len(lst) == 1 else None


def decode_args(tok, latents, cache, sample_indices, use_cache):
    """(x, idx) when a decode call is one streaming frame of one row in bf16, else None."""
    C0 = _N["dec"]["C0"]
    if (not use_cache or cache is None or sample_indices is None or latents.dtype != torch.bfloat16 or not latents.is_cuda or latents.dim() != 3 or latents.shape[0] != 1
            or latents.numel() != C0 or C0 not in latents.shape[1:]): return None
    idx = _row(sample_indices)
    return None if idx is None else (latents.reshape(-1).contiguous(), idx)


def encode_args(tok, audio, cache, sample_indices, use_cache):
    if not use_cache or cache is None or sample_indices is None or audio.dtype != torch.bfloat16 or not audio.is_cuda or tuple(audio.shape) != (1, 1, _N["enc"]["T0"]): return None
    idx = _row(sample_indices)
    return None if idx is None else (audio.reshape(-1).contiguous(), idx)


def install_nets(model):
    """The acoustic tokenizer's decode and the semantic tokenizer's encode run natively for one streaming frame of one row;
    any other call (voice encoding, batches, no cache) goes to the original method."""
    from vibevoice.modular.modular_vibevoice_tokenizer import VibeVoiceTokenizerEncoderOutput as Out
    at, st = model.model.acoustic_tokenizer, model.model.semantic_tokenizer
    hop = 1
    for r in at.decoder.ratios: hop *= r
    bind_net("dec", at.decoder, 1, at.config.vae_dim); bind_net("enc", st.encoder, hop, 1)
    if "orig" in _N["dec"]: return
    od, oe = at.decode, st.encode; _N["dec"]["orig"] = od; _N["enc"]["orig"] = oe
    def decode(latents, cache=None, sample_indices=None, use_cache=False, debug=False):
        a = decode_args(at, latents, cache, sample_indices, use_cache)
        if a is None: STATS["net_fallback"] += 1; return od(latents, cache=cache, sample_indices=sample_indices, use_cache=use_cache, debug=debug)
        out, states = run_net("dec", a[0], cache, a[1]); cache.cache.update(states); STATS["net_native"] += 1
        return out.view(1, 1, -1)
    def encode(audio, cache=None, sample_indices=None, use_cache=False, debug=False):
        a = encode_args(st, audio, cache, sample_indices, use_cache)
        if a is None: STATS["net_fallback"] += 1; return oe(audio, cache=cache, sample_indices=sample_indices, use_cache=use_cache, debug=debug)
        out, states = run_net("enc", a[0], cache, a[1]); cache.cache.update(states); STATS["net_native"] += 1
        return Out(mean=out.view(1, 1, -1))
    at.decode = decode; st.encode = encode


# ---- T3: voice encoding (the acoustic encoder over a whole clip, as the non-streaming path computes it) and the connectors ----
def encode_clip(model, wav, chunk_frames=8):
    """The acoustic tokenizer's encoder mean for one clip, natively: wav [n] bf16 on the device -> [ceil(n / hop), vae_dim] bf16.
    Equal in exact arithmetic to tokenizer.encode(wav.view(1, 1, -1)).mean[0] (non-streaming): the clip goes through the
    streaming network from an empty (zero) state in chunks of whole frames, and its last chunk pads a partial stride with
    zeros on the right, which is what the non-streaming convolutions do (pad_mode constant)."""
    at = model.model.acoustic_tokenizer
    if getattr(at.config, "pad_mode", None) != "constant": raise RuntimeError("vv_native: the encoder's padding is not zeros")
    hop = 1
    for r in at.encoder.ratios: hop *= r
    N = bind_net("aenc", at.encoder, hop * chunk_frames, 1); D = at.config.vae_dim; lib = _lib()
    if wav.dtype != torch.bfloat16 or wav.dim() != 1 or wav.numel() < 1: raise RuntimeError("vv_native: encode_clip wants a 1-D bf16 clip")
    wav = wav.contiguous(); n = wav.numel(); step = hop * chunk_frames
    total = sum(C * ctx for (_, C, ctx, _, _) in N["slots"]); offs = []; o = 0
    for (_, C, ctx, kind, _) in N["slots"]:
        if kind: raise RuntimeError("vv_native: an encoder has no transposed convolutions")
        offs.append(o); o += C * ctx
    bufs = [torch.empty(total, device=wav.device, dtype=torch.bfloat16) for _ in range(2)]
    out = torch.empty(N["out"], device=wav.device, dtype=torch.bfloat16); to = ctypes.c_int(0); parts = []; have = False
    for i, (_, C, ctx, _, _) in enumerate(N["slots"]): N["sil"][i] = ctx; N["sol"][i] = ctx
    for k, a in enumerate(range(0, n, step)):
        T = min(step, n - a); fin = a + T >= n; src, dst = bufs[k % 2], bufs[(k + 1) % 2]
        for i in range(len(offs)):
            N["si"][i] = (src.data_ptr() + 2 * offs[i]) if have else None
            N["so"][i] = None if fin else dst.data_ptr() + 2 * offs[i]
        rc = lib.vvn_net_run_T(N["id"], wav.data_ptr() + 2 * a, T, 1 if fin else 0, out.data_ptr(), N["si"], N["sil"], N["so"], N["sol"], ctypes.byref(to))
        if rc: raise RuntimeError(f"vv_native: vvn_net_run_T(aenc) failed ({rc})")
        parts.append(out[: to.value * D].clone().view(to.value, D)); have = True
    return torch.cat(parts)


def connector(conn, x):
    """A SpeechConnector natively: x [T, Cin] bf16 -> [T, H] bf16."""
    x = x.contiguous(); T, Cin = x.shape; H = conn.fc1.weight.shape[0]
    ws = [conn.fc1.weight.data, conn.fc1.bias.data, conn.norm.weight.data, conn.fc2.weight.data, conn.fc2.bias.data]
    if x.dtype != torch.bfloat16 or any(w.dtype != torch.bfloat16 or not w.is_contiguous() for w in ws): raise RuntimeError("vv_native: connector wants bf16")
    out = torch.empty(T, H, device=x.device, dtype=torch.bfloat16)
    rc = _lib().vvn_connector(x.data_ptr(), out.data_ptr(), T, Cin, H, *[w.data_ptr() for w in ws], float(conn.norm.variance_epsilon))
    if rc: raise RuntimeError(f"vv_native: vvn_connector failed ({rc})")
    return out


def uninstall_nets(model):
    at, st = model.model.acoustic_tokenizer, model.model.semantic_tokenizer
    if "orig" in _N.get("dec", {}):
        del at.__dict__["decode"]; del st.__dict__["encode"]; del _N["dec"]["orig"]; del _N["enc"]["orig"]


def patch(fn):
    """Point every built generate at `fn` in place of vv_fast._dual_forward (the edited generate holds it in its own globals)."""
    import gc, types
    vv_fast._dual_forward_py = getattr(vv_fast, "_dual_forward_py", vv_fast._dual_forward)
    n = 0
    for f in gc.get_objects():
        if isinstance(f, types.FunctionType) and f.__name__ == "generate" and "_dual_forward" in f.__globals__ and f.__globals__ is not vars(vv_fast):
            f.__globals__["_dual_forward"] = fn; n += 1
    vv_fast._dual_forward = fn
    return n


def install(model):
    bind(model); py = getattr(vv_fast, "_dual_forward_py", vv_fast._dual_forward)
    def native_or_python(m, pin, nin):
        r = dual_forward(m, pin, nin)
        return r if r is not None else py(m, pin, nin)
    return patch(native_or_python)


def uninstall():
    if hasattr(vv_fast, "_dual_forward_py"): patch(vv_fast._dual_forward_py)
