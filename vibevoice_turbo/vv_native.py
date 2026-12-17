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
STATS = {"native": 0, "fallback": 0, "why": {}}
_S = {"lib": None, "model": None, "keep": None, "L": 0, "tab": 0, "patched": []}
_P = ctypes.c_void_p


def _lib():
    if _S["lib"] is None:
        torch.zeros(1, device="cuda")   # torch's context first
        lib = ctypes.CDLL(LIB)
        lib.vvn_lm_create.argtypes = [ctypes.c_int] * 5 + [ctypes.c_float, ctypes.c_int]
        lib.vvn_lm_set_layer.argtypes = [ctypes.c_int] + [_P] * 12
        lib.vvn_lm_set_final.argtypes = [_P, _P, _P, ctypes.c_int]
        lib.vvn_lm_step.argtypes = [_P, _P, _P, ctypes.c_int, _P, _P, _P, _P, _P]
        rc = lib.vvn_init()
        if rc: raise RuntimeError(f"vv_native: vvn_init failed ({rc})")
        _S["lib"] = lib
    return _S["lib"]


def _table(model, n):
    lm = model.model.language_model
    like = torch.zeros(1, 1, 1, device=next(lm.parameters()).device, dtype=torch.bfloat16)
    cos, sin = lm.rotary_emb(like, torch.arange(n, device=like.device)[None])
    return cos[0].contiguous(), sin[0].contiguous()


def bind(model, max_rows=2, table=16384):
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
              kp=(_P * (2 * cfg.num_hidden_layers))(), vp=(_P * (2 * cfg.num_hidden_layers))(), cap=(ctypes.c_int * 2)(), n=(ctypes.c_int * 2)(), pos=(ctypes.c_int * 2)())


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
    """The step's inputs if this call can run natively, else None: (embs, caches, B)."""
    if _S["model"] is not model: return _no("not bound")
    embs, caches = [], []
    for d in (pin, nin):
        emb = d.get("inputs_embeds")
        if emb is None: emb = model.model.get_input_embeddings()(d["input_ids"])
        if emb.shape[1] != 1: return _no("more than one new token")
        c = d["past_key_values"]
        if type(c) is not vv_fast.SlabCache or len(c._bk) != _S["L"]: return _no("cache is not a filled SlabCache")
        if len(set(c._n)) != 1 or len({b.shape[2] for b in c._bk}) != 1: return _no("slab layers differ in length")
        embs.append(emb.reshape(emb.shape[0], -1).contiguous()); caches.append(c)
    B = embs[0].shape[0]
    if B != 1 or embs[1].shape[0] != B: return _no("batch is not 1")
    if embs[0].dtype != torch.bfloat16: return _no("inputs are not bf16")
    if max(c._n[0] for c in caches) + 1 >= _S["tab"]: return _no("position beyond the RoPE table")
    return embs, caches, B


def step(embs, caches, B, pos=None):
    """Run the native step on prepared inputs; writes the new key/value rows but does not count them. Returns out [2B, H]."""
    S = _S
    for c in caches: _reserve(c)
    for i in range(S["L"]):
        for s, c in enumerate(caches):
            S["kp"][2 * i + s] = c._bk[i].data_ptr(); S["vp"][2 * i + s] = c._bv[i].data_ptr()
    for s, c in enumerate(caches):
        S["cap"][s] = c._bk[0].shape[2]; S["n"][s] = c._n[0]; S["pos"][s] = c._n[0] if pos is None else pos[s]
    out = torch.empty(2 * B, S["H"], device=embs[0].device, dtype=torch.bfloat16)
    rc = S["lib"].vvn_lm_step(embs[0].data_ptr(), embs[1].data_ptr(), out.data_ptr(), B, S["kp"], S["vp"], S["cap"], S["n"], S["pos"])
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
    embs, caches, B = pr
    out = step(embs, caches, B); count(caches); STATS["native"] += 1
    hp, hn = out[:B].unsqueeze(1), out[B:].unsqueeze(1)
    return (VibeVoiceCausalLMOutputWithPast(logits=model.lm_head(hp[:, -1:, :]), past_key_values=caches[0], last_hidden_state=hp),
            VibeVoiceCausalLMOutputWithPast(logits=None, past_key_values=caches[1], last_hidden_state=hn))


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
