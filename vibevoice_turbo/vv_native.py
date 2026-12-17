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
STATS = {"native": 0, "fallback": 0, "why": {}, "diff_native": 0, "diff_fallback": 0}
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
        lib.vvn_diff_create.argtypes = [ctypes.c_int] * 4 + [ctypes.c_float, ctypes.c_int]
        lib.vvn_diff_set_layer.argtypes = [ctypes.c_int] + [_P] * 5
        lib.vvn_diff_set_final.argtypes = [_P] * 4
        lib.vvn_diff_run.argtypes = [_P, _P, _P, ctypes.c_int, ctypes.c_int, _P, _P, ctypes.c_float]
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
    if _D["head"] is not head or vv_fast._ROWGEN[0] is None or condition.shape[0] != 1 or condition.dtype != torch.bfloat16:
        STATS["diff_fallback"] += 1; return None
    cond = torch.cat([condition, neg_condition], dim=0).to(head.device).contiguous()
    rl = rows if isinstance(rows, list) else rows.tolist()
    noise = torch.cat([torch.randn(1, _D["Dl"], generator=vv_fast._ROWGEN[0][r], device=cond.device, dtype=torch.float32) for r in rl]).to(cond).contiguous()
    st, temb = vv_fast._diff_tables(model, head, cond)
    if _D["coef_key"] is not st:
        co = solver_coefficients(model.model.noise_scheduler, st)
        _D["coef"] = (ctypes.c_float * (5 * len(co)))(*[v for r in co for v in r]); _D["coef_key"] = st; _D["coef_rows"] = co
    if _D["temb_key"] is not temb:
        tk = [t.contiguous() for t in temb]
        if any(t.shape != cond.shape or t.dtype != torch.bfloat16 for t in tk): STATS["diff_fallback"] += 1; return None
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
