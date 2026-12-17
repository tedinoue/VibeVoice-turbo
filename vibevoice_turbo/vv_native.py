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
        lib.vvn_diff_create.argtypes = [ctypes.c_int] * 4 + [ctypes.c_float, ctypes.c_int]
        lib.vvn_diff_set_layer.argtypes = [ctypes.c_int] + [_P] * 5
        lib.vvn_diff_set_final.argtypes = [_P] * 4
        lib.vvn_diff_run.argtypes = [_P, _P, _P, ctypes.c_int, ctypes.c_int, _P, _P, ctypes.c_float]
        lib.vvn_net_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_float]
        lib.vvn_net_add_conv.argtypes = [ctypes.c_int] * 7 + [_P, _P]
        lib.vvn_net_add_block.argtypes = [ctypes.c_int] * 5 + [_P] * 10
        lib.vvn_net_finish.argtypes = [ctypes.c_int]
        lib.vvn_net_run.argtypes = [ctypes.c_int, _P, _P, _P, _P, _P, _P]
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
    embs, caches, pos, ks = [], [], [], []
    for d in (pin, nin):
        emb = d.get("inputs_embeds")
        if emb is None: emb = model.model.get_input_embeddings()(d["input_ids"])
        if emb.shape[1] != 1: return _no("more than one new token")
        c = d["past_key_values"]
        if type(c) is not vv_fast.SlabCache or len(c._bk) != _S["L"]: return _no("cache is not a filled SlabCache")
        if len(set(c._n)) != 1 or len({b.shape[2] for b in c._bk}) != 1: return _no("slab layers differ in length")
        if emb.shape[0] != 1: return _no("batch is not 1")
        n = c._n[0]; am, pid = d.get("attention_mask"), d.get("position_ids")
        if am is None:
            p_, s_ = (int(pid.reshape(-1)[-1]) if pid is not None else n), 0
        else:
            if am.shape[-1] != n + 1: return _no("attention mask length is not the cache length + 1")
            a0 = am[0].long(); q = [a0.sum(), a0.argmax()] + ([pid.reshape(-1)[-1].to(a0.device)] if pid is not None else [])
            v = torch.stack(q).tolist()
            if v[0] != n + 1 - v[1]: return _no("attention mask is not zeros then ones")
            s_ = v[1]; p_ = v[2] if pid is not None else n
        embs.append(emb.reshape(emb.shape[0], -1).contiguous()); caches.append(c); pos.append(p_); ks.append(s_)
    B = 1
    if embs[0].dtype != torch.bfloat16: return _no("inputs are not bf16")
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
            if type(c) is not torch.nn.Conv1d or c.groups != 1 or c.dilation[0] != 1 or not m.causal: raise RuntimeError("vv_native: unexpected conv")
            rc = lib.vvn_net_add_conv(nid, 0, c.in_channels, c.out_channels, c.kernel_size[0], c.stride[0], m.context_size, p(c.weight), p(c.bias))
            slots.append((m.layer_id, c.in_channels, m.context_size, 0, T[0])); T[0] = (T[0] + m.context_size - c.kernel_size[0]) // c.stride[0] + 1
        elif isinstance(m, Tk.SConvTranspose1d):
            c = m.convtr.convtr
            if type(c) is not torch.nn.ConvTranspose1d or c.groups != 1 or not m.causal or float(m.trim_right_ratio) != 1.0 or m.context_size != c.kernel_size[0] - 1:
                raise RuntimeError("vv_native: unexpected transposed conv")
            rc = lib.vvn_net_add_conv(nid, 1, c.in_channels, c.out_channels, c.kernel_size[0], c.stride[0], m.context_size, p(c.weight), p(c.bias))
            slots.append((m.layer_id, c.in_channels, m.context_size, 1, T[0])); T[0] = T[0] * c.stride[0]
        else:
            raise RuntimeError(f"vv_native: unexpected layer {type(m).__name__}")
        if rc: raise RuntimeError(f"vv_native: vvn_net_add_conv failed ({rc})")
    def block(b):
        m = b.mixer.conv; c = m.conv.conv
        if (type(b.norm) is not Tk.ConvRMSNorm or c.groups != c.in_channels or b.gamma is None or b.ffn_gamma is None or float(b.norm.eps) != eps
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
    if not use_cache or cache is None or sample_indices is None or latents.dtype != torch.bfloat16 or latents.numel() != _N["dec"]["C0"]: return None
    idx = _row(sample_indices)
    return None if idx is None else (latents.reshape(-1).contiguous(), idx)


def encode_args(tok, audio, cache, sample_indices, use_cache):
    if not use_cache or cache is None or sample_indices is None or audio.dtype != torch.bfloat16 or audio.numel() != _N["enc"]["T0"]: return None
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
