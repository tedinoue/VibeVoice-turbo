"""vv_rollback.py: detect a VibeVoice glitch DURING generation and roll back to re-render only the seconds involved, then
continue from there.

How: vv_fast's merged generate() source gets more anchored edits, the main one at the top of the decode loop. Every SAVE_EVERY
steps (one step = one 0.133 s audio frame) it snapshots the loop state; the guards read the audio as it streams out; on a trigger
it restores the latest snapshot at least BACK s before the estimated onset, reseeds, and carries on. Watch is one row (batch 1);
BatchWatch holds one Watch per row of a batch.

Loop state, all of it (replay mode checks that nothing is missing: a forced rollback with the RNG restored must reproduce the
no-rollback output bit for bit): input_ids, model_kwargs and negative_model_kwargs (attention masks cloned: upstream zeroes a negative
mask row in place at speech start; KV caches are SlabCaches, so restoring them is crop() to the saved length - nothing is copied),
negative_input_ids, inputs_embeds, finished_tags, correct_cnt, reach_max_step_sample, the audio-chunk count, both tokenizer streaming
caches (a dict of tensors that set()/set_to_zero() replace, never edit, so a shallow dict copy is a full snapshot), and the RNG states.

Floor tracker: the floor of a 5 s window is its quietest 20 ms frame.
Trigger when the last 5 s floor > -60 dBFS or the last two 5 s windows are both > -70. Onset = the last 20 ms frame under -70 dB
(the last clean pause), else the window start. Rollback target = onset - BACK. Per-voice floor limit (floor_limits): a row whose
reference clip has an audible floor of its own (room tone, breaths) gets both limits raised to that floor + VOICE_FLOOR_MARGIN.
Clean VibeVoice audio reaches about -94 dBFS between sentences. Lead-in limit setting (lead_limits): "strict" (the fixed -50 dB), a margin in dB
(a row whose reference clip breathes in its pauses gets the lead guard's limit on the dead air before the first word raised to that
breath + the margin; default VOICE_LEAD_MARGIN 8) or "off" (no retake for a quiet sound before the first word).

The anchors below are verbatim excerpts of VibeVoice's generate() (MIT, Copyright (c) 2025 Microsoft); see NOTICE.
"""
import types, time, numpy as np, torch
from . import vv_fast

_ANCHOR = "        for step in progress_bar:\n"
_HOOK = """        for step in progress_bar:
            if _RB[0] is not None:
                if audio_streamer is not None: raise ValueError("vv_rollback: audio_streamer cannot be used with the rollback guards (audio already streamed out cannot be taken back); pass audio_streamer=None")
                _cmd = _RB[0].tick(step, audio_chunks, finished_tags) if getattr(_RB[0], 'batched', False) else _RB[0].tick(step, audio_chunks[0])
                if _cmd == 'save':
                    _cl = lambda d: {k: (v.clone() if torch.is_tensor(v) else v) for k, v in d.items()}
                    try: _hs = (list(_held), list(_held_n), list(_held_log))   # vv_fast's tail-hold counters are loop state too
                    except NameError: _hs = None
                    _RB[0].push(dict(step=step, input_ids=input_ids.clone(), mk=_cl(model_kwargs), pkv=model_kwargs['past_key_values'].get_seq_length(),
                        neg_ids=negative_input_ids.clone(), nmk=_cl(negative_model_kwargs), npkv=negative_model_kwargs['past_key_values'].get_seq_length(),
                        emb=None if inputs_embeds is None else inputs_embeds.clone(), fin=finished_tags.clone(), cc=correct_cnt.clone(),
                        rmax=reach_max_step_sample.clone(), nch=len(audio_chunks[0]), nchs=[len(_c) for _c in audio_chunks],
                        ac=dict(acoustic_cache.cache), sc=dict(semantic_cache.cache),
                        rng=torch.cuda.get_rng_state(), crng=torch.get_rng_state(), pre=is_prefill, hold=_hs,
                        gst=None if _ROWGEN[0] is None else [_g.get_state() for _g in _ROWGEN[0]]))
                elif isinstance(_cmd, tuple) and _cmd[0] == 'inject':   # heal: load a row state carried out of another call (step 1, after its prefill)
                    _st = _cmd[1]
                    input_ids = _st['input_ids'].clone(); negative_input_ids = _st['neg_ids'].clone()
                    _pk, _npk = model_kwargs['past_key_values'], negative_model_kwargs['past_key_values']
                    model_kwargs = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in _st['mk'].items()}
                    negative_model_kwargs = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in _st['nmk'].items()}
                    _slab_load(_pk, _st['pk']); _slab_load(_npk, _st['npk'])
                    model_kwargs['past_key_values'] = _pk; negative_model_kwargs['past_key_values'] = _npk
                    inputs_embeds = None if _st['emb'] is None else _st['emb'].clone()
                    finished_tags = _st['fin'].clone(); correct_cnt = _st['cc'].clone(); reach_max_step_sample = _st['rmax'].clone()
                    audio_chunks[0][:] = list(_st['chunks'])
                    acoustic_cache.cache = dict(_st['ac']); semantic_cache.cache = dict(_st['sc'])
                    torch.cuda.set_rng_state(_st['rng']); torch.set_rng_state(_st['crng'])
                    if _ROWGEN[0] is not None and _st.get('gst') is not None: _ROWGEN[0][0].set_state(_st['gst'])
                elif isinstance(_cmd, tuple) and _cmd[0] == 'stop':   # speech guard: a row with no speech-shaped sound is ended here
                    finished_tags[_cmd[1]] = True
                    if getattr(_RB[0], 'batched', False): _RB[0].ended.add(_cmd[1])
                elif _cmd is not None:
                    _S, _keep_rng = _cmd[0], _cmd[1]
                    input_ids = _S['input_ids'].clone(); negative_input_ids = _S['neg_ids'].clone()
                    _pk, _npk = model_kwargs['past_key_values'], negative_model_kwargs['past_key_values']
                    model_kwargs = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in _S['mk'].items()}
                    negative_model_kwargs = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in _S['nmk'].items()}
                    if hasattr(_RB[0], 'nlog'):   # undo the in-place edits to the negative cache made since the snapshot, newest first (batch 1 too)
                        _keep = []
                        for _e in reversed(_RB[0].nlog):
                            if _e[1] < _S['step']: _keep.append(_e); continue
                            if _e[0] == 'shift':
                                _, _, _r, _a, _L = _e
                                for _kc, _vc in zip(_npk.key_cache, _npk.value_cache):
                                    _kc[_r, :, _a:_L - 1, :] = _kc[_r, :, _a + 1:_L, :].clone(); _vc[_r, :, _a:_L - 1, :] = _vc[_r, :, _a + 1:_L, :].clone()
                            else:
                                _, _, _li, _r, _p, _ko, _vo = _e
                                _npk.key_cache[_li][_r, :, _p, :] = _ko; _npk.value_cache[_li][_r, :, _p, :] = _vo
                        _RB[0].nlog = _keep[::-1]
                    _pk.crop(_S['pkv']); _npk.crop(_S['npkv'])
                    is_prefill = _S.get('pre', False)   # the start snapshot (step 0) is taken before the prefill: restoring it reads the prompt again
                    model_kwargs['past_key_values'] = _pk; negative_model_kwargs['past_key_values'] = _npk
                    inputs_embeds = None if _S['emb'] is None else _S['emb'].clone()
                    finished_tags = _S['fin'].clone(); correct_cnt = _S['cc'].clone(); reach_max_step_sample = _S['rmax'].clone()
                    if getattr(_RB[0], 'batched', False):   # a row carried out for a heal, or stopped, stays ended (the snapshot predates it)
                        for _r in _RB[0].ended: finished_tags[_r] = True
                    if _S.get('hold') is not None: _held, _held_n, _held_log = [list(_x) for _x in _S['hold']]   # holds spent in discarded audio come back
                    else: _held = [0] * batch_size; _held_n = [0] * batch_size; _held_log = []
                    _TAIL_LOG[:] = _held_log
                    for _i, _c in enumerate(audio_chunks):   # every row (batch 1: the one row); a row already ended keeps its audio (its Watch buffer keeps it too)
                        if not (getattr(_RB[0], 'batched', False) and _i in _RB[0].ended): del _c[_S['nchs'][_i]:]
                    acoustic_cache.cache = dict(_S['ac']); semantic_cache.cache = dict(_S['sc'])
                    if _keep_rng:
                        torch.cuda.set_rng_state(_S['rng']); torch.set_rng_state(_S['crng'])
                    if _ROWGEN[0] is not None and _S.get('gst') is not None:   # per-row streams: every row back to its snapshot state,
                        for _g, _gs in zip(_ROWGEN[0], _S['gst']): _g.set_state(_gs)
                        _RB[0].after_restore(_ROWGEN[0], _S, _keep_rng)      # then fresh streams where a take was rejected (see after_restore)
                    if len(_cmd) > 2 and _cmd[2] is not None:   # heal: carry row _r out at this exact state, then stop it in this call
                        _r = _cmd[2]; _B = finished_tags.shape[0]
                        _sl = lambda t: (t[_r:_r + 1].clone() if t.dim() > 0 and t.shape[0] == _B else t.clone()) if torch.is_tensor(t) else t
                        _RB[0].healq[_r] = dict(step=_S['step'], input_ids=input_ids[_r:_r + 1].clone(), neg_ids=negative_input_ids[_r:_r + 1].clone(),
                            mk={k: _sl(v) for k, v in model_kwargs.items() if k != 'past_key_values'},
                            nmk={k: _sl(v) for k, v in negative_model_kwargs.items() if k != 'past_key_values'},
                            pk=[(k[_r:_r + 1].clone(), v[_r:_r + 1].clone()) for k, v in zip(_pk.key_cache, _pk.value_cache)],
                            npk=[(k[_r:_r + 1].clone(), v[_r:_r + 1].clone()) for k, v in zip(_npk.key_cache, _npk.value_cache)],
                            emb=None if inputs_embeds is None else inputs_embeds[_r:_r + 1].clone(), fin=finished_tags[_r:_r + 1].clone(),
                            cc=correct_cnt[_r:_r + 1].clone(), rmax=reach_max_step_sample[_r:_r + 1].clone(), chunks=list(audio_chunks[_r]),
                            ac={(l, 0): v for (l, i), v in acoustic_cache.cache.items() if i == _r},
                            sc={(l, 0): v for (l, i), v in semantic_cache.cache.items() if i == _r},
                            rng=torch.cuda.get_rng_state(), crng=torch.get_rng_state(),
                            gst=None if _ROWGEN[0] is None else _ROWGEN[0][_r].get_state(), net=_S['step'] - _S.get('redone', 0))
                        finished_tags[_r] = True
                        if getattr(_RB[0], 'batched', False): _RB[0].ended.add(_r)
"""
_BUDGET = [("            progress_bar = tqdm_fn(range(max_steps), desc=\"Generating\", leave=False)\n",   # the tqdm branch (verbose progress) needs it too
            "            progress_bar = tqdm_fn(range(max_steps * (8 if _RB[0] is not None else 1)), total=max_steps, desc=\"Generating\", leave=False)   # vv_rollback: room for redone steps; the bar's total stays max_steps, so callers that read it keep working\n"),
           ("            progress_bar = range(max_steps)\n",
            "            progress_bar = range(max_steps * (8 if _RB[0] is not None else 1))   # vv_rollback: redone steps need room\n"),
           ("            max_length_reached = step >= max_step_per_sample\n",
            "            max_length_reached = (step - (_RB[0].redone if _RB[0] is not None else 0)) >= max_step_per_sample   # vv_rollback: net progress\n")]
# In a batch, upstream edits the NEGATIVE KV cache in place, inside the kept history, so crop() alone cannot restore it
# (a forced rollback at batch 4 differed on the rows still running): (1) a row not diffusing while another row diffuses has
# its cache shifted right from correct_cnt; (2) speech_begin overwrites one position per row. Batch 1 never runs (1), which is why
# a forced rollback at batch 1 matches without it. BatchWatch keeps an undo log of both (nlog); the restore above applies it in reverse.
_LOG = [("""                            if start_idx + 1 < k_cache.shape[2] - 1:
                                # Shift cache for this sample
""", """                            if start_idx + 1 < k_cache.shape[2] - 1:
                                if layer_idx == 0 and getattr(_RB[0], 'batched', False): _RB[0].nlog.append(('shift', step, sample_idx, start_idx, k_cache.shape[2]))
                                # Shift cache for this sample
"""),
        ("""                        k_cache[sample_idx, :, _ro, :] = k_cache[sample_idx, :, 0, :].clone()
""", """                        if hasattr(_RB[0], 'nlog'): _RB[0].nlog.append(('poke', step, layer_idx, sample_idx, k_cache.shape[2] + _ro, k_cache[sample_idx, :, _ro, :].clone(), v_cache[sample_idx, :, _ro, :].clone()))
                        k_cache[sample_idx, :, _ro, :] = k_cache[sample_idx, :, 0, :].clone()
""")]
_RB = [None]
_gen = None
# End-cliff guard (Watch._endcliff): where vv_fast's tail hold judges a speech_end, a row whose take ends on a cliff is held one step
# too, so the next check can roll it back (applied after vv_fast._EDITS, whose tail-hold text it edits). The block runs when the tail hold is on
# or this guard is installed; only a tail-loud hold counts against the tail budget.
_CLIFF = [("""            if _TAIL[0] > 0:   # vv_fast tail hold: see vv_fast._TAIL
""", """            if _TAIL[0] > 0 or _RB[0] is not None:   # vv_fast tail hold: see vv_fast._TAIL (also runs, with the hold off, for the end-cliff guard)
"""),
          ("""                    if _held[_r] < _TAIL[0] and _held_n[_r] < 3 * _TAIL[0] and audio_chunks[_r] and _tail_loud(audio_chunks[_r][-1]):
""", """                    _tl = _TAIL[0] > 0 and _held[_r] < _TAIL[0] and _held_n[_r] < 3 * _TAIL[0] and audio_chunks[_r] and _tail_loud(audio_chunks[_r][-1])
                    if _tl or (_RB[0] is not None and audio_chunks[_r] and (_RB[0].end_cliff(_r, audio_chunks[_r]) if getattr(_RB[0], 'batched', False) else _RB[0].end_cliff(audio_chunks[_r]))):
"""),
          ("""                        _held[_r] += 1; _held_n[_r] += 1; _held_log.append((step, _r))
""", """                        if _tl: _held[_r] += 1; _held_n[_r] += 1; _held_log.append((step, _r))   # only a tail-loud hold spends the tail budget and shows in _TAIL_LOG
""")]


def _slab_load(c, kv):
    """heal: fill a fresh SlabCache with carried-out K/V (one row), so the call continues from that state."""
    c._bk, c._bv, c._n = [], [], []; c.key_cache, c.value_cache = [], []
    for i, (k, v) in enumerate(kv):
        L = k.shape[2]; cap = max(vv_fast.SlabCache.CAP0, 2 * L)
        bk = k.new_empty(k.shape[0], k.shape[1], cap, k.shape[3]); bk[:, :, :L] = k
        bv = v.new_empty(v.shape[0], v.shape[1], cap, v.shape[3]); bv[:, :, :L] = v
        c._bk.append(bk); c._bv.append(bv); c._n.append(L); c.key_cache.append(None); c.value_cache.append(None); c._view(i)
    c._seen_tokens = kv[0][0].shape[2]


def build():
    global _gen
    if _gen is None:
        base = vv_fast._build_merged_generate()          # the merged (and slab) source, compiled; rebuild ours from its source
        import inspect, textwrap
        import vibevoice.modular.modeling_vibevoice_inference as M
        src = textwrap.dedent(inspect.getsource(M.VibeVoiceForConditionalGenerationInference.generate))
        for old, new in vv_fast._EDITS + _CLIFF + _BUDGET + _LOG + [(_ANCHOR, _HOOK)]:
            k = src.count(vv_fast._undent(old))
            if k != 1:
                raise RuntimeError(f"vv_rollback: anchor found {k}x:\n{old[:200]}")
            src = src.replace(vv_fast._undent(old), vv_fast._undent(new))
        g = dict(vars(M)); g.update(_dual_forward=vv_fast._dual_forward, _SLAB=vv_fast._SLAB, SlabCache=vv_fast.SlabCache,
                                    _DynamicCache=vv_fast._DynamicCache, _RB=_RB, _slab_load=_slab_load,
                                    _TAIL=vv_fast._TAIL, _tail_loud=vv_fast._tail_loud, _TAIL_LOG=vv_fast._TAIL_LOG,
                                    _ROWGEN=vv_fast._ROWGEN, _sample_rows=vv_fast._sample_rows)
        exec(compile(src, "<vv_rollback generate>", "exec"), g)
        _gen = g["generate"]
    return _gen


def install(model):
    """merged_pass(model, slab=True) first; this replaces model.generate with the rollback-capable copy (inert while _RB[0] is None)."""
    if not vv_fast._SLAB[0]:
        raise RuntimeError("vv_rollback needs vv_fast.merged_pass(model, slab=True): restoring the KV caches is SlabCache.crop()")
    model.generate = types.MethodType(build(), model)
    return model


# AST music guard (in the engine's process, on the GPU): AudioSet's music classes on each row's last 2 s, scored once a second.
# Measured on an internal corpus of 148 takes at threshold 0.1 (see README, "The guards"); the default 0.15 was not evaluated
# separately. Off unless the guard list includes "ast" (not in DEFAULT_GUARDS).
# Downloads AST_NAME from the Hugging Face Hub on first use (BSD-3-Clause per its model card). A hit is a music trigger: _music_act's retries.
# AST_DTYPE: the classifier's weights and inputs on the GPU (the CPU always runs float32); float32 GEMMs run without tensor cores.
# AST_EVERY: seconds of new audio between scores of a row (Watch.AST_EVERY_S). In a batch, every row due at a check is scored in one call.
DEFAULT_GUARDS = ("floor", "gap", "lowband", "deadair", "music", "lead", "speech", "click", "dropout", "endcliff")
_AST = {}
AST_NAME, AST_THR, AST_WIN, AST_EVERY = "MIT/ast-finetuned-audioset-10-10-0.4593", 0.15, 2.0, 1.0
AST_DTYPE = torch.float16   # float16 vs float32 on 581 raw takes: max |dp| 0.0019, decisions identical at 0.1, 1 of 581 differs at 0.15 (0.1498 vs 0.1502)
def _ast_model():
    dev = "cuda" if torch.cuda.is_available() else "cpu"; dt = AST_DTYPE if dev == "cuda" else torch.float32
    if "m" in _AST and _AST["dtype"] != dt:
        _AST.clear()                                         # AST_DTYPE changed: load again from the float32 weights
    if "m" not in _AST:
        from transformers import ASTFeatureExtractor, ASTForAudioClassification
        import re as _re
        m = ASTForAudioClassification.from_pretrained(AST_NAME).eval().to(dev, dt); lab = m.config.id2label
        # picks AudioSet class names from the model's fixed 527-label list (a taxonomy lookup); the label set used for the README figures.
        speech = {"Speech", "Male speech, man speaking", "Female speech, woman speaking", "Child speech, kid speaking", "Conversation", "Narration, monologue",
                  "Babbling", "Speech synthesizer", "Inside, small room", "Inside, large room or hall", "Silence"}
        mus = sorted(i for i, l in lab.items() if _re.search(r"music|musical|instrument|piano|guitar|string|orchestra|synthesizer|singing|choir|chant|drum|bell|chime|tone|organ|keyboard", l, _re.I) and l not in speech)
        _AST.update(m=m, fe=ASTFeatureExtractor.from_pretrained(AST_NAME), dev=dev, dtype=dt, mus=torch.tensor(mus, device=dev))
    return _AST

def ast_music_scores(xs24):
    """Max of AST's music-class probabilities over each window of 24 kHz audio (numpy float32), all windows in one forward."""
    A = _ast_model(); from scipy.signal import resample_poly
    x = [resample_poly(x24, 2, 3).astype(np.float32) for x24 in xs24]          # 24 kHz -> 16 kHz
    f = A["fe"](x, sampling_rate=16000, return_tensors="pt")
    with torch.no_grad():
        lg = A["m"](**{k: (v.to(A["dev"], A["dtype"]) if v.is_floating_point() else v.to(A["dev"])) for k, v in f.items()}).logits
        p = torch.sigmoid(lg.float())
    return p[:, A["mus"]].max(1).values.tolist()                               # one device-to-host copy for every window

def ast_music_score(x24):
    """Max of AST's music-class probabilities over one window of 24 kHz audio (numpy float32)."""
    return ast_music_scores([x24])[0]


# Per-voice floor limit. The floor guard's fixed limits (rule 1: the last 5 s window's floor over -60 dB; rule 2: the last two
# windows both over -70) assume a reference clip with near-silent pauses, so that takes reach about -94 dB between sentences. A
# clip with audible room tone or breaths between words gives takes with the same floor (the model reproduces it), and the fixed
# limits then read the voice itself as noise; no rollback can remove it. So each row's limits are raised to the floor of its own
# reference clip plus VOICE_FLOOR_MARGIN, measured with the guard's own statistics (README, "Per-voice floor limit"):
#   rule 1 limit = max(-60, the clip's loudest 5 s window floor + VOICE_FLOOR_MARGIN)
#   rule 2 limit = max(-70, the clip's loudest pair of adjacent 5 s window floors (the lower of the two) + VOICE_FLOOR_MARGIN)
# A clip with quiet pauses keeps the fixed limits exactly (same code path, same decisions). A noise bed over the voice's own
# floor + margin still fires.
FLOOR_FIXED = (-60.0, -70.0)       # rule 1, rule 2
# 5 dB: over the demo-voice takes whose limits a voice floor raises (rule 1: 22 takes, rule 2: 29; VibeVoice-1.5B and -7B), a take's
# floor sat at most 3.42 dB (rule 1) and 3.32 dB (rule 2) over its clip's; the larger rounded up to a whole dB, + 1. README has the table.
VOICE_FLOOR_MARGIN = 5.0
NORM_DBFS = -25.0                  # upstream's AudioNormalizer target: the processor scales every voice clip to this RMS
_VF = {}                           # memo: (real path, size, mtime) -> clip_floor() of that file


def _load_voice(v, sr=24000):
    """A voice clip as the model hears it: mono, 24 kHz, scaled like upstream's AudioNormalizer (RMS to -25 dBFS, then down
    if any sample would clip). v: a path, or a numpy array already at 24 kHz."""
    if isinstance(v, (str, bytes)) or hasattr(v, "__fspath__"):
        import soundfile as _sf
        x, r = _sf.read(v, dtype="float32", always_2d=True); x = x.mean(1)
        if r != sr:
            from scipy.signal import resample_poly
            from math import gcd
            g = gcd(r, sr); x = resample_poly(x, sr // g, r // g).astype(np.float32)
    else:
        x = np.asarray(v, dtype=np.float32).reshape(-1)
    x = x * (10 ** (NORM_DBFS / 20) / (np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-6))
    m = np.abs(x).max() if len(x) else 0.0
    return (x / (m + 1e-6) if m > 1.0 else x).astype(np.float32)


def clip_floor(x, normalize=True):
    """The floor guard's own statistics over a whole clip (24 kHz): 20 ms frames in dBFS as Watch._frame_db computes them, the
    floor of a 5 s window = its quietest frame, every window end (one frame apart; the guard sees a subset of these).
    rule1 = the loudest single-window floor; rule2 = the loudest value of min(two adjacent windows), what rule 2 compares.
    A clip shorter than 5 s counts as one window (rule1 = rule2 = its quietest frame); one shorter than 10 s has rule2 = rule1.
    normalize: scale x as the processor scales a voice clip first (True for a reference clip, False for a take)."""
    x = _load_voice(x) if normalize else np.asarray(x, dtype=np.float32).reshape(-1)
    h = Watch.SR // Watch.F; n = len(x) // h; k = int(Watch.WIN * Watch.F)
    if n == 0: return {"rule1": None, "rule2": None, "s": round(len(x) / Watch.SR, 2)}
    db = 20 * np.log10(np.sqrt((x[: n * h].reshape(n, h).astype(np.float64) ** 2).mean(1)) + 1e-9)
    if n < k: g1 = g2 = float(db.min())
    else:
        w = np.lib.stride_tricks.sliding_window_view(db, k).min(1)        # w[i] = floor of frames i .. i+k-1
        g1 = float(w.max()); g2 = float(np.minimum(w[k:], w[:-k]).max()) if len(w) > k else g1
    return {"rule1": round(g1, 2), "rule2": round(g2, 2), "s": round(len(x) / Watch.SR, 2)}


def voice_floor(v):
    """clip_floor() of a reference clip (path or 24 kHz array), memoised per file by (real path, size, mtime): ~ms to measure,
    so it is not stored on disk; an edited file is measured again."""
    if not (isinstance(v, (str, bytes)) or hasattr(v, "__fspath__")): return clip_floor(v)
    import os as _os
    p = _os.path.realpath(v); st = _os.stat(p); key = (p, st.st_size, st.st_mtime_ns)
    if key not in _VF: _VF[key] = clip_floor(p)
    return _VF[key]


def floor_limits(voices, on=True, margin=None):
    """The floor guard's limits for one row (one take), from its reference clips: (rule 1, rule 2) = the fixed limits, raised to
    the LOUDEST floor among the row's voices + margin. on=False: the fixed limits (the behaviour before per-voice limits).
    Returns the dict Watch(floor=...) takes; it also goes into the report as report()['floor']."""
    m = float(VOICE_FLOOR_MARGIN if margin is None else margin)
    if not on or not voices:
        return {"applied": "fixed", "limit_db": list(FLOOR_FIXED), "fixed_db": list(FLOOR_FIXED), "margin_db": None, "voices": []}
    vf = [voice_floor(v) for v in voices]
    names = [(_v if isinstance(_v, str) else "array").rsplit("/", 1)[-1] for _v in voices]
    lim = [FLOOR_FIXED[i] if not any(f[r] is not None for f in vf) else max(FLOOR_FIXED[i], round(max(f[r] for f in vf if f[r] is not None) + m, 2))
           for i, r in enumerate(("rule1", "rule2"))]
    return {"applied": "voice" if lim != list(FLOOR_FIXED) else "fixed", "limit_db": lim, "fixed_db": list(FLOOR_FIXED), "margin_db": m,
            "voices": [{"voice": nm, "floor_db": [f["rule1"], f["rule2"]], "clip_s": f["s"]} for nm, f in zip(names, vf)]}


# The lead-in limit, a setting with three modes (README, "Lead-in limit"). The lead guard's dead-air rule (Watch._lead, live) retakes
# an opening with any 10 ms frame over LEAD_AIR -50 dB before the first word, and its first-10 ms rule retakes an opening whose first
# frame is over LEAD_F0 -45 dB. A voice whose reference clip breathes audibly in its pauses can open with the same breath, and some
# users want no quiet sound before the first word retaken at all, others every one of them. So lead_limits(voices, limit=...) takes:
#   "strict"   the fixed -50 dB dead-air limit: every quiet sound before the first word is retaken (the behaviour before per-voice limits)
#   a number   a margin in dB: limit = max(-50, the loudest breath-like sound in the row's reference clips' pauses + margin), measured the
#              way the guard measures an opening (clip_lead). VOICE_LEAD_MARGIN, 8 dB, is the default
#   "off"      no lead-in rule fires at all (dead air, first 10 ms, a long rise into the word, no silence before it): whatever comes
#              before the first word stays in the take for manual editing ("off" means off)
# In strict and margin modes only the dead-air comparison moves. Where the first word starts (60 ms over LEAD_ON -35 dB), its rise (frames over -50 joined to it, at
# most LEAD_RISE 0.3 s) and the LEAD_MIN 80 ms of silence keep their fixed values in every mode, so a sound that runs straight into the
# first word is judged exactly as before. A clip whose pauses are dead air keeps the fixed limit exactly in the margin mode.
LEAD_FIXED = -50.0                 # Watch.LEAD_AIR
# 8 dB: a default to try. The margin that clears the dead-air sounds at a raised voice's own clip level is
# 1 dB (S1c: Maya's at-level sounds sat at most 0.3 dB over her clip's -44.68), but her seed-1 openings (an 0.2 s inhale at -38.5 and
# -37.6 dB) need 7.1 dB and more of her openings' sounds come at the same levels from clips with no breath in their pauses
# (Alice, Carter, Samuel, Bowen: -49..-28 dB), and hand-marked lead-in effects in finished takes sat at -47..-34 dB, so each dB of
# margin lets more of them through. README, "Lead-in limit", has the tables.
VOICE_LEAD_MARGIN = 8.0
LEAD_SOUND_MIN = 0.05              # a sound in a clip's pause counts when it lasts this long (s); demo clips: counted 0.05-0.29 s, left out 0.01-0.04
_VL = {}                           # memo: (real path, size, mtime) -> clip_lead() of that file


def _runs(m):
    """[(start, end)] of the runs of True in a boolean array."""
    d = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0].tolist(), np.where(d == -1)[0].tolist()))


def clip_lead(x, normalize=True):
    """The lead guard's dead-air statistic over a whole clip (24 kHz): 10 ms frames in dBFS as Watch._lead computes them. Each word
    as the guard finds the first word (LEAD_ONRUN 60 ms over LEAD_ON -35 dB) and its rise (the frames over LEAD_AIR joined to it,
    walked back as the guard does). A pause = the frames between the previous word's tail and the next word's rise; the tail = the
    frames over LEAD_AIR joined to the previous word, plus any sound that follows it after less than LEAD_MIN of quiet (a final
    consonant after its closure: the guard never sees a previous word). A sound in a pause = a run of frames over LEAD_AIR; it counts
    when it lasts LEAD_SOUND_MIN or more and stays under LEAD_ON (a breath or room noise; a click, or a fragment as loud as a word,
    is not the voice's dead air). Returns {"lead": the loudest counted sound's loudest frame (None: the pauses are dead air),
    "sounds": [[t, length s, dB], ...] counted, "s": clip seconds}. normalize: scale x as the processor scales a voice clip first."""
    W = Watch
    x = _load_voice(x) if normalize else np.asarray(x, dtype=np.float32).reshape(-1)
    h = W.SR // 100; n = len(x) // h
    if n == 0: return {"lead": None, "sounds": [], "s": round(len(x) / W.SR, 2)}
    db = 20 * np.log10(np.sqrt((x[: n * h].reshape(n, h).astype(np.float64) ** 2).mean(1)) + 1e-9)
    words = [r for r in _runs(db > W.LEAD_ON) if r[1] - r[0] >= W.LEAD_ONRUN]; gap = int(round(W.LEAD_MIN * 100)); snd = []
    for k, (o, _) in enumerate(words):
        p = words[k - 1][1] if k else 0
        a = o
        while a > p and db[a - 1] > W.LEAD_AIR: a -= 1
        b = p
        if k:
            while b < a and db[b] > W.LEAD_AIR: b += 1
            while True:
                s = _runs(db[b:a] > W.LEAD_AIR)
                if s and s[0][0] < gap: b += s[0][1]
                else: break
        for s, e in _runs(db[b:a] > W.LEAD_AIR):
            m = float(db[b + s: b + e].max())
            if (e - s) / 100 >= LEAD_SOUND_MIN and m <= W.LEAD_ON: snd.append([round((b + s) / 100, 2), round((e - s) / 100, 2), round(m, 2)])
    return {"lead": max(s[2] for s in snd) if snd else None, "sounds": snd, "s": round(len(x) / W.SR, 2)}


def voice_lead(v):
    """clip_lead() of a reference clip (path or 24 kHz array), memoised per file by (real path, size, mtime), as voice_floor()."""
    if not (isinstance(v, (str, bytes)) or hasattr(v, "__fspath__")): return clip_lead(v)
    import os as _os
    p = _os.path.realpath(v); st = _os.stat(p); key = (p, st.st_size, st.st_mtime_ns)
    if key not in _VL: _VL[key] = clip_lead(p)
    return _VL[key]


def lead_mode(limit):
    """The lead-in limit setting -> ("strict", None) | ("margin", dB) | ("off", None). Accepts "strict", "off" (any case, spaces
    around), a number or a numeric string (the margin in dB), True (the default margin) and False (strict: the S1c "voice_lead"
    switch). Anything else raises ValueError."""
    v = limit
    if isinstance(v, bool): return ("margin", float(VOICE_LEAD_MARGIN)) if v else ("strict", None)
    if isinstance(v, str):
        t = v.strip().lower()
        if t in ("strict", "off"): return (t, None)
        try: v = float(t)
        except ValueError: pass
    if isinstance(v, (int, float)) and np.isfinite(v): return ("margin", float(v))
    raise ValueError(f"lead-in limit {limit!r}: expected \"strict\", \"off\" or a margin in dB")


def lead_limits(voices, on=True, margin=None, limit=None):
    """The lead guard's lead-in limit for one row (one take), from its reference clips, as the setting `limit` says (lead_mode): "strict"
    -> the fixed -50 dB; a number -> max(-50, the LOUDEST lead-in level among the row's voices + that margin in dB); "off" -> no limit
    (limit_db None: Watch skips the dead-air and first-10 ms rules). limit=None: the S1c arguments, on=False -> strict, else
    the margin (default VOICE_LEAD_MARGIN). Returns the dict Watch(lead=...) takes; it also goes into the report as report()['lead']:
    {mode: strict | margin | off, applied: fixed | voice | off, limit_db, fixed_db, margin_db, voices}."""
    mode, m = lead_mode(limit if limit is not None else ("strict" if not on else float(VOICE_LEAD_MARGIN if margin is None else margin)))
    if mode == "off":
        return {"mode": "off", "applied": "off", "limit_db": None, "fixed_db": LEAD_FIXED, "margin_db": None, "voices": []}
    if mode == "strict" or not voices:
        return {"mode": mode, "applied": "fixed", "limit_db": LEAD_FIXED, "fixed_db": LEAD_FIXED, "margin_db": m, "voices": []}
    vl = [voice_lead(v) for v in voices]
    names = [(_v if isinstance(_v, str) else "array").rsplit("/", 1)[-1] for _v in voices]
    lv = [f["lead"] for f in vl if f["lead"] is not None]
    lim = LEAD_FIXED if not lv else max(LEAD_FIXED, round(max(lv) + m, 2))
    return {"mode": "margin", "applied": "voice" if lim != LEAD_FIXED else "fixed", "limit_db": lim, "fixed_db": LEAD_FIXED, "margin_db": m,
            "voices": [{"voice": nm, "lead_db": f["lead"], "clip_s": f["s"]} for nm, f in zip(names, vl)]}


class Watch:
    """mode 'dry': detect and log only. 'replay': at step FORCE_AT restore the snapshot ~FORCE_BACK steps earlier WITH the RNG state
    (the output must equal the no-rollback run). 'live': detection-driven rollback, reseeding after each one."""
    # INC_S: a trigger this soon after the last rollback point is the same incident (escalates). Glitches are usually under 5 s.
    # 8 s: the floor guard needs a whole 5 s window above -60 dB to fire, so a repeat of the same glitch is detected ~5.5-6 s after the
    # rollback point (plus up to 0.53 s between checks); 6 s would have made most floor repeats look new. A new glitch
    # more than 8 s after the rollback point is a new incident.
    INC_S = 8.0
    SR, F, SAVE_EVERY, CHECK_EVERY, WIN, BACK, MAX_TRIES, GAP_FRAMES, GAP_HI, DEAD_CAP, DEAD_KEEP = 24000, 50, 8, 4, 5.0, 2.0, 3, 15, 30, 2.0, 0.8   # GAP_HI is 30 because clean pauses between filler words ('um', 'er') scored up to 39

    def __init__(self, mode="dry", seed=1234, force_at=None, force_back=40, log=print, back=None, keep_dir=None, guards=("floor", "gap", "lowband", "deadair", "music", "lead", "speech", "click", "dropout", "endcliff"),
                 heal=False, split=False, inject=None, floor=None, lead=None):
        if back is not None: self.BACK = back
        # floor: this row's floor-guard limits, floor_limits(voices) (per-voice, from its reference clips); None = the fixed -60 / -70
        self.floor = floor if floor is not None else floor_limits([], on=False)
        self.FLOOR1, self.FLOOR2 = (float(v) for v in self.floor["limit_db"])
        # lead: this row's lead-in limit, lead_limits(voices, limit=...) (from its reference clips); None = strict: the fixed -50.
        # LEAD_LIMIT None (mode "off"): the dead-air and first-10 ms rules never fire
        self.lead = lead if lead is not None else lead_limits([], limit="strict")
        self.LEAD_LIMIT = None if self.lead["limit_db"] is None else float(self.lead["limit_db"])
        # heal: when this row gives up, carry it out of the call at its deepest retry point (healq) instead of accepting;
        # the caller continues it alone at batch 1 (inject). split: the replay test's forced rollback also carries the row out.
        self.heal, self.split, self.inject, self.healq = heal, split, inject, {}
        import os as _os; self.debug = _os.environ.get("VV_RB_DEBUG") == "1"
        self.guards = set(guards); self.judged = set(); self.spans = {}; self.counts = {}; self.low_from = 0; self.low_run = 0; self.click_from = 0; self.drop_from = 1   # every guard is its own switch
        self._fq = np.fft.rfftfreq(2048, 1 / self.SR); self._hann = np.hanning(2048)
        from scipy.signal import butter
        self._hp = butter(4, 60, btype="highpass", fs=self.SR, output="sos")
        self.keep_dir = keep_dir   # optional: save each rejected attempt (from 1 s before the rollback point) so it can be heard
        self.mode, self.seed, self.force_at, self.force_back, self.log = mode, seed, force_at, force_back, log
        self.buf = np.zeros(0, np.float32); self.nch = 0; self.snaps = []; self.tries = {}; self.events = []
        self.immune_until = 0.0; self.rollbacks = 0; self.forced = False; self.steps = 0; self.redone = 0; self.cur = 0
        self.anchor = None   # once rolled back to a point, later triggers in the same incident retry from it, never earlier
        self.row = 0         # BatchWatch: this watcher's row in the batch
        self.gave_up = None; self.redone_s = 0.0   # rollback budget: see GIVE_UP
        self.inc_n = 0; self.inc_onset = 0.0        # escalation: retries in this incident, and where it first showed
        self.issues = []     # what the caller gets back - every issue left in the audio, with time codes (report())
        self.mus_from = 0; self.mus_hist = []; self.tone_a = None; self.tone_f = []   # music guard scan state (frames of MUS_HOP)
        self.qc_hist = []    # music guard rule 3 (quiet chord): peak masks of the current run of quiet frames
        self.lead_done = False   # lead-in blip guard: the take's opening has been judged (once per take start)
        self.speech_done = False; self.nospeech_n = 0; self.stopped = None; self.error = None   # speech guard (see _speech)
        self.reseeds = 0     # per-row streams: how many times this row drew a fresh stream (see reseed_rows)
        self.nlog = []       # batch 1: in-place negative-cache pokes since the oldest snapshot (BatchWatch keeps its own)
        self.cliff_from = 1; self.cliff_pending = None; self.cliff_holds = 0   # end-cliff guard (see _endcliff)
        self.mus_n = 0; self.mus_total = 0; self.mus_anchor = None; self.mus_redone_s = 0.0; self.mus_onset = 0.0; self.mus_done = False   # music's own retries (see _music_act)
        self.lead_n = 0; self.lead_left = False   # lead-in's own retakes (see _lead_act)
        self.in_batch = False   # BatchWatch sets it for rows of a batch of 2 or more
        self.lead_bad = False   # an opening left in after its retakes; unlike lead_left, a cut doesn't clear it, only a clean opening does
        self.ast_from = 0; self.ast_s = 0.0   # AST music guard: buffer position scored up to, and seconds spent scoring

    def reseed_rows(self, G):
        """Per-row streams (vv_fast._ROWGEN): after a rollback this row draws a fresh stream, distinct from every earlier one."""
        self.reseeds += 1; G[self.row if len(G) > 1 else 0].manual_seed(self.seed + 7919 * self.reseeds)

    def after_restore(self, G, S, keep):
        """Batch 1: a live rollback draws fresh; a replay (keep) keeps the restored stream."""
        if not keep: self.reseed_rows(G)

    # Efficiency: the audio buffer was rebuilt with np.concatenate for every 0.133 s chunk (the whole take copied per
    # chunk, per row: O(n^2), ~13 GB of copying for a 190 s take) and _floors recomputed every 20 ms frame's level in float64 over the
    # whole take at every check, inline in the decode loop. Now: a growable store (append in place, truncate = shorter length, no copy)
    # and per-frame levels computed once per frame (the same float64 arithmetic, so the same values).
    @property
    def buf(self):
        return self._store[: self._n]

    @buf.setter
    def buf(self, v):
        v = np.asarray(v, dtype=np.float32)
        st = getattr(self, "_store", None)
        if st is not None and v.base is st and v.__array_interface__["data"][0] == st.__array_interface__["data"][0]:
            self._n = len(v); self._dbn = min(self._dbn, len(v) // (self.SR // self.F)); return   # a prefix (truncation): no copy
        self._store = np.empty(max(2 * len(v), 30 * self.SR), np.float32); self._store[: len(v)] = v; self._n = len(v)
        self._dbs = np.empty(len(self._store) // (self.SR // self.F) + 1); self._dbn = 0

    def _append(self, x):
        need = self._n + len(x)
        if need > len(self._store):
            ns = np.empty(max(need, 2 * len(self._store)), np.float32); ns[: self._n] = self._store[: self._n]; self._store = ns
            d = np.empty(len(ns) // (self.SR // self.F) + 1); d[: self._dbn] = self._dbs[: self._dbn]; self._dbs = d
        self._store[self._n: need] = x; self._n = need

    def _frame_db(self):
        """dB of every whole 20 ms frame so far (frames already measured are not recomputed)."""
        h = self.SR // self.F; n = self._n // h
        if self._dbn < n:
            x = self._store[self._dbn * h: n * h].reshape(n - self._dbn, h).astype(np.float64)
            self._dbs[self._dbn: n] = 20 * np.log10(np.sqrt((x ** 2).mean(1)) + 1e-9); self._dbn = n
        return self._dbs[:n]

    def push(self, s):
        s["nbuf"] = len(self.buf); s["t"] = len(self.buf) / self.SR; s.setdefault("redone", self.redone); self.snaps.append(s)
        if len(self.snaps) > 80: self.snaps.pop(0)   # ~21 s at SAVE_EVERY 2 (what examples/serve.py sets), ~85 s at the class default 8; rollback targets reach ~15 s back at most
        if self.nlog: self.nlog = [e for e in self.nlog if e[1] >= self.snaps[0]["step"]]

    def _floors(self):
        h = self.SR // self.F; n = len(self.buf) // h
        if n == 0: return None
        db = self._frame_db(); k = int(self.WIN * self.F)
        if n < k: return None
        f1 = db[n - k:].min(); f2 = db[n - 2 * k: n - k].min() if n >= 2 * k else None
        q = np.where(db[max(0, n - 3 * k):] < self.FLOOR2)[0]  # roll back from the last truly silent moment (for this voice)
        last_clean = (max(0, n - 3 * k) + q[-1] + 1) / self.F if len(q) else None
        return f1, f2, n / self.F, last_clean

    def tick(self, step, chunks):
        self.steps += 1; self.cur = step
        if self.inject is not None and not self.inject["chunks"]:
            # Heal carried out at 0.0 s (the row's deepest retry point was the start snapshot): nothing to keep, so this call starts the
            # take FRESH, with its own start snapshot. Continuing the carried state instead would make the first chunk part of the
            # earliest snapshot, so no rollback could redraw the opening and the lead-in guard could not retry it.
            self.inject = None; self.healed_from = 0.0
            self.log("  heal from 0.0 s: nothing carried, starting the take fresh with a start snapshot")
        if self.inject is not None:                     # heal: let step 0 prefill, then load the carried state at step 1
            if step == 0: return None
            st = self.inject; self.inject = None
            self.buf = np.concatenate([c.float().reshape(-1).cpu().numpy() for c in st["chunks"]]) if st["chunks"] else np.zeros(0, np.float32)
            # net progress at the carry point (st['net'] = raw step minus the batch's redone steps then), not the raw step
            self.nch = len(st["chunks"]); self.redone = 1 - st.get("net", st["step"]); self.healed_from = len(self.buf) / self.SR
            # The carried prefix was already judged in the batch and cannot be redrawn here: start every scan at the join point (the same
            # cursor expressions _cut uses), so a fault left in the prefix does not cost a rollback to the join. immune_until stays as it was.
            nbuf = len(self.buf); hh = self.SR // self.F
            self.low_from = nbuf // hh
            self.click_from = max(0, nbuf // (self.SR // 100) - (self.CLICK_MAX + self.CLICK_QUIET + 1))
            self.drop_from = max(1, nbuf // self.DROP_H - self.DROP_BACK - 1)
            self.cliff_from = max(1, nbuf // self.CLIFF_H - self.CLIFF_RUN - 1)
            self.mus_from = max(0, (nbuf - self.MUS_N) // self.MUS_HOP - int(self.MUS_HOLD * self.SR / self.MUS_HOP)); self.ast_from = nbuf
            if nbuf >= int(self.SPEECH_S * self.SR): self.speech_done = True   # the batch passed this opening
            return ("inject", st)
        self.ingest(chunks)
        # START SNAPSHOT (a bad opening should re-roll from the very first frame and start fresh): the state at
        # the top of step 0, BEFORE the prefill (the prompt ends in speech_start, so step 0 already emits the first 0.133 s chunk; a step-1
        # snapshot sat at 0.13 s, after a 0.09 s tone had already begun). Restoring it sets is_prefill again, so the prompt is read afresh.
        # Saved once: a trigger in the first fraction of a second has a target before every other snapshot, _restore falls back to
        # snaps[0], and the take restarts from its first frame with a new seed (escalation and MAX_TRIES unchanged).
        if step == 0 and not self.snaps:
            return "save"
        if step % self.SAVE_EVERY == 0 and len(self.buf) > 0:
            return "save"
        return self.decide(step)

    def report(self):
        """The engine returns a status to the caller with time codes for each problem; the application handles it as it sees fit.
        Per segment: status 'clean' (nothing left that the guards can hear) or 'unresolved' plus every issue's start/end seconds and
        rule ('error': see _nospeech). The engine never re-rolls by itself."""
        if self.lead_bad and not any(i["rule"].startswith("lead-in") for i in self.issues):   # a cut under 2 s dropped the
            self.issues.insert(0, {"t0": 0.0, "t1": 0.0, "rule": f"lead-in: opening left in after {self.lead_n} retakes", "fixed": False})   # flag; the latch keeps it
        return {"status": "error" if self.error else ("unresolved" if self.issues else "clean"), "issues": self.issues, "error": self.error, "rollbacks": self.rollbacks,
                "redone_s": round(self.redone_s + self.mus_redone_s, 2), "gave_up": self.gave_up[1] if self.gave_up else None, "guards": sorted(self.guards),
                "stopped": self.stopped,   # speech guard: the row was ended with no speech; re-roll the segment with another seed
                "music_tries": self.mus_total, "music_left": self.mus_done, "lead_tries": self.lead_n, "lead_left": self.lead_left or self.lead_bad, "ast_s": round(self.ast_s, 2),   # music_left: music survived its retries and stays in this take
                # the floor guard's decision for this row: which limits applied (voice / fixed), the clips' floors, and how many of the
                # logged events were floor triggers (rollbacks in live mode; in dry mode one per 5 s at most)
                "floor": dict(self.floor, fires=sum(1 for e in self.events if e[1].startswith("floor"))),
                # the lead guard's dead-air limit for this row (voice / fixed) and how many logged events were lead-in triggers
                "lead": dict(self.lead, fires=sum(1 for e in self.events if e[1].startswith("lead-in")))}

    def _cut(self, s):
        """Drop this row's audio and judgements after snapshot s (a rollback to s, or the heal carry-out point)."""
        self.snaps = [x for x in self.snaps if x["t"] <= s["t"]]
        self.buf = self.buf[: s["nbuf"]]; self.nch = s["nchs"][self.row] if "nchs" in s else s["nch"]
        hh = self.SR // self.F; self.judged = {a for a in self.judged if (a + int(0.4 * self.F)) * hh <= s["nbuf"]}   # re-judge redone pauses
        self.counts = {a: c for a, c in self.counts.items() if a in self.judged}
        self.spans = {a: e for a, e in self.spans.items() if e * hh <= s["nbuf"]}
        self.low_from = min(self.low_from, s["nbuf"] // hh); self.low_run = 0   # re-scan redone audio
        self.click_from = min(self.click_from, max(0, s["nbuf"] // (self.SR // 100) - (self.CLICK_MAX + self.CLICK_QUIET + 1)))   # a verdict that used cut audio is redone
        self.drop_from = min(self.drop_from, max(1, s["nbuf"] // self.DROP_H - self.DROP_BACK - 1))   # a pending or cleared verdict that used cut audio is redone
        self.cliff_from = min(self.cliff_from, max(1, s["nbuf"] // self.CLIFF_H - self.CLIFF_RUN - 1)); self.cliff_pending = None
        self._music_reset(s["nbuf"]); self._music_forget(s["t"])
        self.issues = [i for i in self.issues if i["t0"] < s["t"]]

    def ingest(self, chunks):
        while self.nch < len(chunks):
            self._append(chunks[self.nch].float().reshape(-1).cpu().numpy()); self.nch += 1

    def truncate_to_step(self, st):
        """BatchWatch: another row rolled the whole batch back to step st; drop this row's audio and judgements after it."""
        v = [x for x in self.snaps if x["step"] <= st]
        if not v: return
        s = v[-1]; self.snaps = v; hh = self.SR // self.F
        self.buf = self.buf[: s["nbuf"]]; self.nch = s["nchs"][self.row]
        self.judged = {a for a in self.judged if (a + int(0.4 * self.F)) * hh <= s["nbuf"]}
        self.counts = {a: c for a, c in self.counts.items() if a in self.judged}
        self.spans = {a: e for a, e in self.spans.items() if e * hh <= s["nbuf"]}
        self.low_from = min(self.low_from, s["nbuf"] // hh); self.low_run = 0; self._music_reset(s["nbuf"]); self._music_forget(s["t"])
        self.click_from = min(self.click_from, max(0, s["nbuf"] // (self.SR // 100) - (self.CLICK_MAX + self.CLICK_QUIET + 1)))   # a verdict that used cut audio is redone
        self.drop_from = min(self.drop_from, max(1, s["nbuf"] // self.DROP_H - self.DROP_BACK - 1))   # a pending or cleared verdict that used cut audio is redone
        self.cliff_from = min(self.cliff_from, max(1, s["nbuf"] // self.CLIFF_H - self.CLIFF_RUN - 1)); self.cliff_pending = None
        self.issues = [i for i in self.issues if i["t0"] < s["t"]]   # audio after the restore point is redone: its issues are gone
        # an incident whose rollback point is at or after the restore point is gone with the audio; a later trigger is new
        if self.anchor is not None and self.anchor >= s["t"] - 1e-6: self.anchor = None; self.inc_n = 0
        self.immune_until = min(self.immune_until, s["t"])
        # the audio that made a guard give up, or that music was left in, is being redrawn: those guards act again (as _music_act and _nospeech do).
        # lead_bad is not cleared here: it is a latch that only a clean opening clears.
        if self.gave_up is not None and (s["step"] == 0 or s["t"] <= self.inc_onset + 1e-6): self.gave_up = None; self.anchor = None; self.inc_n = 0
        if s["step"] == 0: self.mus_done = False

    # Rollback budget (without these limits one take made 43 rollbacks at 2.2x render time with the music still there).
    # A contamination that survives MAX_TRIES fresh retries is not local: stop rolling back, finish
    # the take, and flag it for a whole-segment re-roll with another seed. Same when this row's own
    # rollbacks have redone more than REDONE_CAP of its audio (at least REDONE_MIN s). GIVE_UP = False restores the old behaviour.
    GIVE_UP, REDONE_CAP, REDONE_MIN = True, 0.25, 10.0

    def decide(self, step):
        # The speech guard acts even after another guard gave up: a take of murmur can be loud enough in its first 10 ms to spend the
        # lead guard's retries, after which every other guard would only log.
        if self.mode == "live" and "speech" in self.guards and not self.speech_done and step % self.CHECK_EVERY == 1:
            g = self._speech()
            if g is not None: return self._nospeech(g[1], len(self.buf) / self.SR)
        if self.gave_up is not None and self.mode == "live":   # keep listening after giving up, so the caller gets every time code
            if step % self.CHECK_EVERY == 1:
                if "music" in self.guards:                 # music has its own retries: another guard giving up doesn't end them (see _music_act)
                    g = self._music()
                    if g is not None and g[0] >= self.immune_until:
                        r = self._music_act(g[0], g[1], len(self.buf) / self.SR)
                        if r is not None: return r
                if "ast" in self.guards:                   # the AST music guard shares those retries
                    g = self._ast()
                    if g is not None and g[0] >= self.immune_until:
                        r = self._music_act(g[0], g[1], len(self.buf) / self.SR)
                        if r is not None: return r
                self._detect(act=False)
            return None
        if self.mode == "replay" and not self.forced and self.force_at is not None and step >= self.force_at:
            target = len(self.buf) / self.SR - self.force_back / 7.5
            r = self._restore(target, keep_rng=True, why=f"forced at step {step}")
            return r if r is None or not self.split else (r[0], r[1], self.row)
        if self.mode == "live" and self.cliff_pending is not None: return self._detect(act=True)   # end cliff: the row is held for this
        chk = step % self.CHECK_EVERY == 1   # odd steps: never the same step as a snapshot, which lands on even steps (SAVE_EVERY 2 or the class default 8)
        if self.mode == "dry" or not chk or self.mode == "replay":
            if self.mode == "dry" and chk: self._detect(act=False)
            return None
        return self._detect(act=True)

    def _gap(self):
        """Gap guard. Stings after each sentence decay before the floor guard's 5 s window closes, so this guard looks inside
        pauses. Rule, fitted on listening labels (see README, "The guards"): high-pass at 60 Hz (an inaudible DC offset
        in pauses read as perfectly "tonal"); a pause = a run under -35 dB lasting >= 0.4 s; count its frames from 0.14 s to 1.2 s that
        are above -70 dB AND tonal (spectral flatness < 0.02; breath and room noise are flat); contaminated at >= 15 such frames.
        Judged once, when the pause has closed or reached 1.2 s, so the verdict does not depend on when the check runs."""
        h = self.SR // self.F; n = len(self.buf) // h
        if n < int(0.4 * self.F) + 2: return None
        from scipy.signal import sosfilt
        lo = max(0, n - int(3 * self.WIN * self.F))
        y = sosfilt(self._hp, self.buf[max(0, lo * h - 4096): n * h].astype(np.float64))[(lo * h - max(0, lo * h - 4096)):]
        x = y[: (n - lo) * h].reshape(n - lo, h); db = 20 * np.log10(np.sqrt((x ** 2).mean(1)) + 1e-9)
        q = db < -35; i = 0; m = int(0.4 * self.F); a0, a1 = int(0.14 * self.F), int(1.2 * self.F)
        idx = np.where(q)[0]   # a sting hovering at -33..-35 dB split its pause into slivers: bridge gaps < 0.1 s
        for u, v in zip(idx[:-1], idx[1:]):
            if 1 < v - u <= 5: q[u:v] = True
        while i < len(q):
            if not q[i]: i += 1; continue
            j = i
            while j < len(q) and q[j]: j += 1
            a = lo + i
            ready = len(q) - j > 5 or j - i >= a1   # closed = sound after it for longer than the 0.1 s bridge (a blip read as 'closed' split a pause)
            if ready and j - i >= m and a > int(0.3 * self.F) and not any(x < lo + j and e > a for x, e in self.spans.items()) and i > 0:   # a run overlapping a judged pause IS that pause; a run cut by the window edge is old: skip
                self.judged.add(a); self.spans[a] = lo + j; c = 0
                for k in range(i + a0, min(j, i + a1)):
                    if db[k] > -70:
                        f = y[k * h: k * h + 1024]
                        if len(f) == 1024:
                            P = (np.abs(np.fft.rfft(f * np.hanning(1024))) ** 2 + 1e-10)[3:]
                            if np.exp(np.log(P).mean()) / P.mean() < 0.02: c += 1
                earlier = [k for k in self.counts if k < a]; prev = self.counts[max(earlier)] if earlier else 0; self.counts[a] = c
                if self.debug: self.log(f"    [judge] pause {a / self.F:.2f}s count {c} prev {prev} (buf {len(self.buf) / self.SR:.2f}s)")
                # False positives are cheap (a few seconds re-rendered); a miss costs a passage. GAP_HI is 30 because clean
                # pauses between filler words scored up to 39. A sting that carries on repeats, so: >= GAP_HI alone, or
                # >= GAP_FRAMES at two pauses in a row.
                if c >= self.GAP_HI or (c >= self.GAP_FRAMES and prev >= self.GAP_FRAMES):
                    return a / self.F, f"gap at {a / self.F:.2f}s: {c} tonal frames above -70 dB (previous pause {prev})"
            i = j
        return None

    def _lowband(self):
        """Low-band guard. Hums and effects at 40-70 Hz carry 80-100% of their energy under 150 Hz and can be loud enough
        (-25..-35 dB) to fill a pause, so the gap guard never sees them; a voice spreads its energy over its overtones.
        A run of >= 0.25 s of 20 ms frames above -45 dB with > 70% of the energy (85 ms window, DC dropped) below 80 Hz is
        not a voice. Each run is reported once."""
        h = self.SR // self.F; n = len(self.buf) // h
        fq = self._fq
        for k in range(self.low_from, n):                  # only frames not scanned yet; the run length carries over between calls
            seg = self.buf[k * h: k * h + 2048]
            if len(seg) < 2048: break
            self.low_from = k + 1
            lvl = 20 * np.log10(np.sqrt(np.mean(self.buf[k * h: k * h + h].astype(np.float64) ** 2)) + 1e-9)
            P = np.abs(np.fft.rfft(seg.astype(np.float64) * self._hann)) ** 2; P[:2] = 0
            if lvl > -45 and P[fq < 80].sum() / (P.sum() + 1e-20) > 0.7:
                self.low_run += 1
                if self.low_run == int(0.25 * self.F):
                    a = k - self.low_run + 1
                    return a / self.F, f"low band at {a / self.F:.2f}s: >70% of energy under 80 Hz for 0.25 s above -45 dB"
            else: self.low_run = 0
        return None

    def _deadair(self):
        """Dead-air guard: a blank has a maximum; the moment it runs longer, back up so the blank is in the allowed range and change
        the seed. Typical pause lengths in narration are 0.25-1.0 s. One cap for every blank inside a take (the guard cannot see
        punctuation without knowing its place in the script): DEAD_CAP 2.0 s of frames under -60 dB.
        On reaching it, the onset reported is DEAD_KEEP (0.8 s) into the blank, so the rollback keeps a blank within that range."""
        h = self.SR // self.F; n = len(self.buf) // h; k = int(self.DEAD_CAP * self.F)
        if n < k + 10: return None
        x = self.buf[(n - k) * h: n * h].astype(np.float64).reshape(k, h)
        if (20 * np.log10(np.sqrt((x ** 2).mean(1)) + 1e-9)).max() >= -60: return None
        j = n - k                                              # walk back to where this blank began
        while j > 0:
            seg = self.buf[(j - 1) * h: j * h].astype(np.float64)
            if 20 * np.log10(np.sqrt((seg ** 2).mean()) + 1e-9) >= -60: break
            j -= 1
        if j == 0: return None                                 # leading silence of the take
        keep = j / self.F + self.DEAD_KEEP
        return keep + self.BACK, f"dead air: blank since {j / self.F:.2f}s has reached {self.DEAD_CAP:.1f}s"

    CLICK_Q, CLICK_D, CLICK_MAX, CLICK_QUIET, CLICK_RISE = -48.0, 20.0, 10, 15, 3.0

    def _click(self):
        """Click guard (built for a 50 ms click at -31 dB in a -54 dB pause, rising in 0.8 ms). A click is a
        burst of <= CLICK_MAX 10 ms frames above CLICK_Q dB with >= CLICK_QUIET quiet frames (< CLICK_Q) on BOTH sides, peaking
        >= CLICK_D dB over the median of the quiet frames around it, whose largest sample is reached <= CLICK_RISE ms after the burst
        first passes 10% of it (that click rises in 0.8 ms; a short word in ~10 ms). 60 Hz high-pass first, as the gap guard.
        A /t/ or /k/ burst is followed by its vowel within ~0.1 s, so the 0.15 s of quiet required after it keeps consonants out.
        Each burst is judged once, when its trailing quiet has arrived. The rise test cut the detector's hits on an internal set of
        takes from 23 to 7 (see README, "The guards")."""
        h = self.SR // 100; n = len(self.buf) // h
        s0 = max(0, self.click_from - 40)
        if n - s0 < 2 * self.CLICK_QUIET + 1: return None
        from scipy.signal import sosfilt
        pad = min(s0 * h, 4096)
        y = sosfilt(self._hp, self.buf[s0 * h - pad: n * h].astype(np.float64))[pad:]
        db = 20 * np.log10(np.sqrt((y[: (n - s0) * h].reshape(n - s0, h) ** 2).mean(1)) + 1e-9)
        q = db < self.CLICK_Q; i = max(self.click_from - s0, self.CLICK_QUIET)
        while i < len(q):
            if q[i]: i += 1; continue
            j = i
            while j < len(q) and not q[j]: j += 1
            if j - i > self.CLICK_MAX:                 # speech (or a run that has outgrown a click): never a click, and its continuation
                i = j; continue                        # starts with no quiet before it, so it cannot become one later
            if len(q) - j < self.CLICK_QUIET:          # not closed by enough quiet yet: judge it on a later check
                self.click_from = s0 + i; return None
            if q[i - self.CLICK_QUIET: i].all() and q[j: j + self.CLICK_QUIET].all():
                ctx = np.r_[db[max(0, i - 30): i], db[j: j + 30]]; ctx = ctx[ctx < self.CLICK_Q]
                floor = max(float(np.median(ctx)), -90.0); pk = float(db[i:j].max())
                seg = np.abs(y[max(0, i - 1) * h: j * h]); k = int(np.argmax(seg))
                thr = max(0.1 * seg[k], 4 * 10 ** (floor / 20))     # start the rise above the pause's noise, or hiss makes a click look slow
                rise = (k - int(np.argmax(seg[: k + 1] >= thr))) / self.SR * 1000
                if pk - floor >= self.CLICK_D and rise <= self.CLICK_RISE:
                    self.click_from = s0 + j
                    a = (s0 + i) / 100
                    return a, f"click at {a:.2f}s: {(j - i) * 10} ms burst at {pk:.1f} dB over a {floor:.1f} dB pause, rise {rise:.1f} ms"
            i = j
        self.click_from = s0 + max(len(q) - self.CLICK_QUIET, 0)
        return None

    DROP_HI, DROP_LO, DROP_BACK_LV, DROP_BACK, DROP_H = -40.0, -80.0, -50.0, 45, 160

    def _dropout(self):
        """Dropout guard (for a word cut to its first half): the speech stops dead at a token boundary and comes back.
        Typical shape: speech at -25..-33 dB up to a token boundary, one whole token at -93..-97 dB, then the next token
        opens with the word's lost final burst at -25 dB. A dropout is a fall from >= DROP_HI dB to <= DROP_LO dB between two
        adjacent DROP_H-sample frames (6.7 ms), with sound (>= DROP_BACK_LV dB) back within DROP_BACK frames (0.3 s). A natural word
        end decays over tens of ms, so it never falls 40 dB in one frame. Broadband, no high-pass. Frames of 160 samples tile the
        3200-sample token exactly, so a token boundary is always a frame boundary (on 10 ms frames a boundary can sit
        80 or 160 samples into a frame and the last frame of speech reads up to ~5 dB low; a 20 ms window on 10 ms frames admitted 15
        more falls; a 13 ms window added one, which was heard as fine). Dropouts also occur mid-token. Each cliff is judged once, when DROP_BACK frames after it
        have arrived or the sound has come back."""
        h = self.DROP_H; n = len(self.buf) // h
        i0 = max(1, self.drop_from)
        if n - i0 < 2: return None
        x = self.buf[(i0 - 1) * h: n * h].astype(np.float64)
        db = 20 * np.log10(np.sqrt((x.reshape(n - i0 + 1, h) ** 2).mean(1)) + 1e-9)   # db[k] is frame i0 - 1 + k
        for k in range(1, len(db)):
            pre = db[k - 1]   # one step only: a two-frame window added a hit that was heard as fine
            if pre >= self.DROP_HI and db[k] <= self.DROP_LO:
                after = db[k + 1: k + 1 + self.DROP_BACK]
                back = np.nonzero(after >= self.DROP_BACK_LV)[0]
                if len(back):
                    self.drop_from = i0 + k
                    a = (i0 - 1 + k) * h / self.SR
                    return a, (f"dropout at {a:.2f}s: {pre:.1f} dB to {db[k]:.1f} dB in {h * 1000 // self.SR} ms, "
                               f"sound back after {(back[0] + 1) * h * 1000 // self.SR} ms")
                if len(after) < self.DROP_BACK:          # the next 0.3 s has not all arrived: judge this frame on a later check
                    self.drop_from = i0 - 1 + k; return None
        self.drop_from = max(i0, n - 1)
        return None

    MUS_N, MUS_HOP, MUS_HOLD, MUS_SMIN, MUS_LINES = 4096, 1024, 0.6, -20, 6
    TONE_RATIO, TONE_HARM, TONE_LV, TONE_S = 0.85, -25, -45, 0.25
    QC_LV, QC_FLOOR, QC_LINES, QC_PROM = -38, -85, 3, 10

    # End-cliff guard: a word cut off by a gate. Reference clips with gated pauses (floors near -92..-93 dB) make the engine render
    # gated pauses too, and sometimes the gate shuts on a word still sounding. The tail hold cannot see it (the last 20 ms are
    # already silent) and cannot fix it (the decoder never revises written audio), and the dropout guard needs sound back within
    # 0.3 s. Rule (fitted on raw, unprocessed takes): a pause onset is a fall into >= CLIFF_RUN frames at <= CLIFF_LO dB, or into
    # the take's end; its fall is from the last CLIFF_H-sample frame >= CLIFF_HI dB to the first <= CLIFF_LO dB; a fall of
    # <= CLIFF_FRAMES frames (20 ms) is a cliff. A gate shutting on a still-sounding word falls in under 20 ms; natural endings
    # take 40 ms or more. Not caught, by design: a faster-than-usual fade that is still consistent with the speaker's other
    # endings. Mid-take cliffs are judged here once CLIFF_RUN of the pause has arrived; a cliff at the take's end is caught at the
    # speech_end the model picks (end_cliff, called from the tail-hold code), which holds the row one step so the next check rolls
    # it back. By design NOT judged: a cliff into a pause under CLIFF_RUN that is not the take's end (dropout covers one with sound
    # back within 0.3 s). Off in scan() unless asked: files that went through a noise gate after rendering have gated pauses of
    # their own (about 0.5% of onsets hit), so it must not add flags there.
    CLIFF_HI, CLIFF_LO, CLIFF_RUN, CLIFF_FRAMES, CLIFF_H, CLIFF_LOOK, CLIFF_HOLDS = -40.0, -80.0, 45, 3, 160, 60, 6

    def _cliff_db(self, i0):
        h = self.CLIFF_H; n = len(self.buf) // h
        if n - i0 < 1: return None, n
        x = self.buf[i0 * h: n * h].astype(np.float64)
        return 20 * np.log10(np.sqrt((x.reshape(n - i0, h) ** 2).mean(1)) + 1e-9), n   # db[k] is frame i0 + k

    def _cliff_fall(self, db, j):
        """frames from the last frame >= CLIFF_HI before pause-onset index j (in db) to j, or None (no such frame within CLIFF_LOOK)"""
        k = j - 1
        while k > 0 and db[k] < self.CLIFF_HI: k -= 1
        return (j - k, k) if db[k] >= self.CLIFF_HI and j - k < self.CLIFF_LOOK else (None, None)

    def _endcliff(self):
        if self.cliff_pending is not None:
            g = self.cliff_pending; self.cliff_pending = None; return g
        i0 = max(1, self.cliff_from - self.CLIFF_LOOK - 1)
        db, n = self._cliff_db(i0)
        if db is None: return None
        lo = db <= self.CLIFF_LO; j = max(1, self.cliff_from - i0)
        while j < len(db):
            if lo[j] and not lo[j - 1]:
                e = j
                while e < len(db) and lo[e]: e += 1
                if e == len(db) and e - j < self.CLIFF_RUN:   # the pause has not all arrived: judge it on a later check
                    self.cliff_from = i0 + j; return None
                if e - j >= self.CLIFF_RUN:
                    f, k = self._cliff_fall(db, j)
                    if f is not None and f <= self.CLIFF_FRAMES:
                        self.cliff_from = i0 + e; a = (i0 + k) * self.CLIFF_H / self.SR
                        return a, f"end cliff at {a:.2f}s: {db[k]:.1f} dB to {db[j]:.1f} dB in {f * self.CLIFF_H * 1000 // self.SR} ms into a gated pause"
                j = e
            j += 1
        self.cliff_from = i0 + len(db)
        return None

    def _cliff_end_hit(self):
        """A cliff into the end of what has been written (the take's end when the model picks speech_end): (onset, rule) or None."""
        i0 = max(1, len(self.buf) // self.CLIFF_H - 200)   # LOOK + RUN missed trailing pauses over ~0.69 s
        db, n = self._cliff_db(i0)
        if db is None or len(db) < 2 or db[-1] > self.CLIFF_LO: return None
        j = len(db) - 1
        while j > 0 and db[j - 1] <= self.CLIFF_LO: j -= 1
        if j == 0: return None
        f, k = self._cliff_fall(db, j)
        if f is None or f > self.CLIFF_FRAMES: return None
        a = (i0 + k) * self.CLIFF_H / self.SR
        return a, f"end cliff at {a:.2f}s: {db[k]:.1f} dB to {db[j]:.1f} dB in {f * self.CLIFF_H * 1000 // self.SR} ms at the take's end"

    def end_cliff(self, chunks):
        """Called where the model picks speech_end for this row (vv_fast's tail-hold code, patched in build()). True = hold the row
        one more step: the next check rolls back to before the cliff (the usual incident budget: MAX_TRIES, then accept or heal)."""
        if "endcliff" not in self.guards or self.mode != "live": return False
        if self.cliff_pending is not None: return True   # already held for it (the step after a hold can be a save step): no second spend
        self.ingest(chunks); g = self._cliff_end_hit()
        if g is None: return False
        why = ("after a give-up" if self.gave_up is not None else "inside an accepted incident" if g[0] < self.immune_until
               else f"hold cap {self.CLIFF_HOLDS} spent" if self.cliff_holds >= self.CLIFF_HOLDS else None)
        if why:                                            # not rolled back, so it is reported, never shipped as clean
            if not any(i["rule"].startswith("end cliff") and abs(i["t0"] - round(g[0], 2)) < 0.05 for i in self.issues):
                self.issues.append({"t0": round(g[0], 2), "t1": round(len(self.buf) / self.SR, 2), "rule": f"{g[1]} (not rolled back: {why})", "fixed": False})
                self.log(f"  {len(self.buf) / self.SR:6.1f}s {g[1]}: not rolled back ({why}), reported")
            return False
        self.cliff_pending = g; self.cliff_holds += 1
        self.log(f"  {len(self.buf) / self.SR:6.1f}s {g[1]}: holding the row for a rollback")
        return True

    def _music_reset(self, nbuf):
        """Redone audio from sample nbuf: rescan from one hold window before it, with empty history (the rules need context)."""
        k = int(self.MUS_HOLD * self.SR / self.MUS_HOP)
        self.mus_from = min(self.mus_from, max(0, (nbuf - self.MUS_N) // self.MUS_HOP - k))
        self.mus_hist = []; self.tone_a = None; self.tone_f = []; self.qc_hist = []
        self.ast_from = min(self.ast_from, nbuf)
        if nbuf < 2 * self.SR: self.lead_done = False; self.lead_left = False; self.speech_done = False   # the opening is redone (a rollback to the start snapshot): judge it again

    def _music(self):
        """Music guard: music or a tone UNDER the words, which the gap guard misses because it only listens inside pauses (for
        musical tones in a take that the other guards pass). Three rules, applied while the audio streams (the same rules and
        constants work as an offline check on finished files):
          1. music: >= 6 narrow spectral peaks (6 dB over their neighbours, 300-5000 Hz, over MUS_SMIN) held on one frequency (+-1 bin)
             for 0.6 s. Speech harmonics glide; music holds still.
          2. pure tone: one peak over 85% of the 80-8000 Hz energy, its 2nd-4th harmonics 25 dB under it, above -45 dBFS, held 0.25 s
             within 20 Hz.
          3. quiet chord (e.g. 3-4 held notes at -43..-55 dB in a pause, under rule 1's 6 lines and rule 2's single loud tone): in a
             run of pause frames (level under QC_LV -38 dBFS, over QC_FLOOR -85, so a digital-silence pause breaks the run),
             >= QC_LINES 3 distinct lines (connected runs of the dilated peak mask, peaks QC_PROM 10 dB over the 17-bin median) held
             for MUS_HOLD 0.6 s. Reference clips whose pauses were not silenced make this rule fire far more often.
        Frames of 4096 samples every 1024; only frames not scanned yet; run state carries over between calls."""
        from scipy.ndimage import maximum_filter1d, median_filter, label
        N, H = self.MUS_N, self.MUS_HOP; k = int(self.MUS_HOLD * self.SR / H); n = (len(self.buf) - N) // H + 1
        if not hasattr(self, "_mf"):
            self._mf = np.fft.rfftfreq(N, 1 / self.SR); self._mb = (self._mf > 300) & (self._mf < 5000); self._mh = np.hanning(N)
            self._tlo, self._thi = int(80 / (self.SR / N)), int(8000 / (self.SR / N))
        for i in range(self.mus_from, n):
            fr = self.buf[i * H: i * H + N].astype(np.float64); self.mus_from = i + 1
            P = np.abs(np.fft.rfft(fr * self._mh)) ** 2
            S = 10 * np.log10(P[self._mb] + 1e-12)
            pk = (S >= maximum_filter1d(S, 3)) & (S > median_filter(S, size=17) + 6) & (S > self.MUS_SMIN)
            pk = pk | np.roll(pk, 1) | np.roll(pk, -1)
            self.mus_hist.append(pk)
            if len(self.mus_hist) > k: self.mus_hist.pop(0)
            if len(self.mus_hist) == k and int(np.logical_and.reduce(self.mus_hist).sum()) >= self.MUS_LINES:
                a = (i - k + 1) * H / self.SR
                self.mus_hist = []
                return a, f"music at {a:.2f}s: {self.MUS_LINES}+ spectral lines held {self.MUS_HOLD:.1f} s"
            lv = 10 * np.log10(np.mean(fr ** 2) + 1e-12)
            if self.QC_FLOOR <= lv < self.QC_LV:
                q = (S >= maximum_filter1d(S, 3)) & (S > median_filter(S, size=17) + self.QC_PROM) & (S > self.MUS_SMIN)
                self.qc_hist.append(q | np.roll(q, 1) | np.roll(q, -1))
                if len(self.qc_hist) > k: self.qc_hist.pop(0)
                if len(self.qc_hist) == k:
                    nl = label(np.logical_and.reduce(self.qc_hist))[1]
                    if nl >= self.QC_LINES:
                        a = (i - k + 1) * H / self.SR; self.qc_hist = []
                        return a, f"music (quiet chord) at {a:.2f}s: {nl} lines held {self.MUS_HOLD:.1f} s in a pause"
            else:
                self.qc_hist = []
            Q = P[self._tlo:self._thi]; j = int(Q.argmax()) + self._tlo
            near = P[j - 3: j + 4].sum(); tot = Q.sum() + 1e-20
            harm = sum(P[max(0, h * j - 3): h * j + 4].sum() for h in (2, 3, 4) if h * j + 4 < len(P))
            hz = j * self.SR / N
            hit = near / tot > self.TONE_RATIO and 10 * np.log10(harm / (near + 1e-20) + 1e-12) < self.TONE_HARM and lv > self.TONE_LV
            if hit and self.tone_a is not None and abs(hz - self.tone_f[0]) < 20:
                self.tone_f.append(hz)
                if (i - self.tone_a + 1) * H / self.SR >= self.TONE_S:   # a run of frames (k - a) * HOP / sr >= TONE_S, as in an offline check
                    a = self.tone_a * H / self.SR; f0 = float(np.median(self.tone_f)); self.tone_a = None; self.tone_f = []
                    return a, f"pure tone at {a:.2f}s: {f0:.0f} Hz held {self.TONE_S:.2f} s"
            elif hit:
                self.tone_a, self.tone_f = i, [hz]
            else:
                self.tone_a, self.tone_f = None, []
        return None

    LEAD_F0 = -45
    LEAD_AIR, LEAD_ON, LEAD_ONRUN, LEAD_MAXON, LEAD_TRIES, LEAD_MIN, LEAD_RISE = -50, -35, 6, 2.0, 6, 0.08, 0.3   # dead air: see _lead

    def _lead(self):
        """Lead-in guard: sound at full level on the take's first sample. No vocalization starts from a non-zero level like that:
        s and f at the start of words come on fast, but they are still not instantaneous at the zero point of a segment.
        Rule: the first 10 ms frame is over LEAD_F0 -45 dB. Whatever follows, the take restarts from the
        start snapshot (onset 0) with a new seed; the cost is the fraction of a second already generated.
        It catches a pop that decays before the first word, and also a whole tone held from sample 0 until the first word (for
        example a tone with partials over a low hum, which the music guard's pure-tone rule misses because it needs one peak with
        85% of the energy and harmonics 25 dB under it). Testing what follows the first sound instead does not work: a voicing
        test fires on a breathy one-word line (which opens from silence and so passes this rule), and a decay-only shape misses a
        tone that speech follows. The -45 dB cutoff sits in the trough between clean openings (-95..-90 dB) and noisy ones
        (-45..-15 dB). A restart costs well under a second of generation.
        Lead-in limit setting (lead_limits): "off" turns off every lead-in rule (this one and all below); "strict" and a margin keep the first-10 ms rule, and
        a margin moves only the dead-air rule's limit. A sound that runs into the first word is judged the same in strict and margin modes.
        The first frame is judged at once, what precedes the first word when that word arrives (live only). Blind by design: a sound over -35 dB
        for 60 ms or more, later than LEAD_MIN and not joined to the word, reads as the first word; the music detector has to catch that."""
        if self.lead_done: return None
        if self.LEAD_LIMIT is None: self.lead_done = True; return None   # limit "off": no lead-in rule fires
        if getattr(self, "healed_from", 0.0) > 0: self.lead_done = True; return None   # a heal continuation: its opening was judged in the batch and can't be redrawn here
        h = self.SR // 100
        if len(self.buf) < h: return None
        f0 = 20 * np.log10(np.sqrt(np.mean(self.buf[:h].astype(np.float64) ** 2)) + 1e-9)
        if f0 > self.LEAD_F0 and self.LEAD_LIMIT is not None:   # (limit "off": a quiet sound in the first 10 ms stays, as any before the word)
            self.lead_done = True
            return 0.0, f"lead-in: {f0:.0f} dB in the first 10 ms (a voice starts from silence)"
        if self.mode != "live": self.lead_done = True; return None   # the dead-air rule below judges raw takes only: scan() reads finished files
        # Dead air: every utterance starts with dead air before the speaker starts speaking, and some of the worst errors occur from
        # t=0, so anything above the noise floor before the first word is an instant retake. The first word
        # is the first 60 ms over -35 dB. Sound that rises into it without dropping under LEAD_AIR, within LEAD_RISE, is the word's own start
        # (a word's onset rise: 0.1-0.3 s). Anything over LEAD_AIR before that, a longer rise, or under LEAD_MIN of dead air is a retake.
        # Thresholds were fitted by ear. It can fire on a real breath or click, and on a very short quiet first word
        # ("The"). A false alarm costs under a second and redraws the take, though the whole batch restarts with it; it never cuts audio.
        n = len(self.buf) // h; R = self.LEAD_ONRUN
        db = 20 * np.log10(np.sqrt((self.buf[: n * h].astype(np.float64).reshape(n, h) ** 2).mean(1)) + 1e-9); on = None
        for i in range(0, n - R + 1):
            if (db[i: i + R] > self.LEAD_ON).all(): on = i; break
        if on is None and n * h / self.SR < self.LEAD_MAXON: return None
        self.lead_done = True
        e = n if on is None else on; a = e
        while a > 0 and db[a - 1] > self.LEAD_AIR: a -= 1
        if a * 0.01 < self.LEAD_MIN: return 0.0, f"lead-in: sound from {a * 0.01:.2f}s, no silence before it (a voice starts from silence)"
        if (e - a) * 0.01 > self.LEAD_RISE: return 0.0, f"lead-in: sound from {a * 0.01:.2f}s runs {(e - a) * 0.01:.2f}s into the first word (longer than a word's rise)"
        # the dead air's limit: LEAD_AIR, this row's voice limit (lead_limits), or none ("off"); the rise and LEAD_MIN above keep LEAD_AIR in every mode
        L = self.LEAD_LIMIT
        if L is not None and db[:a].max() > L: return 0.0, f"lead-in: {db[:a].max():.0f} dB before the first word at {e * 0.01:.2f}s " + ("(should be silent)" if L == self.LEAD_AIR else f"(over this voice's {L:g})")
        self.lead_bad = False   # a clean opening was drawn
        return None

    def _lead_act(self, rule, now):
        """Lead-in retakes have their own budget: instantly, from the start snapshot, new seed. A lead-in give-up must not stop the
        other guards from acting, so it has its own budget rather than spending the shared one."""
        start = self.snaps[0] if self.snaps and self.snaps[0]["step"] == 0 else None
        if start is not None and self.heal and self.in_batch and self.mode == "live":
            # Restart a bad start at batch 1 rather than restarting the group: restarting inside a batch rarely helped in testing,
            # while a row redrawn alone usually got a clean start within a couple of tries. In a batch, a bad start restarts nobody:
            # this row is ended where it is, the others carry on untouched, and the caller draws the take fresh alone afterwards with
            # its own budget (the heal-from-0.0 path: a carry with no chunks; see examples/serve.py).
            # Cost: a false alarm now costs the take rendered alone, at batch 1, after the batch.
            self.lead_n += 1; self.gave_up = (now, f"{rule}: drawn fresh alone at batch 1")
            self.events.append((now, rule, "LEAVE: the take starts fresh alone after the batch")); self.log(f"  {now:6.1f}s {rule}: leaves the batch; the take starts fresh alone")
            return ("leave", self.row)
        if start is None or self.lead_n >= self.LEAD_TRIES:
            self.lead_left = True; self.lead_done = True; self.lead_bad = True
            if not any(i["rule"].startswith("lead-in") for i in self.issues):
                self.issues.append({"t0": 0.0, "t1": round(now, 2), "rule": f"{rule}, left in after {self.lead_n} retakes", "fixed": False})
                self.events.append((now, rule, "ACCEPTED: lead-in left in")); self.log(f"  {now:6.1f}s {rule}: accepted, left in after {self.lead_n} retakes")
            return None
        self.lead_n += 1; self._cut(start)
        self.anchor = None; self.inc_n = 0; self.immune_until = 0.0   # a restart from 0 is a fresh take (as _nospeech); nothing from the old one hides the new one
        self.rollbacks += 1; self.forced = True; self.redone = start.get("redone", 0) + self.cur - start["step"]
        torch.manual_seed(self.seed + 7919 * self.rollbacks); torch.cuda.manual_seed_all(self.seed + 7919 * self.rollbacks)
        self.events.append((now, rule, f"retake from 0.0s (lead-in try {self.lead_n})")); self.log(f"  {now:6.1f}s {rule}: retake from 0.0s (try {self.lead_n})")
        return (start, False)

    SPEECH_S, SPEECH_PEAK, SPEECH_FLOOR, SPEECH_TRIES = 1.0, -30, -60, 5   # 5 restarts; a 6th failure is a hard error

    def _speech(self):
        """Speech guard: no speech-shaped sound at the start of the take (for a take that produces minutes of murmur at
        -40..-48 dB instead of speech, which rollbacks and a heal do not fix). A generation that creates
        no speech-shaped sound can know it in the first second, reject the take and start fresh, instead of generating for minutes.
        Every segment's script has words, so a take must speak.
        Rule: over the first SPEECH_S 1.0 s, no 20 ms frame reaches SPEECH_PEAK -30 dB (speech level) AND none drops under
        SPEECH_FLOOR -60 dB (a clean take is at -95..-90 dB before its first word). It can also fire on a take that opens with a
        full second of noise before a loud first word. Judged once per take start. Action (_nospeech): restart from the start snapshot with a new seed. After SPEECH_TRIES (5)
        restarts the row is ENDED (finished_tags) and reported as a HARD ERROR (report status 'error'): three restarts are too few
        to rule out failures by chance, and the engine should never fail to speak 5 times in a row, so a 6th failure points to a
        bug. Do not re-roll an 'error' row: report it. A heal continuation with carried audio has no start snapshot; if it has
        no speech, the row is ended as 'stopped' (re-roll it)."""
        if self.speech_done: return None
        n = int(self.SPEECH_S * self.SR); h = self.SR // self.F
        if len(self.buf) < n: return None
        self.speech_done = True
        x = self.buf[: n - n % h].reshape(-1, h).astype(np.float64)
        db = 20 * np.log10(np.sqrt((x ** 2).mean(1)) + 1e-9)
        if db.max() < self.SPEECH_PEAK and db.min() > self.SPEECH_FLOOR:
            return 0.0, (f"no speech: first {self.SPEECH_S:g} s peaks at {db.max():.1f} dB (speech reaches {self.SPEECH_PEAK}) "
                         f"and never falls under {self.SPEECH_FLOOR} dB (quietest {db.min():.1f})")
        return None

    def _nospeech(self, why, now):
        self.nospeech_n += 1
        start = self.snaps[0] if self.snaps and self.snaps[0]["step"] == 0 else None
        if start is None or self.nospeech_n > self.SPEECH_TRIES:
            if start is not None:
                self.error = (f"HARD ERROR, suspect a bug in vv_rollback: no speech after {self.SPEECH_TRIES} fresh restarts "
                              f"(the engine should never fail 5 times in a row): {why}")
                self.stopped = self.error
            else:
                self.stopped = why + " (a heal continuation: no start to restart from)"
            self.issues.append({"t0": 0.0, "t1": round(now, 2), "rule": "STOPPED " + self.stopped, "fixed": False})
            self.events.append((now, why, "STOPPED: row ended")); self.log(f"  {now:6.1f}s STOPPED: {self.stopped}")
            return ("stop", self.row)
        self._cut(start)
        self.gave_up = None; self.anchor = None; self.inc_n = 0   # a restart from 0 is a fresh take: every guard acts again (bounded by MAX_TRIES above)
        self.rollbacks += 1; self.forced = True; self.redone = start.get("redone", 0) + self.cur - start["step"]
        torch.manual_seed(self.seed + 7919 * self.rollbacks); torch.cuda.manual_seed_all(self.seed + 7919 * self.rollbacks)
        self.events.append((now, why, f"restarted from 0.0s (no-speech try {self.nospeech_n})"))
        self.log(f"  {now:6.1f}s {why}: restarted from 0.0s (try {self.nospeech_n})")
        return (start, False)

    def _detect(self, act):
        r = self._floors()
        if r is None and not (self.guards & {"gap", "lowband", "music", "deadair", "lead", "speech", "click", "dropout", "endcliff"}): return None   # the first 5 s: only floor needs a full window
        onset = None; now = len(self.buf) / self.SR
        if "speech" in self.guards:                    # before every other guard: a take with no speech is not worth rolling back
            g = self._speech()
            if g is not None:                          # live: decide() acts on it first; here only dry mode reaches it
                self.events.append((now, g[1], "would restart")); self.log(f"  [dry] {now:6.1f}s {g[1]}")
                if self.gave_up is not None: self.issues.append({"t0": 0.0, "t1": round(now, 2), "rule": g[1], "fixed": False})
        if r is not None and "floor" in self.guards:
            f1, f2, now, last_clean = r
            L1, L2 = self.FLOOR1, self.FLOOR2         # the fixed -60 / -70, or this row's voice limits (floor_limits)
            if f1 > L1: onset, rule = now - self.WIN, f"floor {f1:.1f} > {L1:g}"
            elif f2 is not None and f1 > L2 and f2 > L2: onset, rule = now - 2 * self.WIN, f"floors {f2:.1f}, {f1:.1f} > {L2:g}"
            if onset is not None and last_clean is not None:
                onset, rule = last_clean, rule + f"; last frame under {L2:g} dB at {last_clean:.2f}s"
            if onset is not None and now - self.WIN < self.immune_until: onset = None
        # Live (act): the first guard to fire decides the rollback, as before. Report-only (not act: dry mode, or after a give-up):
        # EVERY guard runs on every check, because the detectors keep scan state and a persistent floor hit used to short-circuit the
        # rest, so music after a persistent floor hit was never scanned or reported.
        hits = [] if onset is None else [(onset, rule)]
        for name, fn in (("lead", self._lead), ("gap", self._gap), ("lowband", self._lowband), ("music", self._music), ("ast", self._ast), ("deadair", self._deadair), ("click", self._click), ("dropout", self._dropout), ("endcliff", self._endcliff)):
            if name not in self.guards or (act and hits): continue
            g = fn()                                           # deadair's onset already includes +BACK: the rollback lands DEAD_KEEP into the blank
            if g is not None and (name == "lead" or g[0] >= self.immune_until): hits.append(g)   # lead's onset is always 0.0, and its verdict can come after an accepted incident
            if name in ("click", "dropout", "endcliff") and not act:      # report-only modes drain every pending hit, not one per check
                for _ in range(200):
                    g = fn()
                    if g is None: break
                    if g[0] >= self.immune_until: hits.append(g)
        if not hits: return None
        onset, rule = hits[0]
        if not act:
            # After a give-up every detection goes into the report (one entry per incident per guard kind); the 5 s spacing below
            # only thins the log, never the issue list.
            if self.gave_up is not None:
                for o, r in hits:
                    kind = r.split()[0]; t0 = round(max(o, 0), 2)
                    if not any(i["rule"].split()[0] == kind and abs(i["t0"] - t0) < self.WIN for i in self.issues):
                        self.issues.append({"t0": t0, "t1": round(now, 2), "rule": r, "fixed": False})
            if not self.events or now - self.events[-1][0] >= self.WIN:
                self.events.append((now, rule, "would roll back")); self.log(f"  [dry] {now:6.1f}s {rule} (onset ~{max(onset, 0):.1f}s)")
            return None
        if rule.startswith(("music", "pure tone")): return self._music_act(onset, rule, now)
        if rule.startswith("lead-in"): return self._lead_act(rule, now)
        return self._restore(max(onset, 0.0) - self.BACK, keep_rng=False, why=f"{rule} at {now:.1f}s")

    # Music's own retries: backing up far enough with a different seed should eliminate the music, and music may have a signature that
    # starts deeper back in the segment than other speech glitches, so it backs up further. With a shared budget, a lead-in give-up
    # left later music only reported. So music never spends MAX_TRIES or the redo budget, and acts after another guard gave up.
    # A retry goes back MUS_DEPTHS from the incident's FIRST onset, new seed, so each one is deeper. A trigger within MUS_INC_S of the last
    # music rollback point is the same incident. In a batch with heal on, the deepest retry carries the row out at that point and it
    # finishes alone at batch 1, as for every other guard: a music rollback in the batch redoes every row. Past the last depth, or past
    # MUS_TOTAL rollbacks in a take, music is left in and flagged, and the take runs to its end. It does NOT end the row: a caller that
    # does not re-roll stopped rows would keep a truncated take, and a take truncated late can pass a caller's checks.
    # Going to the start in place would keep the negative cache's undo log for the whole take on the GPU.
    MUS_DEPTHS, MUS_INC_S, MUS_TOTAL = (2.0, 5.0, 10.0), 30.0, 8
    AST_THR, AST_WIN_S, AST_EVERY_S = AST_THR, AST_WIN, AST_EVERY

    def _ast_due(self):
        n = len(self.buf)
        return "ast" in self.guards and n >= int(self.AST_WIN_S * self.SR) and n - self.ast_from >= int(self.AST_EVERY_S * self.SR)

    def _ast(self):
        """AST music guard: the last AST_WIN of this row, once per AST_EVERY of new audio. Onset = the window's start.
        BatchWatch may have scored this exact window already, with the other rows due at this check (ast_pre)."""
        n = len(self.buf); w = int(self.AST_WIN_S * self.SR)
        if n < w or n - self.ast_from < int(self.AST_EVERY_S * self.SR): return None
        self.ast_from = n; import time as _t; t0 = _t.time()
        pre = getattr(self, "ast_pre", None); self.ast_pre = None
        if pre is not None and pre[0] == n: s = pre[1]
        else: s = ast_music_score(self.buf[n - w: n]); self.ast_s += _t.time() - t0
        if s < self.AST_THR: return None
        a = (n - w) / self.SR
        return a, f"music (AST {s:.2f}) at {a:.2f}s: AudioSet music classes over {self.AST_THR:g} in {self.AST_WIN_S:g} s"

    def _music_forget(self, t):
        """Audio from t on is being redone by another route: a music incident whose rollback point is at or after t is gone with it."""
        if self.mus_anchor is not None and self.mus_anchor >= t - 1e-6: self.mus_anchor = None; self.mus_n = 0

    def _music_left(self, onset, rule, now):
        """Music stays in this take: report it (one entry per WIN), carry on. The caller gets the whole take, flagged."""
        t0 = round(max(onset, 0.0), 2)
        if not any(i["rule"].split()[0] == rule.split()[0] and abs(i["t0"] - t0) < self.WIN for i in self.issues):
            self.issues.append({"t0": t0, "t1": round(now, 2), "rule": f"{rule} at {now:.1f}s", "fixed": False})
        return None

    def _music_act(self, onset, rule, now):
        why = f"{rule} at {now:.1f}s"; onset = max(onset, 0.0)
        if self.mus_done: return self._music_left(onset, rule, now)
        if self.mus_anchor is None or now >= self.mus_anchor + self.MUS_INC_S: self.mus_n = 0; self.mus_onset = onset
        if self.mus_n >= len(self.MUS_DEPTHS) or self.mus_total >= self.MUS_TOTAL:
            self.mus_done = True; self.events.append((now, why, f"ACCEPTED: music left in after {self.mus_total} rollbacks"))
            self.log(f"  {now:6.1f}s {why}: accepted, music left in after {self.mus_total} rollbacks")
            return self._music_left(onset, rule, now)
        cand = [s for s in self.snaps if s["t"] <= self.mus_onset - self.MUS_DEPTHS[self.mus_n] + 1e-6] or self.snaps[:1]
        if not cand: return self._music_left(onset, rule, now)
        s = cand[-1]; n = self.mus_n + 1; first = self.mus_onset
        if self.keep_dir:
            import os, soundfile as _sf
            os.makedirs(self.keep_dir, exist_ok=True); a0 = max(0, s["nbuf"] - self.SR)
            _sf.write(f"{self.keep_dir}/attempt{self.rollbacks + 1:02d}_{a0 / self.SR:05.1f}-{now:05.1f}s_rb-to-{s['t']:.1f}s.wav", self.buf[a0:], self.SR)
        if self.heal and self.mode == "live" and n == len(self.MUS_DEPTHS):   # as _restore: the row leaves the batch here and finishes alone
            self.mus_total += 1
            self.gave_up = (now, f"music from {first:.1f}s survived {n - 1} rollbacks in the batch: healing at batch 1")
            self.events.append((now, why, f"HEAL: music, carried out at {s['t']:.1f}s for a batch-1 continuation"))
            s = self._heal_point(s); self.log(f"  {now:6.1f}s HEAL (music): carried out at {s['t']:.1f}s")
            self._cut(s); return (s, False, self.row)
        self._cut(s)
        self.mus_n = n; self.mus_onset = first; self.mus_total += 1
        self.rollbacks += 1; self.forced = True; self.mus_anchor = s["t"]; self.mus_redone_s += now - s["t"]
        self.redone = s.get("redone", 0) + self.cur - s["step"]
        self.immune_until = min(self.immune_until, s["t"])
        if self.anchor is not None and self.anchor >= s["t"] - 1e-6: self.anchor = None; self.inc_n = 0   # that incident's audio is gone
        if self.gave_up is not None and s["t"] <= self.inc_onset + 1e-6:   # the audio that made another guard give up is being redrawn: every guard acts again (as _nospeech)
            self.gave_up = None; self.anchor = None; self.inc_n = 0
        torch.manual_seed(self.seed + 7919 * self.rollbacks); torch.cuda.manual_seed_all(self.seed + 7919 * self.rollbacks)
        self.events.append((now, why, f"rolled back to {s['t']:.1f}s (music try {n}, {first - s['t']:.1f} s before its first onset)"))
        self.log(f"  {now:6.1f}s {why}: rolled back to {s['t']:.1f}s, {now - s['t']:.1f}s redone (music try {n}, {first - s['t']:.1f} s before its first onset)")
        return (s, False)

    def _heal_point(self, s):
        """Where a heal carries a row out: never past an opening the lead guard left flagged (the continuation could not redraw an
        opening carried out with the row). From the start snapshot instead, while it is held."""
        if self.lead_bad and self.snaps and self.snaps[0]["step"] == 0: return self.snaps[0]
        return s

    def _restore(self, target, keep_rng, why):
        now = len(self.buf) / self.SR
        # Escalation: if a rollback fails to clear the issue, the problem likely starts earlier in the segment, so each retry moves the
        # rollback point further back. Same incident (a trigger within INC_S of the last rollback point): the
        # n-th retry goes back BACK * 2**n from the incident's FIRST onset (0.5, 1, 2 s at BACK 0.5). Bounded by MAX_TRIES, then accept
        # (and with GIVE_UP, stop and report): an unbounded walk-back once cascaded 38 s -> 8 s.
        if not keep_rng:
            if self.anchor is not None and now < self.anchor + self.INC_S:
                self.inc_n += 1; target = self.inc_onset - self.BACK * 2 ** self.inc_n
            else:
                self.anchor = None; self.inc_n = 0; self.inc_onset = target + self.BACK
        cand = [s for s in self.snaps if s["t"] <= target + 1e-6] or self.snaps[:1]
        if not cand: return None
        s = cand[-1]; key = round(s["t"], 2); self.tries[key] = self.tries.get(key, 0) + 1
        if not keep_rng and self.inc_n >= self.MAX_TRIES:
            self.immune_until = now; self.anchor = None; self.events.append((now, why, f"ACCEPTED after {self.MAX_TRIES} tries from {s['t']:.1f}s"))
            self.log(f"  {now:6.1f}s {why}: accepted (already {self.MAX_TRIES} tries from {s['t']:.1f}s)")
            self.issues.append({"t0": round(max(self.inc_onset, 0), 2), "t1": round(now, 2), "rule": why, "fixed": False})
            if self.heal and self.mode == "live":       # carry this row out from the deepest point tried; the caller heals it at batch 1
                self.issues.pop(); self.gave_up = (now, f"incident from {self.inc_onset:.1f}s survived {self.MAX_TRIES} retries in the batch: healing at batch 1")
                self.events.append((now, why, f"HEAL: carried out at {s['t']:.1f}s for a batch-1 continuation"))
                s = self._heal_point(s); self.log(f"  {now:6.1f}s HEAL: carried out at {s['t']:.1f}s")
                self._cut(s); return (s, False, self.row)
            if self.GIVE_UP:
                self.gave_up = (now, f"incident from {self.inc_onset:.1f}s survived {self.MAX_TRIES} retries ({self.BACK:g}, {2 * self.BACK:g}, {4 * self.BACK:g} s back)")
                self.events.append((now, why, f"GAVE UP: re-roll this segment ({self.gave_up[1]})")); self.log(f"  {now:6.1f}s GAVE UP: {self.gave_up[1]}")
            return None
        if self.keep_dir:
            import os, soundfile as _sf
            os.makedirs(self.keep_dir, exist_ok=True); a0 = max(0, s["nbuf"] - self.SR)
            _sf.write(f"{self.keep_dir}/attempt{self.rollbacks + 1:02d}_{a0 / self.SR:05.1f}-{now:05.1f}s_rb-to-{s['t']:.1f}s.wav", self.buf[a0:], self.SR)
        self._cut(s)
        self.rollbacks += 1; self.forced = True
        self.redone = s.get("redone", 0) + self.cur - s["step"]
        if not keep_rng:
            self.redone_s += now - s["t"]
            if self.GIVE_UP and self.redone_s > max(self.REDONE_MIN, self.REDONE_CAP * now):
                if self.heal and self.mode == "live":     # the redo budget heals too, as MAX_TRIES does, so the fix
                    self.gave_up = (now, f"rollbacks redid {self.redone_s:.1f}s of {now:.1f}s in the batch: healing at batch 1")   # stays in the engine
                    self.events.append((now, why, f"HEAL: redo budget spent, carried out at {s['t']:.1f}s for a batch-1 continuation"))
                    h = self._heal_point(s)
                    if h is not s: self._cut(h); s = h
                    self.log(f"  {now:6.1f}s HEAL (redo budget): carried out at {s['t']:.1f}s")
                    return (s, False, self.row)
                self.gave_up = (now, f"rollbacks redid {self.redone_s:.1f}s of {now:.1f}s")
                self.events.append((now, why, f"GAVE UP after this rollback: re-roll this segment ({self.gave_up[1]})"))
                self.log(f"  {now:6.1f}s GAVE UP after this rollback: {self.gave_up[1]}")
        if not keep_rng: self.anchor = s["t"]
        if not keep_rng:
            torch.manual_seed(self.seed + 7919 * self.rollbacks); torch.cuda.manual_seed_all(self.seed + 7919 * self.rollbacks)
        self.events.append((now, why, f"rolled back to {s['t']:.1f}s (try {self.inc_n + 1 if not keep_rng else self.tries[key]})"))
        self.log(f"  {now:6.1f}s {why}: rolled back to {s['t']:.1f}s, {now - s['t']:.1f}s redone (try {self.tries[key]}{', RNG restored' if keep_rng else ''})")
        return (s, keep_rng)


def scan(path, guards=("floor", "gap", "lowband", "deadair", "music", "lead", "speech", "click", "dropout"), chunk=3200, floor=None):   # endcliff only when asked: fitted on raw, unprocessed takes
    """Run the live guards over a FINISHED wav, to find takes that still need a re-render. The file is streamed in
    0.133 s chunks through a dry-mode Watch, exactly as the engine streams a take, with every detection recorded (as after a give-up).
    Returns issues in report()['issues'] shape: [{t0, t1, rule, fixed: False}]. Needs no GPU and no model.
    What a finished file changes, per rule: lead and speech judge the file's first 10 ms / 1 s; deadair fires on any blank of 2.0 s or
    more, so a deliberate long silence added by the caller is reported too (drop issues inside it); floor and gap see pauses
    that were zeroed after rendering as clean silence, so noise already removed is not reported (that is correct).
    floor: the take's floor limits, floor_limits(voices) for the voices it was rendered with (None = the fixed -60 / -70)."""
    import soundfile as _sf
    x, sr = _sf.read(path, dtype="float32", always_2d=True); x = x.mean(1)
    if sr != Watch.SR:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(sr, Watch.SR); x = resample_poly(x, Watch.SR // g, sr // g).astype(np.float32)
    w = Watch(mode="dry", log=lambda m: None, guards=guards, floor=floor); w.gave_up = (0.0, "scan: record every detection")
    ch = []; n = (len(x) + chunk - 1) // chunk
    for step in range(n + 1):
        if w.tick(step, ch) == "save": w.push(dict(step=step, nch=len(ch)))
        if step < n: ch.append(torch.from_numpy(x[step * chunk:(step + 1) * chunk].copy()))
    w.ingest(ch); w._detect(act=False)                  # the tail after the last scheduled check
    if "endcliff" in guards:                            # the take's end (live: judged at the speech_end the model picks)
        g = w._cliff_end_hit()
        if g is not None and not any(i["rule"].startswith("end cliff") and abs(i["t0"] - round(g[0], 2)) < 0.05 for i in w.issues):
            w.issues.append({"t0": round(g[0], 2), "t1": round(len(w.buf) / w.SR, 2), "rule": g[1], "fixed": False})
    return w.issues


class BatchWatch:
    """The guards inside a batch (batched rendering is where most throughput comes from, so the guards must work there too).
    One Watch per row runs the same detectors on that row's own audio. The batch shares one step counter and one KV cache, so a
    rollback is whole-batch: when any row triggers, the batch is restored to that row's chosen snapshot and every OTHER row drops
    its audio after the same step and re-renders it (fresh noise, its own guards still watching). Rows that have finished are not
    judged. Snapshots are stored once; each row keeps a shallow view (its own audio length and time) sharing the same tensors.
    Same modes as Watch; replay forces row FORCE_ROW (an identity check: every row must still equal the no-rollback output)."""
    batched = True

    def __init__(self, n, mode="dry", seed=1234, force_at=None, force_back=40, force_row=0, log=print, back=None, keep_dir=None,
                 guards=("floor", "gap", "lowband", "deadair", "music", "lead", "speech", "click", "dropout", "endcliff"), heal=False, split=False, floors=None, leads=None):
        # floors: one floor_limits() dict per row (each row's own voices), or None = the fixed limits for every row
        # leads: one lead_limits() dict per row, or None = the fixed lead-in limit for every row
        self.rows = []
        for r in range(n):
            w = Watch(mode=mode, seed=seed, force_at=force_at if r == force_row else None, force_back=force_back,
                      log=(lambda m, r=r: log(f"[row {r}] {m}")), back=back, keep_dir=f"{keep_dir}/row{r}" if keep_dir else None, guards=guards,
                      heal=heal, split=split, floor=None if floors is None else floors[r], lead=None if leads is None else leads[r])
            w.row = r; w.in_batch = n > 1; self.rows.append(w)
        self.mode, self.seed, self.log = mode, seed, log
        self.rollbacks = 0; self.redone = 0; self.cur = 0; self.steps = 0
        self.SAVE_EVERY = Watch.SAVE_EVERY
        self.healq = {}  # heal: row -> state carried out of this call (filled by the hook)
        self.ended = set()  # rows carried out for a heal or stopped by the speech guard: a rollback must not bring them back
        self.last = None    # the row whose decision caused the last rollback (reseed_rows)
        self.nlog = []   # in-place negative-cache edits since the oldest snapshot (see _LOG); trimmed as snapshots age out

    def _trim(self):
        old = min((w.snaps[0]["step"] for w in self.rows if w.snaps), default=None)
        if old is not None: self.nlog = [e for e in self.nlog if e[1] >= old]

    @property
    def events(self):
        return [(t, f"row {w.row}: {why}", what) for w in self.rows for (t, why, what) in w.events]

    def push(self, s):
        s["redone"] = self.redone                 # the batch's redone steps at this snapshot (net progress = step - redone)
        s["rs"] = [w.reseeds for w in self.rows]  # each row's fresh-stream count at this snapshot (after_restore)
        for w in self.rows: w.push(dict(s))       # shallow copies: tensors shared, nbuf/t per row
        self._trim()

    def after_restore(self, G, S, keep):
        """Per-row streams after a batch restore (the hook has put every row's stream back to its snapshot state). Fresh streams for:
        the row that triggered a live rollback, and every row that drew a fresh stream AFTER this snapshot (it had rejected the take
        its snapshot stream produced; restoring that stream would re-render the rejected take, and two failing rows could
        ping-pong). Every other row keeps its snapshot stream and re-renders exactly what it had."""
        rs = S.get("rs")
        for w in self.rows:
            if (not keep and w is self.last) or (rs is not None and w.reseeds > rs[w.row]): w.reseed_rows(G)

    def end_cliff(self, r, chunks):
        return r not in self.ended and self.rows[r].end_cliff(chunks)

    def _ingest(self, chunks, fin):
        """Every row's new audio chunks and the finished flags in ONE device-to-host copy (one sync per step, not one per row and chunk).
        The same float32 values as Watch.ingest's per-chunk copies. Returns fin as a list of bools."""
        parts, take = [], []
        for w, c in zip(self.rows, chunks):
            new = [x.float().reshape(-1) for x in c[w.nch:]]; parts += new; take.append((w, len(c), sum(x.numel() for x in new)))
        h = torch.cat(parts + [fin.reshape(-1).float()]).cpu().numpy(); a = 0
        for w, nc, k in take:
            if k: w._append(h[a: a + k]); a += k; w.nch = nc
        return [bool(x) for x in h[a:]]

    def _ast_batch(self, step, fl):
        """AST: score every row due at this check in one call; each row's own _ast() then reads its score (Watch.ast_pre)."""
        due = [w for w in self.rows if not fl[w.row] and w.row not in self.ended and step % w.CHECK_EVERY == 1 and w._ast_due()]
        if len(due) < 2: return
        t0 = time.time(); n = [len(w.buf) for w in due]
        sc = ast_music_scores([w.buf[k - int(w.AST_WIN_S * w.SR): k] for w, k in zip(due, n)]); dt = (time.time() - t0) / len(due)
        for w, k, s in zip(due, n, sc): w.ast_pre = (k, s); w.ast_s += dt

    def tick(self, step, chunks, fin):
        self.steps += 1; self.cur = step
        fl = self._ingest(chunks, fin)                     # one device sync per step for the audio and the flags
        for w in self.rows:
            w.steps += 1; w.cur = step; w.ast_pre = None   # a batched AST score is good for this tick only
        if step == 0 and not any(w.snaps for w in self.rows):   # the start snapshot (see Watch.tick): a whole-batch restart is ~1 s lost per row
            return "save"
        if step % self.SAVE_EVERY == 0 and any(len(w.buf) for w in self.rows):
            return "save"
        self._ast_batch(step, fl)
        for w in self.rows:
            if fl[w.row] or w.row in self.ended: continue
            cmd = w.decide(step)
            if cmd is None: continue
            if cmd[0] == "stop": return cmd               # speech guard: end that row only; the others carry on
            if cmd[0] == "leave":                          # lead-in in a batch: end that row only, and heal it from 0.0 (no chunks carried)
                self.healq[w.row] = {"chunks": [], "step": step, "net": 0}; return ("stop", w.row)
            s, keep = cmd[0], cmd[1]; self.last = w
            for o in self.rows:
                if o is not w and o.row not in self.ended: o.truncate_to_step(s["step"])
            self.rollbacks += 1; self.redone = s.get("redone", 0) + step - s["step"]
            if not keep:                                   # one reseed sequence for the batch, not per row
                torch.manual_seed(self.seed + 7919 * self.rollbacks); torch.cuda.manual_seed_all(self.seed + 7919 * self.rollbacks)
            return cmd
        return None
