"""settings.py: decoding and guard defaults for examples/serve.py, the ONE place they are set.

Clients send no cfg or sampling of their own, so a stale number in a client can never put the engine back on an old setting.
An experiment may still override per request (a job's own "cfg", "do_sample", "temperature", "top_p"). These are the defaults
used by examples/serve.py, chosen by ear on a small set of passages; tune them to taste. Each comment says why.
"""
# Diffusion steps per speech frame. Upstream's file-inference demo uses 10. 7 was chosen by ear on one passage (more consistent
# delivery than 10; tune to taste), and it is faster too: the diffusion head re-reads its weights (1.34 GB) at every step
# (7B, batch 1: 1.83-1.87 -> 1.68-1.73 s of render per second of audio, about 8%).
STEPS = 7

# Sampling instead of greedy decoding. Chosen by ear on one passage, from a sweep of temperature 0 (greedy) / 0.5 / 0.8 / 1.0 / 1.3;
# tune to taste. Greedy is never the default here.
TEMPERATURE = 0.8
# Top of the commonly recommended 0.9-0.95 nucleus range (the temperature sweep itself ran with no top-p cutoff).
TOP_P = 0.95
# Classifier-free guidance scale. Background music appeared less often at 1.3 and above than at 1.2 (a small, anecdotal sample).
CFG = 1.3
SAMPLING = {"do_sample": True, "temperature": TEMPERATURE, "top_p": TOP_P}

# Every call runs the live guards (vibevoice_turbo.vv_rollback) with heal, unless a job says "autocorrect": false (an experiment).
# No seed given -> a fresh random seed; reuse a seed only to replicate a take.
AUTOCORRECT, HEAL = True, True

# The AST music guard (an AudioSet classifier, downloaded from the Hugging Face Hub on first use) runs on every take unless a job
# says "ast": false. Measured cost: batch 4, 16 takes, same seeds: 1.451 s of render per audio second off, 1.476 on, about 2%.
AST = True
# The AST classifier's precision on the GPU ("float32", "float16" or "bfloat16") and its cadence: seconds of new audio between scores
# of a row. In a batch, every row due at a check is scored in one call either way. Decision agreement of each precision and what a
# slower cadence misses: tests/ast_agreement.py.
AST_DTYPE = "float16"   # vs float32 (581 raw takes): decisions identical at 0.1, 1 of 581 differs at 0.15; 1.5B batch 4 step 66.3 -> 58.9 ms
AST_EVERY = 1.0

# Opt-in speed levers that change the rendered take (a different take of the same line, not the same take): fused RMSNorm
# (F.rms_norm) and fused q/k/v + gate/up projections. 1.5B, heal off, each alone vs the bundle: batch 1 -2.9% / -1.7% step time,
# batch 4 within noise. Off until a listening check and a larger glitch comparison (tests/lever_check.py) back them.
FUSED_NORMS = False
FUSE_PROJECTIONS = False

# Weight precision, chosen once at server start (--weights overrides). "auto" (default): "standard" where the GPU can run its kernel (Triton with
# FP8 e4m3: compute capability 8.9 or newer), otherwise "best"; the server prints which it chose and why. "standard": 8-bit FP8 weights, per
# output channel, for the LLM linears and the diffusion head's trunk (vv_fast.w8_weights; Triton kernel). It frees the bf16 weights; the first
# pass over a script (128 rows or more) dequantizes on the call and costs about 0.55 s more per take; it gives a different take of the same line
# than "best"; measured on the GB10. An explicit "standard" on a GPU that cannot run it stops at load. Not combinable with FUSE_PROJECTIONS.
# "best": bf16, as loaded.
WEIGHTS = "auto"

# Per-row random streams (vibevoice_turbo.vv_fast._ROWGEN): each batch row draws from its own generator seeded by its job's seed,
# so a job's take does not depend on its batch-mates. A given seed gives a different take than with this off (new streams).
ROW_SEEDS = True

# Guards left out by default. The gap guard reads quiet speech under its -35 dB pause line as a tonal sting (in one long render
# every flag it left was normal speech), and its rollbacks cost a lot of render time. Off until it is
# refitted with word timings; a job's own "guards_off" list replaces this one ([] turns gap back on).
GUARDS_OFF = ("gap",)

# Per-voice floor limit for the floor guard (vibevoice_turbo.vv_rollback.floor_limits): each row's limits are raised from the fixed
# -60 / -70 dB to its own reference clips' floor + vv_rollback.VOICE_FLOOR_MARGIN, so a voice's natural room tone and breaths are
# not read as noise. A clip with quiet pauses keeps the fixed limits. False (or a call's "voice_floor": false) = the fixed limits.
VOICE_FLOOR = True

# Lead-in limit for the lead guard (vibevoice_turbo.vv_rollback.lead_limits): how much quiet sound before a take's first word is allowed
# before the guard retakes the opening. "strict" = the fixed -50 dB (every quiet sound is retaken); a number = a margin in dB: each row's
# limit is raised to its own reference clips' loudest breath-like pause sound + that margin (a clip whose pauses are dead air keeps -50);
# "off" = no lead-in rule fires (the dead-air, first-10 ms, rise and 80 ms rules are all off, so a sound running into the first word is
# not retaken either; what comes before the first word stays in the take for manual editing). 8 dB is a default to try. A call's
# "lead_limit" overrides it; the older "voice_lead": false means "strict", true means 8 dB.
LEAD_LIMIT = 8

# generate()'s max_length_times: upstream stops a row after this many times its prompt length in steps (default 2). Long
# segments can hit that default cap and lose their last words; 4x fits an 11-minute segment. The guards still end a loop.
STEP_TIMES = 4

# The most jobs one POST /batch may hold (more is refused with 400, before anything runs). One generate call renders them all at once, so
# this also bounds the GPU memory a single request can ask for; raise it only as far as the GPU allows (the tests here ran batches of 4).
MAX_JOBS = 16
