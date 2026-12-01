"""VibeVoice-turbo: in-place speedups and a live glitch guard for VibeVoice text-to-speech.

Modules (import the ones you want; nothing is installed on import):
  vv_fast        few_row_head, merged_pass (merged CFG pass, optional preallocated KV slab), gqa_attention, fused_norms,
                 fuse_projections, weights / w8_weights / w8_supported (8-bit "standard" weights or bf16 "best")
  vv_w8w4        the Triton kernels and linear layers behind the 8-bit weights (FP8 e4m3 W8A16 and its split-K workspace); used by
                 vv_fast.w8_weights
  vv_voicecache  voice cache: encode each reference voice once (converter + install)
  vv_rollback    live glitch guard with rollback (Watch, BatchWatch, scan)
See README.md.
"""
__version__ = "0.1.0"
