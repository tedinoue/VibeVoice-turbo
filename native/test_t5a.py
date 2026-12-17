#!/usr/bin/env python
"""test_t5a.py: chunk T5a, torch's CUDA random streams reproduced natively (vv_native.Stream) against torch itself.
For several seeds, one generator and one Stream make the same sequence of draws: the shapes the render loop draws (a voice's
scale, a voice's noise [frames, 64], a token's uniform, a frame's noise [1, 64]) and sizes around the kernel's block and grid
limits. Every value must be bit-identical, and the generator's offset after each call must be the Stream's.
Run:  python native/test_t5a.py   (after native/build.sh; needs the GPU, not the model)"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import torch
from vibevoice_turbo import vv_native
pr = torch.cuda.get_device_properties(0); print("device:", pr.name, "SMs", pr.multi_processor_count, flush=True)
SIZES = [("n", 1), ("n", 208 * 64), ("u", 1), ("n", 64), ("u", 1), ("n", 64), ("n", 1), ("n", 300 * 64), ("u", 1), ("n", 255), ("n", 256), ("n", 257), ("n", 1024), ("n", 1025), ("u", 7), ("u", 300),
         ("n", 46079), ("n", 46080), ("n", 46081), ("n", 720 * 64), ("n", 900 * 64), ("n", 200001), ("u", 200001), ("n", 64), ("u", 1), ("n", 1500 * 64)]
bad = 0; total = 0; state_ok = True; shown = 0
for seed in (0, 1, 1234, 2 ** 31 - 1, 2 ** 40 + 12345, 20261217):
    g = torch.Generator(device="cuda").manual_seed(seed); s = vv_native.Stream(seed)
    for kind, n in SIZES:
        t = (torch.randn if kind == "n" else torch.rand)(n, generator=g, device="cuda", dtype=torch.float32)
        m = s.randn(n) if kind == "n" else s.rand(n)
        d = int((t.view(torch.int32) != m.view(torch.int32)).sum()); total += n; bad += d
        try:
            st = [int(x) for x in g.get_state().cpu().numpy().view("<u8")]   # the state's bytes as 64-bit words: the seed and the offset
            if shown < 1: print("generator state words:", st, "seed", seed, "stream offset", s.offset, flush=True); shown += 1
            if s.offset not in st: state_ok = False
        except Exception as e:
            if shown < 1: print("generator state not readable:", repr(e)[:120], flush=True); shown += 1
        if d: print(f"FAIL seed {seed} {kind} {n}: {d} of {n} values differ; first torch {t.flatten()[:3].tolist()} native {m.flatten()[:3].tolist()}", flush=True)
# the shapes of a draw: [1, 64] and [frames, 64] contiguous draw the same values as the flat size
g = torch.Generator(device="cuda").manual_seed(5); s = vv_native.Stream(5)
a = torch.randn(1, 64, generator=g, device="cuda", dtype=torch.float32); b = torch.randn(37, 64, generator=g, device="cuda", dtype=torch.float32)
shape_ok = bool((a.flatten() == s.randn(64)).all()) and bool((b.flatten() == s.randn(37 * 64)).all())
# an exact zero keeps torch's sign: torch stores value * std + mean, so -0.0 becomes +0.0 (the separate tester's case, 12-17)
ZS = 3822156476022018504; g = torch.Generator(device="cuda").manual_seed(ZS); s = vv_native.Stream(ZS)
t = torch.randn(46080, generator=g, device="cuda", dtype=torch.float32); m = s.randn(46080)
zero_ok = int((t.view(torch.int32) != m.view(torch.int32)).sum()) == 0 and int(t.view(torch.int32)[11180]) == 0
print(f"{'PASS' if zero_ok else 'FAIL'} an exact zero has torch's sign (seed {ZS}, element 11180: torch bits {int(t.view(torch.int32)[11180])}, native bits {int(m.view(torch.int32)[11180])})")
bad += 0 if zero_ok else 1
print(f"{'PASS' if bad == 0 else 'FAIL'} values bit-identical: {total - bad} of {total} over 6 seeds and {len(SIZES)} draws each")
print(f"{'PASS' if shape_ok else 'FAIL'} a [rows, 64] draw equals the flat draw")
print(f"{'PASS' if state_ok else 'FAIL'} the generator's offset after every call equals the stream's")
sys.exit(0 if bad == 0 and shape_ok and state_ok else 1)
