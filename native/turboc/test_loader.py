#!/usr/bin/env python
"""test_loader.py: chunk T1, the C++ checkpoint reader (st_cli) against the safetensors library: every tensor's name, dtype,
shape and two checksums of its bytes. Run:  python test_loader.py CHECKPOINT_DIR   (no GPU)"""
import glob, os, subprocess, sys, time
import numpy as np, torch
from safetensors import safe_open
HERE = os.path.dirname(os.path.abspath(__file__)); D = sys.argv[1]
t = time.time(); out = subprocess.run([os.path.join(HERE, "st_cli"), D], capture_output=True, text=True, check=True).stdout.strip().split("\n"); tc = time.time() - t
cpp = {}
for l in out: n, dt, sh, a, b = l.split(" "); cpp[n] = (dt, sh, int(a), int(b))
NAMES = {torch.bfloat16: "BF16", torch.float32: "F32", torch.float16: "F16", torch.int64: "I64", torch.int32: "I32", torch.bool: "BOOL", torch.uint8: "U8", torch.float64: "F64"}
VIEW = {2: torch.int16, 4: torch.int32, 8: torch.int64, 1: torch.uint8}
ref = {}; nbytes = 0
for f in sorted(glob.glob(os.path.join(D, "*.safetensors"))):
    with safe_open(f, "pt") as s:
        for n in s.keys():
            x = s.get_tensor(n).contiguous(); raw = x.view(VIEW[x.element_size()]).numpy().tobytes() if x.dtype != torch.bool else x.numpy().tobytes(); nbytes += len(raw)
            pad = (-len(raw)) % 8; w = np.frombuffer(raw + b"\0" * pad, dtype="<u8")
            with np.errstate(over="ignore"):
                a = int(w.sum(dtype=np.uint64)); b = int((w * np.arange(1, len(w) + 1, dtype=np.uint64)).sum(dtype=np.uint64))
            ref[n] = (NAMES[x.dtype], "x".join(map(str, x.shape)) or "scalar", a, b)
missing = sorted(set(ref) - set(cpp)); extra = sorted(set(cpp) - set(ref)); diff = [n for n in ref if n in cpp and ref[n] != cpp[n]]
print(f"tensors: reference {len(ref)}, c++ {len(cpp)}; bytes {nbytes}; missing {len(missing)}, extra {len(extra)}, different {len(diff)}; st_cli took {tc:.1f} s")
for n in (missing + extra + diff)[:10]: print("  ", n, ref.get(n), cpp.get(n))
ok = not missing and not extra and not diff and len(ref) > 0
print("PASS" if ok else "FAIL", "T1 every tensor's dtype, shape and bytes equal"); sys.exit(0 if ok else 1)
