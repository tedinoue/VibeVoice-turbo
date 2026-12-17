#!/usr/bin/env python
"""test_n0.py: chunk N0, the toolchain proof. libvvnative.so's linear_bf16, called through ctypes on torch tensors, against F.linear:
the values (against an fp64 reference too), the time per call at 2 rows, and that loading the library adds no second CUDA context.
Run:  python native/test_n0.py   (after native/build.sh; needs a CUDA GPU, no model)"""
import ctypes, json, os, subprocess, sys, time
import torch, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); R = {"checks": {}}
def check(k, ok, d=""): R["checks"][k] = bool(ok); print(f"{'PASS' if ok else 'FAIL'} {k}: {d}", flush=True)
def smi():
    exe = "/usr/lib/wsl/lib/nvidia-smi" if os.path.exists("/usr/lib/wsl/lib/nvidia-smi") else "nvidia-smi"
    return int(subprocess.run([exe, "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()[0])
torch.zeros(1, device="cuda"); torch.cuda.synchronize()          # torch makes the context first
F.linear(torch.randn(2, 64, device="cuda", dtype=torch.bfloat16), torch.randn(8, 64, device="cuda", dtype=torch.bfloat16)); torch.cuda.synchronize()  # torch's own cuBLAS handle exists
m0 = smi()
lib = ctypes.CDLL(os.path.join(HERE, "libvvnative.so")); P = ctypes.c_void_p
lib.vvn_linear_bf16.argtypes = [P, P, P, P, ctypes.c_int, ctypes.c_int, ctypes.c_int]; lib.vvn_linear_bf16.restype = ctypes.c_int
rc = lib.vvn_init(); torch.cuda.synchronize(); m1 = smi()
check("init", rc == 0, f"rc {rc}")
check("no second context", m1 - m0 < 150, f"nvidia-smi used {m0} -> {m1} MiB after loading the library and creating its cuBLAS handle")
def native(x, W, b):
    y = torch.empty(x.shape[0], W.shape[0], device="cuda", dtype=torch.bfloat16)
    rc = lib.vvn_linear_bf16(x.data_ptr(), W.data_ptr(), b.data_ptr() if b is not None else None, y.data_ptr(), x.shape[0], W.shape[0], W.shape[1])
    if rc: raise RuntimeError(f"vvn_linear_bf16 rc {rc}")
    return y
torch.manual_seed(0); rows = []
for name, n, k, bias in (("q/o 1536x1536", 1536, 1536, True), ("k/v 256x1536", 256, 1536, True), ("gate/up 8960x1536", 8960, 1536, False), ("down 1536x8960", 1536, 8960, False)):
    W = (torch.randn(n, k, device="cuda") * 0.02).to(torch.bfloat16); b = (torch.randn(n, device="cuda") * 0.1).to(torch.bfloat16) if bias else None
    for t in (1, 2, 8):
        x = torch.randn(t, k, device="cuda").to(torch.bfloat16)
        ref = F.linear(x.double(), W.double(), b.double() if bias else None); yt = F.linear(x, W, b).double(); yn = native(x, W, b).double()
        et, en, d = float((yt - ref).norm() / ref.norm()), float((yn - ref).norm() / ref.norm()), float((yn - yt).abs().max())
        rows.append({"shape": name, "rows": t, "rel_err_torch": et, "rel_err_native": en, "max_abs_native_vs_torch": d})
        check(f"values {name} rows {t}", en <= max(2 * et, 2e-3), f"error vs fp64: torch {et:.5f}, native {en:.5f}; max |native - torch| {d:.4f}")
    x = torch.randn(2, k, device="cuda").to(torch.bfloat16)
    def timeit(fn, reps=300):
        for _ in range(20): fn()
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(reps): fn()
        torch.cuda.synchronize(); return 1e6 * (time.perf_counter() - t0) / reps
    y = torch.empty(2, n, device="cuda", dtype=torch.bfloat16); xp, Wp, bp, yp = x.data_ptr(), W.data_ptr(), (b.data_ptr() if bias else None), y.data_ptr()
    tt = timeit(lambda: F.linear(x, W, b)); tn = timeit(lambda: lib.vvn_linear_bf16(xp, Wp, bp, yp, 2, n, k))
    rows.append({"shape": name, "rows": 2, "us_per_call_torch": round(tt, 1), "us_per_call_native": round(tn, 1)})
    print(f"TIME {name} rows 2: F.linear {tt:.1f} us, native {tn:.1f} us per call (queued back to back, one sync at the end)", flush=True)
R["rows"] = rows; R["smi_mib"] = [m0, m1]
json.dump(R, open(os.path.join(HERE, "n0_result.json"), "w"), indent=1)
bad = [k for k, v in R["checks"].items() if not v]; print(f"{len(R['checks']) - len(bad)} PASS, {len(bad)} FAIL of {len(R['checks'])}"); sys.exit(1 if bad else 0)
