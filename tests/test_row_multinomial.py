#!/usr/bin/env python
"""test_row_multinomial.py: vv_fast.row_multinomial, the per-row token sampler, on a GPU (the generators are CUDA generators).

  A  parity   for rows that are valid distributions, the tokens equal those of a reference copy of the function (the version before the
              bad-row mark; its source is read from --ref-src, default $VVT_REF/vibevoice_turbo/vv_fast.py) for the same generator seeds:
              N draws (default 20,000) at the real vocabulary width (--vocab, default 151936), over four kinds of row: dense softmax,
              top-p-filtered rows (most entries exactly 0, not renormalized and renormalized), a few nonzero entries, and rows of
              total != 1 (unnormalized). Every drawn token must also have probability > 0.
  B  bad rows a row holding a NaN, +inf, -inf, an inf and a -inf together, summing to 0 or with a negative total returns vv_fast.BAD_ROW (-1);
              every other row of the same call returns exactly what it returns in a call without the bad rows (same seeds, bad rows
              removed). Bad rows first, in the middle and last; several at once; float32 and bfloat16 input.
Run:  python tests/test_row_multinomial.py [--draws N] [--vocab V] [--ref-src PATH]
"""
import argparse, ast, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, ROOT)
ap = argparse.ArgumentParser(); ap.add_argument("--draws", type=int, default=20000); ap.add_argument("--vocab", type=int, default=151936)
ap.add_argument("--ref-src", default=os.path.join(os.environ.get("VVT_REF", ""), "vibevoice_turbo", "vv_fast.py"))
a = ap.parse_args()
import torch
from vibevoice_turbo import vv_fast
checks = {}
def check(k, ok, d=""): checks[k] = bool(ok); print(f"{'PASS' if ok else 'FAIL'} {k}: {d}", flush=True)
src = open(a.ref_src, encoding="utf-8").read(); ref_ns = {"torch": torch}
for n in ast.parse(src).body:
    if isinstance(n, ast.FunctionDef) and n.name == "row_multinomial": exec(compile(ast.Module([n], []), a.ref_src, "exec"), ref_ns)
ref = ref_ns["row_multinomial"]; new = vv_fast.row_multinomial
print("reference function from", a.ref_src, "| under test:", vv_fast.__file__, "| has BAD_ROW:", hasattr(vv_fast, "BAD_ROW"), flush=True)
dev = "cuda"; V = a.vocab
def gens(seeds): return [torch.Generator(device=dev).manual_seed(int(s)) for s in seeds]

def rows(kind, B, g):
    """B rows of one kind, float32 [B, V]."""
    lg = torch.randn(B, V, device=dev, generator=g) * 3
    if kind == "dense": return torch.softmax(lg, -1)
    if kind in ("topp", "topp_renorm"):
        p = torch.softmax(lg * 1.5, -1); sp, si = p.sort(-1, descending=True); cs = sp.cumsum(-1)
        sp = sp.masked_fill(cs - sp > 0.95, 0.0); out = torch.zeros_like(p).scatter(-1, si, sp)
        return out / out.sum(-1, keepdim=True) if kind == "topp_renorm" else out
    if kind == "few":   # 1 to 4 nonzero entries, everything else exactly 0
        out = torch.zeros(B, V, device=dev)
        for i in range(B):
            k = int(torch.randint(1, 5, (1,), device=dev, generator=g)); idx = torch.randint(0, V, (k,), device=dev, generator=g)
            out[i, idx] = torch.rand(k, device=dev, generator=g) + 0.01
        return out / out.sum(-1, keepdim=True)
    if kind == "unnorm": return torch.softmax(lg, -1) * (torch.rand(B, 1, device=dev, generator=g) * 10 + 0.1)
    raise ValueError(kind)

# ---- A
kinds = ("dense", "topp", "topp_renorm", "few", "unnorm"); B = 4; per = max(1, a.draws // (len(kinds) * B)); G = torch.Generator(device=dev).manual_seed(7)
tot = diff = zero_p = 0; t0 = time.time(); first = None; nz_total = []
for kind in kinds:
    d_kind = n_kind = 0
    for it in range(per):
        p = rows(kind, B, G); seeds = [1000 * it + 17 * j + 3 for j in range(B)]
        t_old = ref(p, gens(seeds)); t_new = new(p, gens(seeds)); n_kind += B
        bad = (t_old != t_new).nonzero().flatten().tolist(); d_kind += len(bad)
        if bad and first is None: first = (kind, it, bad, t_old.tolist(), t_new.tolist())
        zp = (p.gather(1, t_new.clamp(min=0).unsqueeze(1)).squeeze(1) <= 0).sum().item(); zero_p += zp
        if it == 0: nz_total.append((kind, int((p[0] > 0).sum())))
    tot += n_kind; diff += d_kind
    check(f"A {kind}: tokens identical to the reference function", d_kind == 0, f"{n_kind} draws, {d_kind} differ")
check(f"A all kinds: {tot} draws at width {V}, tokens identical", diff == 0 and tot >= 10000, f"{tot} draws, {diff} differ, {time.time()-t0:.1f}s; first difference {first}")
check("A every drawn token has probability > 0", zero_p == 0, f"{zero_p} draws on a zero-probability token")
print("nonzero entries in the first row of each kind:", nz_total, flush=True)

# ---- B
BAD = getattr(vv_fast, "BAD_ROW", None)
check("B0 vv_fast.BAD_ROW exists and is -1", BAD == -1, f"{BAD!r}")
def make_bad(kind, g):
    p = rows("dense", 1, g)[0].clone()
    if kind == "nan": p[V // 3] = float("nan")
    elif kind == "nan_first": p[0] = float("nan")
    elif kind == "nan_last": p[-1] = float("nan")
    elif kind == "inf": p[V // 2] = float("inf")
    elif kind == "neg_inf": p[V // 2] = float("-inf")
    elif kind == "inf_and_neg_inf": p[5] = float("inf"); p[9] = float("-inf")
    elif kind == "all_nan": p[:] = float("nan")
    elif kind == "zero": p[:] = 0
    elif kind == "neg_total": p = -p
    else: raise ValueError(kind)
    return p
bad_kinds = ("nan", "nan_first", "nan_last", "inf", "neg_inf", "inf_and_neg_inf", "all_nan", "zero", "neg_total")
for dt in (torch.float32, torch.bfloat16):
    for kind in bad_kinds:
        ok_all = True; why = []
        for pos in ("first", "middle", "last"):
            for rep in range(5):
                good = rows("topp" if rep % 2 else "dense", 4, G); bad = make_bad(kind, G).unsqueeze(0)
                at = {"first": 0, "middle": 2, "last": 4}[pos]
                P = torch.cat([good[:at], bad, good[at:]]).to(dt); seeds = [900 + 31 * rep + j for j in range(5)]
                out = new(P, gens(seeds))
                keep = [i for i in range(5) if i != at]
                clean = new(P[keep], gens([seeds[i] for i in keep]))
                if int(out[at]) != -1: ok_all = False; why.append(f"{pos}/{rep}: bad row gave {int(out[at])}")
                if not torch.equal(out[keep], clean): ok_all = False; why.append(f"{pos}/{rep}: good rows changed {out[keep].tolist()} vs {clean.tolist()}")
        check(f"B {str(dt).replace('torch.', '')} {kind}: BAD_ROW, other rows unchanged (15 calls)", ok_all, "; ".join(why[:2]))
    # several bad rows in one call
    good = rows("dense", 5, G); P = torch.stack([good[0], make_bad("nan", G), good[1], make_bad("zero", G), good[2], make_bad("inf", G), good[3], good[4]]).to(dt)
    seeds = list(range(50, 58)); out = new(P, gens(seeds)); keep = [0, 2, 4, 6, 7]; clean = new(P[keep], gens([seeds[i] for i in keep]))
    check(f"B {str(dt).replace('torch.', '')} three bad rows in one call", out[[1, 3, 5]].tolist() == [-1, -1, -1] and torch.equal(out[keep], clean), f"{out.tolist()} vs good-only {clean.tolist()}")
# not claimed: a negative entry inside a row with a positive total is not checked (documented). Reported only.
p = rows("dense", 1, G); p[0, 5] = -0.01; r = new(p, gens([1])).tolist(); print("INFO negative entry inside a positive-total row ->", r, "(documented as not checked)", flush=True)
bad_ = [k for k, v in checks.items() if not v]; print(f"\n{len(checks) - len(bad_)} PASS, {len(bad_)} FAIL of {len(checks)} checks", flush=True)
if bad_: print("FAILED: " + "; ".join(bad_))
