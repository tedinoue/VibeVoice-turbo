"""serve_harness.py: load examples/serve.py as a library (model and all, no HTTP server), for tests that drive render_batch directly.

load_serve(root, model, out_dir, voices_dir, extra=[]) execs serve.py of the tree `root` up to (not including) its final
`...serve_forever()` statement, with sys.argv set as for the command line, and returns the module namespace (render_batch,
model, vv_fast, vv_rollback, MERGED, GUARDED, confine, request_jobs, ...). One call per process.
"""
import ast, os, sys

def load_serve(root, model, out_dir, voices_dir, extra=()):
    path = os.path.join(root, "examples", "serve.py"); src = open(path, encoding="utf-8").read(); tree = ast.parse(src)
    last = tree.body[-1]
    if not (isinstance(last, ast.Expr) and "serve_forever" in ast.unparse(last)): raise SystemExit("serve.py no longer ends in serve_forever(): update the harness")
    tree.body = tree.body[:-1]
    sys.argv = [path, "--model", model, "--out-dir", out_dir, "--voices-dir", voices_dir, "--port", "0", *extra]
    ns = {"__name__": "serve_live", "__file__": path}
    exec(compile(tree, path, "exec"), ns)
    return ns
