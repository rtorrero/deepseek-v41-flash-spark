#!/usr/bin/env python3
"""The kit's lcb_eval.py with every candidate program run under `unshare -rn` (no network).

lcb_eval sandboxes only on macOS (sandbox-exec); on Linux it would run model-written code as is.
    python3 bench/run_lcb.py <lcb_eval.py> <its arguments...>
"""
import importlib.util
import sys

spec = importlib.util.spec_from_file_location("lcb_eval", sys.argv[1])
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
_orig = m._run
m._run = lambda argv, **kw: _orig(["unshare", "-rn", *argv], **kw)
sys.exit(m.main(sys.argv[2:]))
