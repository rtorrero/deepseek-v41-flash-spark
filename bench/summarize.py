#!/usr/bin/env python3
"""summarize.py -- the bench directory's results as tables (markdown) and one JSON for the report.

    python3 bench/summarize.py /mnt/12tb/dsv41-sm70/bench-20261203
"""
import json
import os
import sys

MODELS = ["Qwen3.8-Flash-Next-NVFP4", "deepseek-v4.1-flash-stq", "deepseek-v4.1-flash-loop"]


def rows(path):
    return [json.loads(ln) for ln in open(path)] if os.path.exists(path) else []


def agentic(b, sub):
    out = {}
    for m in MODELS:
        rs = rows(os.path.join(b, sub, m, "results.jsonl"))
        if not rs:
            continue
        out[m] = {"n": len(rs), "pass": sum(r["passed"] for r in rs), "wall_s": sum(r["wall_s"] for r in rs),
                  "completion_tokens": sum(r["completion_tokens"] for r in rs),
                  "tool_calls": sum(r["tool_calls"] for r in rs), "turns": sum(r["turns"] for r in rs),
                  "failed": {r["id"]: (r["error"] or r["detail"])[:120] for r in rs if not r["passed"]},
                  "per_task": {r["id"]: {"pass": r["passed"], "wall_s": r["wall_s"], "turns": r["turns"],
                                         "tokens": r["completion_tokens"]} for r in rs}}
    return out


def lcb(b, sub):
    out = {}
    for m in MODELS:
        rs = rows(os.path.join(b, sub, m, "results.jsonl"))
        if not rs:
            continue
        toks = sum(r["completion_tokens"] or 0 for r in rs)
        wall = sum(r["wall_s"] for r in rs)
        out[m] = {"n": len(rs), "pass": sum(r["passed"] for r in rs),
                  "pass_lenient": sum(bool(r.get("passed_lenient", r["passed"])) for r in rs),
                  "cap_hits": sum(r["cap_hit"] for r in rs), "wall_s": wall, "completion_tokens": toks,
                  "tok_per_s": toks / max(wall, 1e-9),
                  "per_problem": {r["question_id"]: {"pass": r["passed"], "tokens": r["completion_tokens"],
                                                     "wall_s": r["wall_s"], "cap": r["cap_hit"]} for r in rs}}
    return out


def main():
    b = sys.argv[1]
    res = {"agentic": agentic(b, "agentic"), "agentic_grammar": agentic(b, "agentic-grammar"),
           "lcb_medium": lcb(b, "lcb"), "lcb_hard": lcb(b, "lcb-hard")}
    json.dump(res, open(os.path.join(b, "summary.json"), "w"), indent=1)
    for k in ("agentic", "agentic_grammar"):
        if not res[k]:
            continue
        print(f"\n## {k}\n\n| model | pass | wall | tokens | tool calls | failed |\n|---|---|---|---|---|---|")
        for m, s in res[k].items():
            print(f"| {m} | {s['pass']}/{s['n']} | {s['wall_s']:.0f} s | {s['completion_tokens']} | {s['tool_calls']} | "
                  f"{', '.join(s['failed'])} |")
    for k in ("lcb_medium", "lcb_hard"):
        if not res[k]:
            continue
        print(f"\n## {k}\n\n| model | pass | lenient | cap hits | wall | tokens | tok/s |\n|---|---|---|---|---|---|---|")
        for m, s in res[k].items():
            print(f"| {m} | {s['pass']}/{s['n']} | {s['pass_lenient']} | {s['cap_hits']} | {s['wall_s'] / 60:.1f} min | "
                  f"{s['completion_tokens']} | {s['tok_per_s']:.1f} |")


if __name__ == "__main__":
    main()
