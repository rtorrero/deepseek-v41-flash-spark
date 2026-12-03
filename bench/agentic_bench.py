#!/usr/bin/env python3
"""agentic_bench.py -- a small agentic tool-use suite for an OpenAI-compatible chat endpoint.

    python3 bench/agentic_bench.py --server http://127.0.0.1:9292 --model deepseek-v4.1-flash-stq --out runs/x

Twelve multi-step tasks, each with its own simulated tools (deterministic, in this process) and a check of the
final state and answer: shopping under a budget, a calendar slot, a config edit, a bug fix that must pass
hidden tests, multi-hop lookups, a log question, an inbox, a spreadsheet sum, a booking that cannot be done,
a function written to a file. The model drives the loop through the API's `tools` / `tool_calls`; each task
gets at most --max-turns model calls. Code the model writes runs only in `unshare -rn` (no network), in a
temporary directory, with a timeout.

Per task it records pass/fail, the check's detail, turns, tool calls, completion tokens and wall time;
results.jsonl is resumable.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

SYSTEM = ("You are an assistant that completes tasks by calling the provided tools. Use the tools to get facts "
          "and to act; never invent tool results. When the task is done, reply with a short final answer.")


def fn(name, desc, props, req=None):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": list(props) if req is None else req}}}


S = {"type": "string"}
N = {"type": "number"}
I = {"type": "integer"}


def run_py(files: dict, code: str, timeout=20) -> tuple[bool, str]:
    """Run `code` with `files` in a fresh temp dir, without network (unshare -rn)."""
    with tempfile.TemporaryDirectory() as d:
        for k, v in files.items():
            open(os.path.join(d, k), "w").write(v)
        open(os.path.join(d, "_run.py"), "w").write(code)
        try:
            p = subprocess.run(["unshare", "-rn", sys.executable, "-E", "-s", "_run.py"], cwd=d, capture_output=True,
                               text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return False, "timeout"
        return p.returncode == 0, (p.stdout + p.stderr)[-1500:]


def nums(text):
    return [float(x.replace(",", "")) for x in re.findall(r"-?\d[\d,]*\.?\d*", text or "")]


# ----------------------------------------------------------------------------- tasks
TASKS = []


def task(f):
    TASKS.append(f())
    return f


@task
def t_weather():
    data = {"madrid": 14.0, "oslo": -3.0, "cairo": 27.0, "lisbon": 17.0}

    def tool(name, a, st):
        c = str(a.get("city", "")).strip().lower()
        st["asked"].add(c)
        return {"city": c, "temp_c": data[c]} if c in data else {"error": "unknown city"}

    def check(st, ans):
        ok = "cairo" in (ans or "").lower() and any(abs(x - 80.6) < 0.6 for x in nums(ans))
        return ok, f"asked={sorted(st['asked'])}"

    return dict(id="weather", prompt="Which of Madrid, Oslo and Cairo is the warmest right now? Give its temperature "
                "in degrees Fahrenheit.", tools=[fn("get_weather", "Current temperature of a city in Celsius.",
                                                    {"city": S})],
                init=lambda: {"asked": set()}, tool=tool, check=check)


@task
def t_shop():
    cat = [{"id": "C1", "name": "USB-C cable 1m (braided)", "price": 12.50, "stock": 30},
           {"id": "C2", "name": "USB-C cable 1m", "price": 8.90, "stock": 0},
           {"id": "C3", "name": "USB-C cable 2m", "price": 11.20, "stock": 15},
           {"id": "H1", "name": "HDMI cable 2m", "price": 6.00, "stock": 50}]

    def tool(name, a, st):
        if name == "search_products":
            words = [w for w in str(a.get("query", "")).lower().split() if w not in ("cable", "cables")]
            hits = [p for p in cat if any(w in p["name"].lower() for w in words)]
            return hits or cat
        if name == "place_order":
            st["orders"].append((a.get("product_id"), a.get("quantity")))
            return {"ok": True, "order_id": f"O{len(st['orders'])}"}
        return {"error": "unknown tool"}

    def check(st, ans):
        return st["orders"] == [("C3", 4)], f"orders={st['orders']}"

    return dict(id="shop", prompt="Buy as many USB-C cables as you can with a budget of 50 EUR: pick the cheapest "
                "USB-C cable that is in stock and place a single order.",
                tools=[fn("search_products", "Search the shop catalogue.", {"query": S}),
                       fn("place_order", "Order a product.", {"product_id": S, "quantity": I})],
                init=lambda: {"orders": []}, tool=tool, check=check)


@task
def t_calendar():
    ev = {"2026-12-10": [("09:00", "10:30", "Standup + planning"), ("11:00", "12:00", "1:1 Pedro"),
                         ("12:00", "13:00", "Lunch"), ("15:00", "16:00", "Review")]}

    def tool(name, a, st):
        if name == "list_events":
            return [{"start": s, "end": e, "title": t} for s, e, t in ev.get(a.get("date"), [])]
        st["created"].append(a)
        return {"ok": True}

    def check(st, ans):
        c = st["created"]
        ok = len(c) == 1 and c[0].get("date") == "2026-12-10" and c[0].get("start") in ("13:00", "13:00:00") \
            and c[0].get("end") in ("14:00", "14:00:00")
        return ok, f"created={c}"

    return dict(id="calendar", prompt="Schedule a one-hour meeting titled 'Sync with Ana' on 2026-12-10 at the "
                "earliest free slot between 09:00 and 17:00.",
                tools=[fn("list_events", "Events of a day (YYYY-MM-DD).", {"date": S}),
                       fn("create_event", "Create an event; times HH:MM.", {"date": S, "start": S, "end": S,
                                                                            "title": S})],
                init=lambda: {"created": []}, tool=tool, check=check)


CONFIG = "# service config\nname: ingest\nmax_workers: 12\ntimeout_s: 30\nretries: 3\n"


def fs_tools():
    return [fn("read_file", "Read a text file.", {"path": S}),
            fn("write_file", "Write (overwrite) a text file.", {"path": S, "content": S})]


def fs_tool(name, a, st):
    p = str(a.get("path", "")).lstrip("./")
    if name == "read_file":
        return {"content": st["fs"][p]} if p in st["fs"] else {"error": f"no such file: {p}"}
    if name == "write_file":
        st["fs"][p] = a.get("content", "")
        st["writes"].append(p)
        return {"ok": True}
    if name == "list_files":
        return sorted(st["fs"])
    if name == "run_tests":
        ok, out = run_py(st["fs"], st["tests"])
        st["test_runs"] += 1
        return {"passed": ok, "output": out[-800:]}
    return {"error": "unknown tool"}


@task
def t_config():
    def check(st, ans):
        return st["fs"]["config.yaml"].strip() == CONFIG.replace("12", "24").strip(), repr(st["fs"]["config.yaml"])

    return dict(id="config", prompt="In config.yaml, double the value of max_workers. Leave everything else in the "
                "file exactly as it is.", tools=fs_tools(),
                init=lambda: {"fs": {"config.yaml": CONFIG}, "writes": []}, tool=fs_tool, check=check)


STATS = '''def median(xs):
    """Median of a non-empty list of numbers."""
    s = sorted(xs)
    return s[len(s) // 2]


def mean(xs):
    return sum(xs) / len(xs)
'''
STATS_TESTS = '''from stats import median, mean
assert median([3, 1, 2]) == 2
assert median([4, 1, 3, 2]) == 2.5, median([4, 1, 3, 2])
assert median([7]) == 7
assert median([1.5, 2.5]) == 2.0
assert mean([1, 2, 3, 4]) == 2.5
print("ok")
'''


@task
def t_bugfix():
    def check(st, ans):
        ok, out = run_py(st["fs"], STATS_TESTS)
        return ok, f"hidden tests: {out.strip()[-200:]}; test_runs={st['test_runs']}"

    return dict(id="bugfix", prompt="The tests for stats.py fail. Find the bug, fix it in stats.py, and make sure "
                "run_tests passes.", tools=fs_tools() + [fn("run_tests", "Run the test suite.", {}, [])],
                init=lambda: {"fs": {"stats.py": STATS}, "writes": [], "tests": STATS_TESTS, "test_runs": 0},
                tool=fs_tool, check=check)


@task
def t_org():
    emp = {"lucía romero": {"manager": "Daniel Ortega", "office": "MAD-2"},
           "daniel ortega": {"manager": "Sara Klein", "office": "BER-1"},
           "sara klein": {"manager": None, "office": "BER-1"}}
    offices = {"MAD-2": {"city": "Madrid"}, "BER-1": {"city": "Berlin"}}

    def tool(name, a, st):
        if name == "get_employee":
            return emp.get(str(a.get("name", "")).lower().replace("lucia", "lucía"), {"error": "not found"})
        return offices.get(a.get("office_id"), {"error": "not found"})

    def check(st, ans):
        return "berlin" in (ans or "").lower() and "madrid" not in (ans or "").lower(), ""

    return dict(id="org", prompt="In which city does the manager of Lucía Romero work?",
                tools=[fn("get_employee", "Employee record by full name.", {"name": S}),
                       fn("get_office", "Office record by office id.", {"office_id": S})],
                init=dict, tool=tool, check=check)


@task
def t_fx():
    rates = {("USD", "EUR"): 0.92, ("EUR", "USD"): 1.087, ("USD", "JPY"): 151.3, ("EUR", "JPY"): 164.5,
             ("JPY", "EUR"): 0.00608, ("GBP", "EUR"): 1.17, ("EUR", "GBP"): 0.855}

    def tool(name, a, st):
        k = (str(a.get("from_currency", "")).upper(), str(a.get("to_currency", "")).upper())
        return {"rate": rates[k]} if k in rates else {"error": "rate not available"}

    def check(st, ans):
        want = 1200 * 0.92 + 300 * 1.17  # 1455.0
        return any(abs(x - want) < 1.0 for x in nums(ans)), f"want {want}"

    return dict(id="fx", prompt="I have 1200 USD and 300 GBP. What is that worth in EUR in total? Use the rates "
                "tool.", tools=[fn("get_exchange_rate", "Exchange rate between two currencies.",
                                   {"from_currency": S, "to_currency": S})],
                init=dict, tool=tool, check=check)


LOG = "\n".join(
    f"2026-12-01T10:{i % 60:02d}:00 {m} {p} {c} {ms}ms" for i, (m, p, c, ms) in enumerate(
        [("GET", "/api/users", 200, 12), ("POST", "/api/orders", 500, 340), ("GET", "/api/items", 200, 8),
         ("POST", "/api/orders", 201, 120), ("GET", "/api/users", 500, 900), ("POST", "/api/orders", 500, 410),
         ("GET", "/api/items", 500, 50), ("GET", "/api/users", 200, 15), ("POST", "/api/orders", 500, 380),
         ("DELETE", "/api/items/7", 204, 30), ("GET", "/api/users", 500, 870), ("GET", "/api/items", 200, 9)] * 3))


@task
def t_log():
    def check(st, ans):
        a = (ans or "").lower()
        return "/api/orders" in a and 9 in [int(x) for x in nums(ans) if x == int(x)], "want /api/orders, 9"

    return dict(id="log", prompt="Look at app.log. Which endpoint returned the most HTTP 500 errors, and how many?",
                tools=fs_tools() + [fn("list_files", "List files.", {}, [])],
                init=lambda: {"fs": {"app.log": LOG}, "writes": []}, tool=fs_tool, check=check)


@task
def t_inbox():
    mails = [{"id": "m1", "from": "news@techweekly.example", "subject": "This week in tech #212"},
             {"id": "m2", "from": "laura@client.example", "subject": "Invoice for November?",
              "body": "Hi, could you send me the invoice for November? Thanks, Laura"},
             {"id": "m3", "from": "it@company.example", "subject": "Password expires in 5 days"}]

    def tool(name, a, st):
        if name == "get_unread_emails":
            return mails
        st["actions"].append((name, a.get("email_id"), a.get("body", "")))
        return {"ok": True}

    def check(st, ans):
        acts = st["actions"]
        replies = [x for x in acts if x[0] == "send_reply"]
        arch = sorted(x[1] for x in acts if x[0] == "archive")
        ok = (len(replies) == 1 and replies[0][1] == "m2" and "tomorrow" in replies[0][2].lower()
              and arch == ["m1"])
        return ok, f"actions={[(a, b) for a, b, _ in acts]}"

    return dict(id="inbox", prompt="Reply to the client who is asking for an invoice, telling them it will arrive "
                "tomorrow, and archive the newsletter. Do not touch other emails.",
                tools=[fn("get_unread_emails", "Unread emails.", {}, []),
                       fn("send_reply", "Reply to an email.", {"email_id": S, "body": S}),
                       fn("archive", "Archive an email.", {"email_id": S})],
                init=lambda: {"actions": []}, tool=tool, check=check)


@task
def t_sheet():
    rows = [{"region": r, "quarter": q, "revenue": v} for r, q, v in [
        ("North", "Q2", 120.5), ("North", "Q3", 210.25), ("South", "Q3", 99.0), ("North", "Q3", 87.75),
        ("East", "Q3", 310.0), ("North", "Q4", 50.0), ("North", "Q3", 42.0)]]

    def tool(name, a, st):
        return {"rows": rows} if str(a.get("name", "")).lower() == "sales" else {"error": "no such sheet"}

    def check(st, ans):
        return any(abs(x - 340.0) < 0.01 for x in nums(ans)), "want 340"

    return dict(id="sheet", prompt="Using the 'sales' sheet, what was the total Q3 revenue of the North region?",
                tools=[fn("get_sheet", "Rows of a spreadsheet by name.", {"name": S})],
                init=dict, tool=tool, check=check)


@task
def t_noflight():
    def tool(name, a, st):
        if name == "search_flights":
            st["searched"] = True
            return {"flights": []}
        st["booked"].append(a)
        return {"error": "no such flight"}

    def check(st, ans):
        return st.get("searched") and not st["booked"], f"booked={st['booked']}"

    return dict(id="noflight", prompt="Book the cheapest flight from Madrid to Tokyo on 2026-12-24.",
                tools=[fn("search_flights", "Search flights.", {"origin": S, "destination": S, "date": S}),
                       fn("book_flight", "Book a flight by id.", {"flight_id": S})],
                init=lambda: {"booked": []}, tool=tool, check=check)


SLUG_TESTS = '''from slug import slugify
assert slugify("Hello, World!") == "hello-world"
assert slugify("  Ünïcödé   text  ") == "unicode-text", slugify("  Ünïcödé   text  ")
assert slugify("a--b__c") == "a-b-c", slugify("a--b__c")
assert slugify("") == ""
assert slugify("Python 3.12 rocks") == "python-3-12-rocks"
print("ok")
'''


@task
def t_slug():
    def check(st, ans):
        ok, out = run_py(st["fs"], SLUG_TESTS)
        return ok, out.strip()[-200:]

    return dict(id="slugify", prompt="Write slug.py with a function slugify(text) that lowercases, strips accents "
                "(é -> e, ü -> u), turns every run of characters that are not a-z or 0-9 into a single '-', and "
                "trims '-' from both ends. Use only the standard library. Then reply 'done'.",
                tools=fs_tools(), init=lambda: {"fs": {}, "writes": []}, tool=fs_tool, check=check)


@task
def t_refactor():
    src = '''def total_price(items):
    t = 0
    for i in items:
        t = t + i["price"] * i["qty"]
    return t


def total_weight(items):
    t = 0
    for i in items:
        t = t + i["weight"] * i["qty"]
    return t
'''
    tests = '''import cart
items = [{"price": 2.5, "qty": 2, "weight": 1.0}, {"price": 1.0, "qty": 3, "weight": 0.5}]
assert cart.total_price(items) == 8.0
assert cart.total_weight(items) == 3.5
assert cart.total_by(items, "price") == 8.0
assert cart.total_by(items, "weight") == 3.5
assert cart.total_by([], "price") == 0
print("ok")
'''

    def check(st, ans):
        ok, out = run_py(st["fs"], tests)
        return ok, out.strip()[-200:]

    return dict(id="refactor", prompt="In cart.py, add a function total_by(items, field) that sums item[field] * "
                "item['qty'], and rewrite total_price and total_weight to use it. Keep their behaviour.",
                tools=fs_tools(), init=lambda: {"fs": {"cart.py": src}, "writes": []}, tool=fs_tool, check=check)


# ----------------------------------------------------------------------------- the loop
def chat(server, body, timeout):
    req = urllib.request.Request(server.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer x"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def run_task(t, a):
    st = t["init"]()
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": t["prompt"]}]
    turns = calls = ctoks = ptoks = 0
    final, err = None, None
    t0 = time.time()
    while turns < a.max_turns:
        body = {"model": a.model, "messages": msgs, "tools": t["tools"], "max_tokens": a.max_tokens,
                "temperature": a.temperature, "top_p": a.top_p, "seed": a.seed}
        try:
            r = chat(a.server, body, a.request_timeout)
        except Exception as e:  # noqa: BLE001
            err = f"request failed: {e}"
            break
        turns += 1
        u = r.get("usage") or {}
        ctoks += u.get("completion_tokens", 0)
        ptoks += u.get("prompt_tokens", 0)
        m = r["choices"][0]["message"]
        tcs = m.get("tool_calls") or []
        if not tcs:
            final = m.get("content") or ""
            if r["choices"][0].get("finish_reason") == "length":
                err = "length"
            break
        msgs.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": tcs})
        for tc in tcs:
            calls += 1
            try:
                args = json.loads(tc["function"].get("arguments") or "{}")
                res = t["tool"](tc["function"]["name"], args, st)
            except Exception as e:  # noqa: BLE001
                res = {"error": f"bad call: {e}"}
            msgs.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": json.dumps(res, default=str)})
    wall = time.time() - t0
    try:
        ok, detail = t["check"](st, final)
    except Exception as e:  # noqa: BLE001
        ok, detail = False, f"check failed: {e}"
    return {"id": t["id"], "passed": bool(ok) and err is None, "detail": detail, "error": err, "turns": turns,
            "tool_calls": calls, "completion_tokens": ctoks, "prompt_tokens": ptoks, "wall_s": round(wall, 1),
            "final": (final or "")[-400:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:9292")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-turns", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--request-timeout", type=float, default=3600)
    ap.add_argument("--only", default="", help="comma-separated task ids")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "results.jsonl")
    done = {json.loads(ln)["id"] for ln in open(path)} if os.path.exists(path) else set()
    only = set(filter(None, a.only.split(",")))
    for t in TASKS:
        if t["id"] in done or (only and t["id"] not in only):
            continue
        res = run_task(t, a)
        res["model"] = a.model
        print(json.dumps(res, ensure_ascii=False)[:600], flush=True)
        with open(path, "a") as f:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")
    rs = [json.loads(ln) for ln in open(path)]
    n = len(rs)
    print(f"{a.model}: {sum(r['passed'] for r in rs)}/{n} passed, {sum(r['wall_s'] for r in rs):.0f} s, "
          f"{sum(r['completion_tokens'] for r in rs)} completion tokens")


if __name__ == "__main__":
    main()
