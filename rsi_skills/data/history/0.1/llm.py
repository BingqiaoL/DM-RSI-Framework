"""Minimal API clients (requests only; no SDKs are installed). Keys come from ~/.config/rsi/api_keys.env and are
never printed. Every call's token usage is appended to a JSONL ledger so the report can state cost.
Generator: Anthropic (claude-sonnet-5-5). Judge: OpenAI (gpt-5.4-mini) -- different vendor from the generator.
"""
import json
import os
import re
import threading
import time
from pathlib import Path

import requests

GEN_MODEL = "claude-sonnet-5-5"
JUDGE_MODEL = "gpt-5.4-mini"
_lock = threading.Lock()
LEDGER = Path(os.environ.get("RSI_LLM_LEDGER", "llm_usage.jsonl"))


def _keys():
    p = Path.home() / ".config/rsi/api_keys.env"
    kv = {}
    for line in p.read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            kv[k.strip()] = v.strip()
    return kv


_K = None


def key(name):
    global _K
    if _K is None:
        _K = _keys()
    return _K[name]


def _log(rec):
    with _lock, open(LEDGER, "a") as f:
        f.write(json.dumps(rec) + "\n")


def _post(url, headers, body, tag, retries=6):
    for i in range(retries):
        try:
            r = requests.post(url, headers=headers, json=body, timeout=300)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 500, 502, 503, 504, 529):
                time.sleep(min(60, 2 ** i * 2))
                continue
            raise RuntimeError(f"{tag} HTTP {r.status_code}: {r.text[:300]}")
        except requests.RequestException as e:   # network hiccup -> retry
            if i == retries - 1:
                raise RuntimeError(f"{tag} network error: {e}") from e
            time.sleep(min(60, 2 ** i * 2))
    raise RuntimeError(f"{tag}: retries exhausted")


_spent = {"anthropic_out": 0}
MAX_OUT = int(os.environ.get("RSI_MAX_ANTHROPIC_OUT_TOKENS", "3000000"))   # cost guard (~$45 at $15/M out)


def claude(prompt, system=None, max_tokens=4096, tag="gen", temperature=None):
    # temperature is deprecated for claude-sonnet-5-5 (HTTP 400): never sent.
    if _spent["anthropic_out"] > MAX_OUT:
        raise RuntimeError("cost guard: anthropic output-token budget exhausted")
    body = {"model": GEN_MODEL, "max_tokens": max_tokens, "messages": [{"role": "user", "content": prompt}]}
    if system:
        body["system"] = system
    j = _post("https://api.anthropic.com/v1/messages",
              {"x-api-key": key("ANTHROPIC_API_KEY"), "anthropic-version": "2023-06-01",
               "content-type": "application/json"}, body, "anthropic")
    u = j.get("usage", {})
    _spent["anthropic_out"] += u.get("output_tokens", 0)
    _log({"vendor": "anthropic", "model": GEN_MODEL, "tag": tag, "in": u.get("input_tokens", 0),
          "out": u.get("output_tokens", 0), "t": time.time()})
    return "".join(c.get("text", "") for c in j.get("content", []) if c.get("type") == "text")


def gpt(prompt, system=None, max_tokens=4096, tag="judge"):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    j = _post("https://api.openai.com/v1/chat/completions",
              {"Authorization": f"Bearer {key('OPENAI_API_KEY')}", "content-type": "application/json"},
              {"model": JUDGE_MODEL, "messages": msgs, "max_completion_tokens": max_tokens}, "openai")
    u = j.get("usage", {})
    _log({"vendor": "openai", "model": JUDGE_MODEL, "tag": tag, "in": u.get("prompt_tokens", 0),
          "out": u.get("completion_tokens", 0), "t": time.time()})
    return j["choices"][0]["message"]["content"] or ""


def extract_json(text):
    """First JSON array/object in a model reply (tolerates ```json fences)."""
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1)
    start = min([i for i in (text.find("["), text.find("{")) if i >= 0], default=-1)
    if start < 0:
        raise ValueError("no JSON in reply")
    return json.JSONDecoder().raw_decode(text[start:])[0]


def usage_summary(ledger=LEDGER):
    tot = {}
    if not Path(ledger).exists():
        return tot
    for l in open(ledger):
        r = json.loads(l)
        k = (r["vendor"], r["model"], r["tag"])
        t = tot.setdefault(k, {"calls": 0, "in": 0, "out": 0})
        t["calls"] += 1
        t["in"] += r["in"]
        t["out"] += r["out"]
    return {" / ".join(k): v for k, v in tot.items()}
