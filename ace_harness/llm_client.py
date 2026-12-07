"""Shared OpenAI-compatible chat client. Same server your solver script
uses (local vLLM by default) — override via env vars if you want the
Critic/Consolidator on a different (e.g. cheaper) model than the Solver.

Request log (opt-in, off by default): set_request_log(path), or env
ACE_REQUEST_LOG=<path>, appends one JSON line per chat() call with hashes of
the exact request and reply (see _log_request). ACE_REQUEST_LOG_FULL=1 also
stores the messages and the raw reply. Logging only reads the request after
it was sent; it never changes it.
"""
import contextlib
import hashlib
import json
import os
from openai import OpenAI

API_BASE_URL = os.environ.get("ACE_LLM_BASE_URL", "http://127.0.0.1:8000/v1")
API_KEY = os.environ.get("ACE_LLM_API_KEY", "EMPTY")

SOLVER_MODEL = os.environ.get("ACE_SOLVER_MODEL", "Qwen/Qwen2.5-32B-Instruct-AWQ")
DEBATER_MODEL = os.environ.get("ACE_DEBATER_MODEL", SOLVER_MODEL)
CONSOLIDATOR_MODEL = os.environ.get("ACE_CONSOLIDATOR_MODEL", SOLVER_MODEL)

_client = None

# Every role prompt in agents.py starts with one of these, so usage can be
# attributed per role without changing any request.
_ROLE_PREFIXES = (
    ("You are an autonomous ReAct Portfolio Manager", "solver"),
    ("You are a portfolio Debater", "debater"),
    ("You are a portfolio Reflector", "reflector"),
    ("You are the Curator", "consolidator"),
    ("You are a Risk Tuner", "risk_tuner"),
)


def _zero():
    # truncated: replies that stopped at max_tokens (finish_reason "length");
    # unparsed: replies a caller could not parse, so their content was dropped
    return {"prompt": 0, "completion": 0, "total": 0, "calls": 0, "truncated": 0, "unparsed": 0}


# Cumulative token usage across all chat() calls in this process.
_token_counts = _zero()
_role_counts = {}

# path: JSONL file to append to (None = off); i: calls logged since it was set
_request_log = {"path": os.environ.get("ACE_REQUEST_LOG") or None, "i": 0}


def get_client():
    global _client
    if _client is None:
        _client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
    return _client


def classify_role(messages) -> str:
    system = messages[0].get("content", "") if messages else ""
    for prefix, role in _ROLE_PREFIXES:
        if system.startswith(prefix):
            return role
    return "other"


def get_token_counts() -> dict:
    """Return a copy of cumulative token counts since process start (or last reset)."""
    return dict(_token_counts)


def get_token_counts_by_role() -> dict:
    return {role: dict(c) for role, c in _role_counts.items()}


def reset_token_counts():
    """Reset counters to zero (call between backtests if running multiple in one process)."""
    _token_counts.update(_zero())
    _role_counts.clear()


def set_request_log(path):
    """Append one line per chat() call to `path` from now on (None turns the
    log off). The call index "i" restarts at 0. The file is not truncated."""
    _request_log["path"] = path or None
    _request_log["i"] = 0


def get_request_log():
    return _request_log["path"]


def request_log_full() -> bool:
    return os.environ.get("ACE_REQUEST_LOG_FULL") == "1"


@contextlib.contextmanager
def request_log(path, truncate=True):
    """Log every chat() call inside the block to `path` (truncated first by
    default); the previous setting, including its call index, is restored after."""
    saved = dict(_request_log)
    if truncate:
        open(path, "w").close()
    set_request_log(path)
    try:
        yield path
    finally:
        _request_log.update(saved)


def _sha(text) -> str:
    return hashlib.sha256((text if isinstance(text, str) else str(text)).encode("utf-8")).hexdigest()


def _log_request(model, messages, temperature, max_tokens, stop, response, raw, text):
    choice = response.choices[0]
    usage = getattr(response, "usage", None)
    request = {"model": model, "messages": messages, "temperature": temperature,
               "max_tokens": max_tokens, "stop": stop}
    record = {
        "i": _request_log["i"],
        "role": classify_role(messages),
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stop": stop,
        "n_messages": len(messages),
        "req_sha": _sha(json.dumps(request, sort_keys=True, ensure_ascii=False)),
        "sys_sha": _sha(messages[0].get("content", "")) if messages else None,
        "resp_sha": _sha(raw),
        "text_sha": _sha(text),
        "finish_reason": getattr(choice, "finish_reason", None),
        "prompt_tokens": getattr(usage, "prompt_tokens", None) if usage is not None else None,
        "completion_tokens": getattr(usage, "completion_tokens", None) if usage is not None else None,
    }
    if request_log_full():
        record["messages"] = messages
        record["response"] = raw
    line = json.dumps(record, ensure_ascii=False)  # serialized now: callers append to `messages` later
    with open(_request_log["path"], "a", encoding="utf-8") as f:
        f.write(line + "\n")
    _request_log["i"] += 1


def note_unparsed(role):
    """Count a reply whose JSON the caller could not parse."""
    _token_counts["unparsed"] += 1
    _role_counts.setdefault(role, _zero())["unparsed"] += 1


def chat(model, messages, temperature=0.0, max_tokens=700, stop=None):
    response = get_client().chat.completions.create(
        model=model, messages=messages, temperature=temperature,
        max_tokens=max_tokens, stop=stop,
    )
    role = _role_counts.setdefault(classify_role(messages), _zero())
    # Accumulate token usage if the server reports it (vLLM always does).
    usage = getattr(response, "usage", None)
    if usage is not None:
        for key, attr in (("prompt", "prompt_tokens"), ("completion", "completion_tokens"),
                          ("total", "total_tokens")):
            n = getattr(usage, attr, 0) or 0
            _token_counts[key] += n
            role[key] += n
    _token_counts["calls"] += 1
    role["calls"] += 1
    if getattr(response.choices[0], "finish_reason", None) == "length":
        _token_counts["truncated"] += 1
        role["truncated"] += 1
    msg = response.choices[0].message
    raw = msg.content or ""
    # Primary: content field.
    text = (msg.content or "").strip()
    # Fallback for vLLM builds that use --reasoning-parser and put the actual
    # response in reasoning_content (vLLM ≥0.6) or reasoning (older builds).
    if not text:
        text = (getattr(msg, "reasoning_content", None) or "").strip()
    if not text:
        text = (getattr(msg, "reasoning", None) or "").strip()
    # Qwen3 models emit <think>...</think> blocks when reasoning-parser is NOT
    # used (tokens appear inline in content). Strip the thinking block and keep
    # only the response that follows it.
    if "<think>" in text:
        import re as _re
        text = _re.sub(r"<think>.*?</think>", "", text, flags=_re.DOTALL).strip()
    if _request_log["path"]:
        _log_request(model, messages, temperature, max_tokens, stop, response, raw, text)
    return text
