"""Core reward / parsing utilities for the RLLA-style tool-call GRPO task."""

import json
import math
import re

_TOOL_BLOCK_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)


def parse_tool_calls(text: str) -> list[dict[str, object]]:
    """Parse one JSON tool call per non-empty line inside each <tool_call> block."""
    if not isinstance(text, str):
        return []
    calls = []
    for block in _TOOL_BLOCK_RE.findall(text):
        for line in block.split("\n"):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue
            name = obj.get("name")
            params = obj.get("parameters")
            if isinstance(name, str) and isinstance(params, dict):
                calls.append({"name": name, "parameters": params})
    return calls


def format_reward(text: str) -> int:
    """1 iff exactly one well-ordered <tool_call> pair with a parseable call."""
    if not isinstance(text, str):
        return 0
    if text.count("<tool_call>") != 1:
        return 0
    if text.count("</tool_call>") != 1:
        return 0
    if not (text.find("<tool_call>") < text.find("</tool_call>")):
        return 0
    return 1 if parse_tool_calls(text) else 0


def fine_correctness(pred_text: str, gold_call: dict[str, object]) -> float:
    """Granular name/key/value correctness in [-3, 3]."""
    calls = parse_tool_calls(pred_text)
    if not calls:
        return -3.0
    pred = calls[0]
    gold_name = gold_call["name"]
    gold_params = gold_call["parameters"]
    pred_params = pred["parameters"]

    name_equal = 1 if pred["name"] == gold_name else 0

    gold_keys = set(gold_params.keys())
    pred_keys = set(pred_params.keys())
    if not gold_keys and not pred_keys:
        jaccard = 1.0
    else:
        jaccard = len(gold_keys & pred_keys) / len(gold_keys | pred_keys)

    value_matches = 0
    for k, v in gold_params.items():
        if k in pred_params and pred_params[k] == v:
            value_matches += 1

    s = 2 + len(gold_keys)
    ratio = (name_equal + jaccard + value_matches) / s
    return float(min(max(6.0 * ratio - 3.0, -3.0), 3.0))


def exact_correctness(pred_text: str, gold_call: dict[str, object]) -> float:
    """3.0 iff the first parsed call equals the gold call exactly, else -3.0."""
    calls = parse_tool_calls(pred_text)
    if not calls:
        return -3.0
    pred = calls[0]
    if pred["name"] == gold_call["name"] and pred["parameters"] == gold_call["parameters"]:
        return 3.0
    return -3.0


def grpo_advantages(rewards: list[float], eta: float = 1e-6) -> list[float]:
    """Group-normalized advantages with population standard deviation."""
    rs = [float(r) for r in rewards]
    n = len(rs)
    if n == 0:
        return []
    mean = sum(rs) / n
    var = sum((r - mean) ** 2 for r in rs) / n
    std = math.sqrt(var)
    if std == 0.0:
        return [0.0] * n
    return [(r - mean) / (std + eta) for r in rs]
