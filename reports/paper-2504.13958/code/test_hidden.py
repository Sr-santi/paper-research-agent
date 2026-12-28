import json
import math

import pytest

from method import (
    exact_correctness,
    fine_correctness,
    format_reward,
    grpo_advantages,
    parse_tool_calls,
)


def block(*lines: str) -> str:
    return "<tool_call>\n" + "\n".join(lines) + "\n</tool_call>"


def test_parse_single_valid_block_line():
    text = block("{'name':'add','parameters':{'a':1}}".replace("'", '"'))
    assert parse_tool_calls(text) == [{"name": "add", "parameters": {"a": 1}}]


def test_parse_skips_empty_and_malformed_lines_and_keeps_order():
    text = block(
        '{"name": "first", "parameters": {"x": 1}}',
        "   ",
        "not json",
        '{"name": "second", "parameters": {}}',
    )
    assert parse_tool_calls(text) == [
        {"name": "first", "parameters": {"x": 1}},
        {"name": "second", "parameters": {}},
    ]


def test_parse_extra_closing_tag_ignored_and_multiple_blocks_in_order():
    text = (
        block('{"name": "a", "parameters": {"v": 1}}')
        + "</tool_call>"
        + block('{"name": "b", "parameters": {"v": 2}}')
    )
    assert parse_tool_calls(text) == [
        {"name": "a", "parameters": {"v": 1}},
        {"name": "b", "parameters": {"v": 2}},
    ]


def test_parse_rejects_non_dicts_and_bad_name_or_parameters():
    text = block(
        '["not", "a", "dict"]',
        '"a string"',
        "5",
        "null",
        "true",
        '{"name": 123, "parameters": {}}',
        '{"name": "ok", "parameters": []}',
        '{"name": "miss", "parameters": {}},',
        '{"name": "valid", "parameters": {"k": null}}',
    )
    assert parse_tool_calls(text) == [{"name": "valid", "parameters": {"k": None}}]


def test_parse_discards_extra_top_level_keys_but_preserves_parameters():
    text = block(
        '{"name": "f", "parameters": {"nested": {"a": 1}, "extra": [1, 2]}, '
        '"other": "discarded", "id": 7}'
    )
    assert parse_tool_calls(text) == [
        {"name": "f", "parameters": {"nested": {"a": 1}, "extra": [1, 2]}}
    ]


def test_parse_no_valid_calls_returns_empty():
    assert parse_tool_calls("") == []
    assert parse_tool_calls("nothing here") == []
    assert parse_tool_calls(block("garbage")) == []


def test_format_reward_valid_single_call_is_one():
    text = "prefix " + block('{"name": "add", "parameters": {"a": 1}}') + " suffix"
    assert format_reward(text) == 1


def test_format_reward_counts_case_order_and_parseability():
    good = block('{"name": "add", "parameters": {}}')
    assert format_reward(good + "\n" + good) == 0  # two of each tag
    assert format_reward("</tool_call> " + good) == 0  # extra closing
    assert format_reward(good.replace("<tool_call>", "<TOOL_CALL>")) == 0
    assert format_reward(
        "</tool_call>\n" + '{"name": "add", "parameters": {}}' + "\n<tool_call>"
    ) == 0
    assert format_reward("<tool_call>not json</tool_call>") == 0


def test_fine_correctness_exact_and_no_call():
    gold = {"name": "add", "parameters": {"a": 1, "b": 2}}
    text = block(json.dumps(gold))
    assert fine_correctness(text, gold) == pytest.approx(3.0)
    assert fine_correctness("no calls", gold) == pytest.approx(-3.0)


def test_fine_correctness_partial_example():
    gold = {"name": "add", "parameters": {"a": 1, "b": 2}}
    pred = {"name": "add", "parameters": {"a": 1, "c": 9}}
    text = block(json.dumps(pred))
    # name_equal=1, jaccard=1/3, value_matches=1, S=4 -> 6*(7/12)-3 = 0.5
    assert fine_correctness(text, gold) == pytest.approx(0.5)


def test_fine_correctness_empty_keys_and_uses_first_call():
    gold = {"name": "noop", "parameters": {}}
    first = {"name": "noop", "parameters": {}}
    second = {"name": "other", "parameters": {}}
    text = block(json.dumps(first), json.dumps(second))
    assert fine_correctness(text, gold) == pytest.approx(3.0)


def test_exact_correctness_matches_and_mismatches():
    gold = {"name": "add", "parameters": {"a": 1, "b": 2}}
    assert exact_correctness(block(json.dumps(gold)), gold) == pytest.approx(3.0)
    same_name = {"name": "add", "parameters": {"a": 1, "b": 3}}
    assert exact_correctness(block(json.dumps(same_name)), gold) == pytest.approx(-3.0)
    other_name = {"name": "sub", "parameters": {"a": 1, "b": 2}}
    assert exact_correctness(block(json.dumps(other_name)), gold) == pytest.approx(-3.0)
    assert exact_correctness("nothing", gold) == pytest.approx(-3.0)


def test_grpo_advantages_empty_and_zero_variance():
    assert grpo_advantages([]) == []
    assert grpo_advantages([2.0, 2.0, 2.0]) == pytest.approx([0.0, 0.0, 0.0])


def test_grpo_advantages_values_and_sign():
    rewards = [0.0, 1.0]
    adv = grpo_advantages(rewards)
    # mean=0.5, population std=0.5, eta=1e-6
    expected = (0.5) / (0.5 + 1e-6)
    assert adv == pytest.approx([-expected, expected])
    assert adv[1] > 0 > adv[0]


def test_grpo_advantages_eta_effect():
    rewards = [0.0, 2.0]
    adv = grpo_advantages(rewards, eta=0.5)
    # mean=1, std=1 -> [(0-1)/(1.5), (2-1)/(1.5)]
    assert adv == pytest.approx([-1.0 / 1.5, 1.0 / 1.5])
