from __future__ import annotations

import pytest

from jsonl_dataset_lint.schemas import (
    ParsedRecord,
    Turn,
    content_text,
    detect_schema,
    merge_consecutive_turns,
    parse_record,
)


def codes(parsed: ParsedRecord) -> list[str]:
    return [problem.code for problem in parsed.problems]


def levels(parsed: ParsedRecord) -> list[str]:
    return [problem.level for problem in parsed.problems]


# --- detection ---------------------------------------------------------


def test_detect_openai_messages():
    assert detect_schema({"messages": []}) == "openai-messages"


def test_detect_anthropic_messages_with_system():
    assert detect_schema({"system": "be nice", "messages": []}) == "anthropic-messages"


def test_detect_prompt_completion():
    assert detect_schema({"prompt": "a", "completion": "b"}) == "prompt-completion"


def test_detect_prompt_response_alias():
    assert detect_schema({"prompt": "a", "response": "b"}) == "prompt-completion"


def test_detect_instruction_output():
    assert detect_schema({"instruction": "a", "output": "b"}) == "instruction-output"


def test_detect_sharegpt():
    assert detect_schema({"conversations": []}) == "sharegpt"


def test_detect_unknown():
    assert detect_schema({"foo": "bar"}) is None


def test_detect_non_dict():
    assert detect_schema(["messages"]) is None


# --- generic -----------------------------------------------------------


def test_non_object_record_is_an_error():
    parsed = parse_record([1, 2])
    assert codes(parsed) == ["not-an-object"]
    assert parsed.has_error


def test_unknown_schema_is_an_error():
    parsed = parse_record({"foo": 1})
    assert codes(parsed) == ["unknown-schema"]
    assert parsed.schema is None


def test_forced_schema_reports_missing_fields():
    parsed = parse_record({"messages": []}, "prompt-completion")
    assert "missing-prompt" in codes(parsed)


def test_content_text_string():
    text, problem = content_text("hello")
    assert text == "hello"
    assert problem is None


def test_content_text_blocks():
    text, problem = content_text([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}])
    assert text == "a\nb"
    assert problem is None


def test_content_text_missing():
    text, problem = content_text(None)
    assert text is None
    assert problem.code == "missing-content"


def test_content_text_bad_type():
    text, problem = content_text(12)
    assert text is None
    assert problem.code == "bad-content"


# --- OpenAI messages ---------------------------------------------------


def test_openai_basic_parse():
    parsed = parse_record(
        {
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
            ]
        }
    )
    assert parsed.schema == "openai-messages"
    assert [turn.role for turn in parsed.turns] == ["system", "user", "assistant"]
    assert parsed.problems == []
    assert parsed.assistant_replies == 1


def test_openai_text_includes_system_and_turns():
    parsed = parse_record(
        {"messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]}
    )
    assert parsed.text == "u\na"


def test_openai_messages_not_list():
    parsed = parse_record({"messages": "nope"})
    assert "messages-not-list" in codes(parsed)


def test_openai_message_not_object():
    parsed = parse_record({"messages": ["hello"]})
    assert "message-not-object" in codes(parsed)


def test_openai_missing_role():
    parsed = parse_record({"messages": [{"content": "hi"}]})
    assert "missing-role" in codes(parsed)


def test_openai_bad_role_type():
    parsed = parse_record({"messages": [{"role": 3, "content": "hi"}]})
    assert "bad-role" in codes(parsed)


def test_openai_unknown_role():
    parsed = parse_record({"messages": [{"role": "wizard", "content": "hi"}]})
    assert "unknown-role" in codes(parsed)


def test_openai_missing_content():
    parsed = parse_record({"messages": [{"role": "user"}]})
    assert "missing-content" in codes(parsed)


def test_openai_bad_content_type():
    parsed = parse_record({"messages": [{"role": "user", "content": 42}]})
    assert "bad-content" in codes(parsed)


def test_openai_empty_messages():
    parsed = parse_record({"messages": []})
    assert "empty-messages" in codes(parsed)


def test_openai_empty_turn_is_error():
    parsed = parse_record(
        {"messages": [{"role": "user", "content": "  "}, {"role": "assistant", "content": "a"}]}
    )
    assert "empty-turn" in codes(parsed)
    assert "error" in levels(parsed)


def test_openai_role_alternation_warning():
    parsed = parse_record(
        {
            "messages": [
                {"role": "user", "content": "a"},
                {"role": "user", "content": "b"},
                {"role": "assistant", "content": "c"},
            ]
        }
    )
    assert "role-alternation" in codes(parsed)
    assert "warning" in levels(parsed)


def test_openai_system_after_turns_warning():
    parsed = parse_record(
        {
            "messages": [
                {"role": "user", "content": "a"},
                {"role": "system", "content": "late"},
                {"role": "assistant", "content": "b"},
            ]
        }
    )
    assert "system-not-first" in codes(parsed)


def test_openai_starts_with_assistant_warning():
    parsed = parse_record(
        {"messages": [{"role": "assistant", "content": "a"}, {"role": "user", "content": "b"}]}
    )
    assert "role-order" in codes(parsed)


def test_openai_no_assistant_warning():
    parsed = parse_record({"messages": [{"role": "user", "content": "a"}]})
    assert "no-assistant" in codes(parsed)


def test_openai_trailing_user_warning():
    parsed = parse_record(
        {
            "messages": [
                {"role": "user", "content": "a"},
                {"role": "assistant", "content": "b"},
                {"role": "user", "content": "c"},
            ]
        }
    )
    assert "trailing-user" in codes(parsed)


def test_openai_content_blocks_are_flattened():
    parsed = parse_record(
        {
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "hello"}]},
                {"role": "assistant", "content": "hi"},
            ]
        }
    )
    assert parsed.turns[0].text == "hello"
    assert not parsed.has_error


def test_openai_tool_role_allowed():
    parsed = parse_record(
        {
            "messages": [
                {"role": "user", "content": "weather?"},
                {"role": "assistant", "content": "checking"},
                {"role": "tool", "content": '{"temp": 3}'},
            ]
        }
    )
    assert "unknown-role" not in codes(parsed)


# --- Anthropic messages ------------------------------------------------


def test_anthropic_system_string():
    parsed = parse_record({"system": "be terse", "messages": [{"role": "user", "content": "hi"}]})
    assert parsed.schema == "anthropic-messages"
    assert parsed.system == "be terse"
    assert parsed.text.startswith("be terse\n")


def test_anthropic_system_blocks():
    parsed = parse_record(
        {
            "system": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}],
            "messages": [{"role": "user", "content": "hi"}],
        }
    )
    assert parsed.system == "a\nb"


def test_anthropic_system_in_messages_is_error():
    parsed = parse_record({"system": "s", "messages": [{"role": "system", "content": "x"}]})
    assert "system-in-messages" in codes(parsed)


def test_anthropic_tool_role_is_error():
    parsed = parse_record({"system": "s", "messages": [{"role": "tool", "content": "x"}]})
    assert "unknown-role" in codes(parsed)


def test_anthropic_bad_system_type():
    parsed = parse_record({"system": 12, "messages": [{"role": "user", "content": "x"}]})
    assert "bad-system" in codes(parsed)


def test_anthropic_alternation_allowed_roles_only():
    parsed = parse_record(
        {
            "system": "s",
            "messages": [
                {"role": "user", "content": "a"},
                {"role": "assistant", "content": "b"},
            ],
        }
    )
    assert parsed.problems == []


# --- prompt / completion ----------------------------------------------


def test_prompt_completion_basic():
    parsed = parse_record({"prompt": "Say hi", "completion": "Hi"})
    assert parsed.schema == "prompt-completion"
    assert [turn.role for turn in parsed.turns] == ["user", "assistant"]
    assert parsed.problems == []


def test_prompt_response_alias():
    parsed = parse_record({"prompt": "p", "response": "r"})
    assert parsed.turns[1].text == "r"


def test_prompt_missing():
    parsed = parse_record({"completion": "r"}, "prompt-completion")
    assert "missing-prompt" in codes(parsed)


def test_completion_missing():
    parsed = parse_record({"prompt": "p"}, "prompt-completion")
    assert "missing-completion" in codes(parsed)


def test_prompt_empty_is_error():
    parsed = parse_record({"prompt": " ", "completion": "r"})
    assert "empty-prompt" in codes(parsed)


def test_prompt_not_string():
    parsed = parse_record({"prompt": 3, "completion": "r"})
    assert "missing-prompt" in codes(parsed)


# --- instruction / output ---------------------------------------------


def test_instruction_output_basic():
    parsed = parse_record({"instruction": "Translate", "input": "cat", "output": "고양이"})
    assert parsed.turns[0].text == "Translate\n\ncat"
    assert parsed.problems == []


def test_instruction_output_without_input():
    parsed = parse_record({"instruction": "Say hi", "output": "hi"})
    assert parsed.turns[0].text == "Say hi"


def test_instruction_missing():
    parsed = parse_record({"output": "x"}, "instruction-output")
    assert "missing-instruction" in codes(parsed)


def test_output_missing():
    parsed = parse_record({"instruction": "x"}, "instruction-output")
    assert "missing-output" in codes(parsed)


def test_input_bad_type():
    parsed = parse_record({"instruction": "x", "input": 3, "output": "y"})
    assert "bad-input" in codes(parsed)


# --- ShareGPT ----------------------------------------------------------


def test_sharegpt_basic():
    parsed = parse_record(
        {
            "conversations": [
                {"from": "human", "value": "hi"},
                {"from": "gpt", "value": "hello"},
            ]
        }
    )
    assert [turn.role for turn in parsed.turns] == ["user", "assistant"]
    assert parsed.problems == []


def test_sharegpt_system_first_becomes_system():
    parsed = parse_record(
        {
            "conversations": [
                {"from": "system", "value": "be nice"},
                {"from": "human", "value": "hi"},
                {"from": "gpt", "value": "hello"},
            ]
        }
    )
    assert parsed.system == "be nice"
    assert [turn.role for turn in parsed.turns] == ["user", "assistant"]


def test_sharegpt_unknown_speaker():
    parsed = parse_record({"conversations": [{"from": "wizard", "value": "x"}]})
    assert "unknown-from" in codes(parsed)


def test_sharegpt_missing_value():
    parsed = parse_record({"conversations": [{"from": "human"}]})
    assert "missing-value" in codes(parsed)


def test_sharegpt_empty_list():
    parsed = parse_record({"conversations": []})
    assert "empty-conversations" in codes(parsed)


def test_sharegpt_not_list():
    parsed = parse_record({"conversations": {}})
    assert "conversations-not-list" in codes(parsed)


def test_sharegpt_non_object_item():
    parsed = parse_record({"conversations": ["hi"]})
    assert "conversation-not-object" in codes(parsed)


def test_sharegpt_missing_from():
    parsed = parse_record({"conversations": [{"value": "hi"}]})
    assert "missing-from" in codes(parsed)


def test_sharegpt_consecutive_human_warns():
    parsed = parse_record(
        {
            "conversations": [
                {"from": "human", "value": "a"},
                {"from": "human", "value": "b"},
                {"from": "gpt", "value": "c"},
            ]
        }
    )
    assert "role-alternation" in codes(parsed)


# --- merging -----------------------------------------------------------


def test_merge_consecutive_turns():
    turns = [Turn("user", "a"), Turn("user", "b"), Turn("assistant", "c")]
    merged = merge_consecutive_turns(turns)
    assert [turn.role for turn in merged] == ["user", "assistant"]
    assert merged[0].text == "a\n\nb"


def test_merge_keeps_separated_turns():
    turns = [Turn("user", "a"), Turn("assistant", "b"), Turn("user", "c")]
    assert len(merge_consecutive_turns(turns)) == 3


def test_merge_does_not_merge_tool_turns():
    turns = [Turn("tool", "a"), Turn("tool", "b")]
    assert len(merge_consecutive_turns(turns)) == 2


def test_parse_record_unknown_forced_schema_raises():
    with pytest.raises(ValueError):
        parse_record({"messages": []}, "made-up-schema")
