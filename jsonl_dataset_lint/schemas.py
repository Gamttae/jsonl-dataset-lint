"""Schema detection and per-record validation for common LLM dataset layouts."""

from __future__ import annotations

from dataclasses import dataclass, field

SCHEMAS = (
    "openai-messages",
    "anthropic-messages",
    "prompt-completion",
    "instruction-output",
    "sharegpt",
)

MESSAGE_SCHEMAS = ("openai-messages", "anthropic-messages")

OPENAI_ROLES = {"system", "developer", "user", "assistant", "tool", "function"}
ANTHROPIC_ROLES = {"user", "assistant"}
SHAREGPT_ROLES = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "system": "system",
    "tool": "tool",
    "function": "tool",
    "observation": "tool",
}


@dataclass
class Turn:
    role: str
    text: str


@dataclass
class Problem:
    level: str
    code: str
    message: str
    field: str = ""


@dataclass
class ParsedRecord:
    schema: str | None
    system: str | None
    turns: list[Turn]
    problems: list[Problem] = field(default_factory=list)

    @property
    def text(self) -> str:
        parts = []
        if self.system:
            parts.append(self.system)
        parts.extend(turn.text for turn in self.turns)
        return "\n".join(part for part in parts if part)

    @property
    def has_error(self) -> bool:
        return any(problem.level == "error" for problem in self.problems)

    @property
    def assistant_replies(self) -> int:
        return sum(1 for turn in self.turns if turn.role == "assistant")


def detect_schema(obj: object) -> str | None:
    """Guess the record layout from its top-level keys."""
    if not isinstance(obj, dict):
        return None
    if "messages" in obj:
        return "anthropic-messages" if "system" in obj else "openai-messages"
    if "prompt" in obj and ("completion" in obj or "response" in obj):
        return "prompt-completion"
    if "instruction" in obj and "output" in obj:
        return "instruction-output"
    if "conversations" in obj:
        return "sharegpt"
    return None


def content_text(content: object) -> tuple[str | None, Problem | None]:
    """Flatten message content (string or text-block list) into plain text."""
    if content is None:
        return None, Problem(
            "error",
            "missing-content",
            'message has no "content" (null); every turn needs text',
        )
    if isinstance(content, str):
        return content, None
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "\n".join(parts), None
    return None, Problem(
        "error",
        "bad-content",
        f'"content" must be a string or a list of text blocks, got {type(content).__name__}',
    )


def _check_sequence(turns: list[Turn], is_anthropic: bool) -> list[Problem]:
    problems: list[Problem] = []
    if not turns:
        return problems

    for i, turn in enumerate(turns):
        if not turn.text.strip():
            problems.append(
                Problem(
                    "error",
                    "empty-turn",
                    f"{turn.role} content at turns[{i}] is empty; "
                    "shared training rows teach the model to answer nothing",
                    f"turns[{i}]",
                )
            )

    for i in range(1, len(turns)):
        prev, cur = turns[i - 1], turns[i]
        if prev.role in ("user", "assistant") and cur.role == prev.role:
            if not is_anthropic or cur.role in ("user", "assistant"):
                problems.append(
                    Problem(
                        "warning",
                        "role-alternation",
                        f"turns[{i - 1}] and turns[{i}] are both '{cur.role}'; "
                        "strict chat templates reject consecutive identical roles",
                        f"turns[{i}]",
                    )
                )
        if cur.role in ("system", "developer") and i > 0:
            problems.append(
                Problem(
                    "warning",
                    "system-not-first",
                    f"'{cur.role}' message at turns[{i}] appears after conversation turns",
                    f"turns[{i}]",
                )
            )

    first_non_system = next(
        (turn.role for turn in turns if turn.role not in ("system", "developer")), None
    )
    if first_non_system == "assistant":
        problems.append(
            Problem(
                "warning",
                "role-order",
                "conversation starts with an assistant turn; templates expect the user first",
                "turns[0]",
            )
        )

    if not any(turn.role == "assistant" for turn in turns):
        problems.append(
            Problem(
                "warning",
                "no-assistant",
                "record has no assistant turn; usable for eval prompts, "
                "not for supervised fine-tuning",
            )
        )
    elif turns[-1].role in ("user", "tool", "function"):
        problems.append(
            Problem(
                "warning",
                "trailing-user",
                "record ends on a user/tool turn without an assistant reply; "
                "expected for eval sets, truncated for SFT",
                f"turns[{len(turns) - 1}]",
            )
        )
    return problems


def _parse_messages(obj: dict, schema: str) -> ParsedRecord:
    is_anthropic = schema == "anthropic-messages"
    problems: list[Problem] = []
    turns: list[Turn] = []
    system: str | None = None

    if is_anthropic and "system" in obj:
        system, err = content_text(obj.get("system"))
        if err is not None:
            problems.append(Problem(err.level, "bad-system", err.message, "system"))
            system = None

    raw_messages = obj.get("messages")
    if not isinstance(raw_messages, list):
        problems.append(
            Problem(
                "error",
                "messages-not-list",
                f'"messages" must be a list of message objects, got {type(raw_messages).__name__}',
                "messages",
            )
        )
        return ParsedRecord(schema, system, turns, problems)

    if not raw_messages:
        problems.append(
            Problem("error", "empty-messages", '"messages" is an empty list', "messages")
        )

    allowed = ANTHROPIC_ROLES if is_anthropic else OPENAI_ROLES
    for i, message in enumerate(raw_messages):
        field_name = f"messages[{i}]"
        if not isinstance(message, dict):
            problems.append(
                Problem(
                    "error",
                    "message-not-object",
                    f"messages[{i}] is {type(message).__name__}, expected an object",
                    field_name,
                )
            )
            continue
        role = message.get("role")
        if role is None:
            problems.append(
                Problem("error", "missing-role", f'messages[{i}] has no "role"', field_name)
            )
            continue
        if not isinstance(role, str):
            problems.append(
                Problem(
                    "error",
                    "bad-role",
                    f'messages[{i}].role must be a string, got {type(role).__name__}',
                    field_name,
                )
            )
            continue
        if role not in allowed:
            if is_anthropic and role == "system":
                problems.append(
                    Problem(
                        "error",
                        "system-in-messages",
                        f"messages[{i}] uses role 'system'; "
                        'Anthropic expects a top-level "system" field',
                        field_name,
                    )
                )
            else:
                problems.append(
                    Problem(
                        "error",
                        "unknown-role",
                        f"messages[{i}] role '{role}' is not one of {sorted(allowed)}",
                        field_name,
                    )
                )
            continue
        text, err = content_text(message.get("content"))
        if err is not None:
            problems.append(
                Problem(err.level, err.code, f"messages[{i}]: {err.message}", field_name)
            )
            continue
        turns.append(Turn(role=role, text=text or ""))

    problems.extend(_check_sequence(turns, is_anthropic))
    return ParsedRecord(schema, system, turns, problems)


def _string_field(obj: dict, key: str, code: str, problems: list[Problem]) -> str | None:
    value = obj.get(key)
    if value is None:
        problems.append(Problem("error", code, f'missing "{key}" string field', key))
        return None
    if not isinstance(value, str):
        problems.append(
            Problem(
                "error",
                code,
                f'"{key}" must be a string, got {type(value).__name__}',
                key,
            )
        )
        return None
    if not value.strip():
        problems.append(
            Problem("error", f"empty-{key}", f'"{key}" is empty or whitespace-only', key)
        )
        return ""
    return value


def _parse_prompt_completion(obj: dict) -> ParsedRecord:
    problems: list[Problem] = []
    prompt = _string_field(obj, "prompt", "missing-prompt", problems)
    completion_key = "completion" if "completion" in obj else "response"
    completion = _string_field(obj, completion_key, "missing-completion", problems)
    turns: list[Turn] = []
    if prompt is not None:
        turns.append(Turn("user", prompt))
    if completion is not None:
        turns.append(Turn("assistant", completion))
    return ParsedRecord("prompt-completion", None, turns, problems)


def _parse_instruction_output(obj: dict) -> ParsedRecord:
    problems: list[Problem] = []
    instruction = _string_field(obj, "instruction", "missing-instruction", problems)
    output = _string_field(obj, "output", "missing-output", problems)
    extra = obj.get("input", "")
    if not isinstance(extra, str):
        problems.append(
            Problem(
                "error",
                "bad-input",
                f'"input" must be a string, got {type(extra).__name__}',
                "input",
            )
        )
        extra = ""
    turns: list[Turn] = []
    if instruction is not None:
        user_text = instruction
        if extra.strip():
            user_text = f"{instruction}\n\n{extra}" if instruction else extra
        turns.append(Turn("user", user_text))
    if output is not None:
        turns.append(Turn("assistant", output))
    return ParsedRecord("instruction-output", None, turns, problems)


def _parse_sharegpt(obj: dict) -> ParsedRecord:
    problems: list[Problem] = []
    turns: list[Turn] = []
    system: str | None = None
    raw = obj.get("conversations")
    if not isinstance(raw, list):
        problems.append(
            Problem(
                "error",
                "conversations-not-list",
                f'"conversations" must be a list, got {type(raw).__name__}',
                "conversations",
            )
        )
        return ParsedRecord("sharegpt", system, turns, problems)
    if not raw:
        problems.append(
            Problem(
                "error", "empty-conversations", '"conversations" is an empty list', "conversations"
            )
        )
    for i, item in enumerate(raw):
        field_name = f"conversations[{i}]"
        if not isinstance(item, dict):
            problems.append(
                Problem(
                    "error",
                    "conversation-not-object",
                    f"conversations[{i}] is {type(item).__name__}, expected an object",
                    field_name,
                )
            )
            continue
        speaker = item.get("from")
        value = item.get("value")
        if speaker is None:
            problems.append(
                Problem("error", "missing-from", f'conversations[{i}] has no "from"', field_name)
            )
            continue
        if not isinstance(speaker, str) or speaker not in SHAREGPT_ROLES:
            problems.append(
                Problem(
                    "error",
                    "unknown-from",
                    f"conversations[{i}].from '{speaker}' is not a known ShareGPT speaker",
                    field_name,
                )
            )
            continue
        if not isinstance(value, str):
            problems.append(
                Problem(
                    "error",
                    "missing-value",
                    f'conversations[{i}] has no string "value"',
                    field_name,
                )
            )
            continue
        role = SHAREGPT_ROLES[speaker]
        if role == "system" and not turns:
            system = value if system is None else system + "\n" + value
        else:
            turns.append(Turn(role, value))
    problems.extend(_check_sequence(turns, is_anthropic=False))
    return ParsedRecord("sharegpt", system, turns, problems)


def parse_record(obj: object, schema: str = "auto") -> ParsedRecord:
    """Detect (or force) a schema and validate one decoded JSON record."""
    if not isinstance(obj, dict):
        return ParsedRecord(
            None,
            None,
            [],
            [
                Problem(
                    "error",
                    "not-an-object",
                    f"record must be a JSON object, got {type(obj).__name__}",
                )
            ],
        )
    chosen = schema if schema != "auto" else detect_schema(obj)
    if chosen is None:
        return ParsedRecord(
            None,
            None,
            [],
            [
                Problem(
                    "error",
                    "unknown-schema",
                    "record matches none of: " + ", ".join(SCHEMAS),
                )
            ],
        )
    if chosen in ("openai-messages", "anthropic-messages"):
        return _parse_messages(obj, chosen)
    if chosen == "prompt-completion":
        return _parse_prompt_completion(obj)
    if chosen == "instruction-output":
        return _parse_instruction_output(obj)
    if chosen == "sharegpt":
        return _parse_sharegpt(obj)
    raise ValueError(f"unknown schema {chosen!r}")


def merge_consecutive_turns(turns: list[Turn]) -> list[Turn]:
    """Merge adjacent turns with the same role (Anthropic-style alternation repair)."""
    merged: list[Turn] = []
    for turn in turns:
        if (
            merged
            and merged[-1].role == turn.role
            and turn.role in ("user", "assistant")
        ):
            merged[-1] = Turn(turn.role, merged[-1].text + "\n\n" + turn.text)
        else:
            merged.append(Turn(turn.role, turn.text))
    return merged
