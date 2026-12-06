from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest


def write_lines(path: Path, lines: list[str], gz: bool = False) -> Path:
    payload = "\n".join(lines)
    if lines:
        payload += "\n"
    if gz:
        with gzip.open(path, "wt", encoding="utf-8") as fh:
            fh.write(payload)
    else:
        path.write_text(payload, encoding="utf-8")
    return path


def write_jsonl(path: Path, records: list, gz: bool = False) -> Path:
    return write_lines(
        path, [json.dumps(record, ensure_ascii=False) for record in records], gz=gz
    )


def chat(*turns, system: str | None = None) -> dict:
    messages = []
    if system is not None:
        messages.append({"role": "system", "content": system})
    for role, text in turns:
        messages.append({"role": role, "content": text})
    return {"messages": messages}


@pytest.fixture
def sample_chat() -> dict:
    return chat(("user", "hello"), ("assistant", "hi there"))
