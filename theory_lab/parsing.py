"""Strict parsing for structured model responses."""

from __future__ import annotations

import re
from typing import Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class SolverOutput(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    answer: int = Field(ge=1)


class ParsedResponse(TypedDict):
    answer: int | None
    thinking: str
    final: str
    parse_status: Literal["valid", "invalid_format", "incomplete_thinking"]


_TERMINAL_CHAT_TOKENS = re.compile(
    r"(?:<\|im_end\|>|<\|endoftext\|>)\s*$"
)


def split_thinking(response: str, enable_thinking: bool = True):
    """Return thinking text, final text and delimiter completion."""
    if not enable_thinking:
        return "", response.split("</think>")[-1], True
    thinking, separator, final = response.partition("</think>")
    return thinking, final, bool(separator)


def parse_response(
    response: str,
    enable_thinking: bool = True,
    *,
    version: str = "json_v2",
) -> ParsedResponse:
    """Apply the selected experiment's parser to the final answer."""
    thinking, final, completed = split_thinking(response, enable_thinking)
    answer = None
    if completed and version == "regex_v1":
        matches = re.findall(r"ANSWER:\s*([\d,]+)", final)
        if matches:
            try:
                answer = int(matches[-1].replace(",", ""))
            except ValueError:
                pass
    elif completed and version == "json_v2":
        final = _TERMINAL_CHAT_TOKENS.sub("", final.strip()).strip()
        try:
            answer = SolverOutput.model_validate_json(final).answer
        except ValidationError:
            pass

    status = "incomplete_thinking"
    if completed:
        status = "valid" if answer is not None else "invalid_format"
    return {"answer": answer, "thinking": thinking, "final": final, "parse_status": status}
