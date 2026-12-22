"""Mocked HTTP for the REAL OpenAI and Anthropic SDKs. Nothing leaves the process."""

import json
from collections.abc import Callable

import anthropic

from tests.openai_mock import AnyValue, HttpRequest, HttpResponse, http_module
from tests.openai_mock import make_client as make_openai_client
from tests.openai_mock import response as openai_response

__all__ = [
    "Handler",
    "an_body",
    "an_response",
    "make_anthropic_client",
    "make_openai_client",
    "oa_body",
    "openai_response",
]

Handler = Callable[[HttpRequest], HttpResponse]


def oa_body(
    payload: object | None = None,
    *,
    text: str | None = None,
    status: str = "completed",
    usage: tuple[int, int] | None = (10, 5),
    refusal: str | None = None,
    incomplete: str | None = None,
) -> dict[str, AnyValue]:
    """A /responses body. ``payload`` is JSON-encoded as the model's output text."""
    content: list[dict[str, AnyValue]] = []
    if refusal is not None:
        content.append({"type": "refusal", "refusal": refusal})
    elif text is not None or payload is not None:
        content.append(
            {
                "type": "output_text",
                "text": text if text is not None else json.dumps(payload),
                "annotations": [],
            }
        )
    body: dict[str, AnyValue] = {
        "id": "resp_1",
        "object": "response",
        "created_at": 0,
        "status": status,
        "model": "test-model",
        "output": [
            {
                "type": "message",
                "id": "msg_1",
                "status": "completed",
                "role": "assistant",
                "content": content,
            }
        ],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
    }
    if usage is not None:
        body["usage"] = {
            "input_tokens": usage[0],
            "output_tokens": usage[1],
            "total_tokens": usage[0] + usage[1],
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        }
    if incomplete is not None:
        body["incomplete_details"] = {"reason": incomplete}
    return body


def an_body(
    tool_input: object | None = None,
    *,
    text: str | None = None,
    stop: str = "tool_use",
    usage: tuple[int, int] = (10, 5),
    tool_name: str = "submit_answer",
) -> dict[str, AnyValue]:
    """A /v1/messages body with either a tool_use block or a text block."""
    content: list[dict[str, AnyValue]] = []
    if tool_input is not None:
        content.append({"type": "tool_use", "id": "tu_1", "name": tool_name, "input": tool_input})
    if text is not None:
        content.append({"type": "text", "text": text})
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "test-model",
        "content": content,
        "stop_reason": stop,
        "stop_sequence": None,
        "usage": {"input_tokens": usage[0], "output_tokens": usage[1]},
    }


def an_response(status: int, body: object, headers: dict[str, str] | None = None) -> HttpResponse:
    """An Anthropic-side HTTP response."""
    return http_module.Response(status, json=body, headers=headers or {})


def make_anthropic_client(
    handler: Handler, *, api_key: str = "sk-ant-test"
) -> anthropic.AsyncAnthropic:
    """A real ``AsyncAnthropic`` whose transport is ``handler`` and whose own retries are off."""
    return anthropic.AsyncAnthropic(
        api_key=api_key,
        base_url="https://api.invalid",
        http_client=http_module.AsyncClient(transport=http_module.MockTransport(handler)),
        max_retries=0,
    )
