"""Optional generation provider on the Anthropic **Messages API** (extra ``anthropic``).

Structured output uses a tool (``submit_answer``) whose ``input_schema`` is the answer schema.
Forced ``tool_choice`` is rejected by some current Claude models, so the default (auto) choice
is used: the prompt asks for the tool, and if the model answers in text instead, that text is
accepted only if it is strictly valid JSON for the same schema. Anything else is invalid output.
"""

import asyncio
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any

from pydantic import SecretStr

from rag_pipeline.domain import (
    ErrorCode,
    FinishReason,
    GenerationRequest,
    GenerationResponse,
    PipelineException,
    PipelineStage,
    TokenUsage,
)
from rag_pipeline.generation.prompt import SYSTEM_PROMPT, NonceFactory, build_user_message
from rag_pipeline.generation.resilience import RetryPolicy, call_with_retries
from rag_pipeline.generation.schema import (
    DECLINED_TEXT,
    OUTPUT_SCHEMA,
    invalid_output,
    parse_model_output,
    to_response,
)

if TYPE_CHECKING:
    from anthropic.types import Message

try:
    import anthropic
except ImportError:  # pragma: no cover - exercised by monkeypatching in tests
    anthropic = None  # type: ignore[assignment]

TOOL_NAME = "submit_answer"
_TOOL_HINT = f"\n\nSubmit your reply by calling the {TOOL_NAME} tool."


def anthropic_generation_available() -> bool:
    """Whether the optional ``anthropic`` SDK is installed."""
    return anthropic is not None


class AnthropicMessagesProvider:
    """Answer generation through ``client.messages.create`` with a structured tool result."""

    def __init__(
        self,
        *,
        api_key: SecretStr | str,
        model: str,
        base_url: str | None = None,
        policy: RetryPolicy | None = None,
        max_concurrency: int = 2,
        strict_tool: bool = True,
        client: "anthropic.AsyncAnthropic | None" = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        nonce_factory: NonceFactory | None = None,
    ) -> None:
        if anthropic is None:
            raise PipelineException.of(
                ErrorCode.DEPENDENCY_MISSING,
                PipelineStage.GENERATE,
                "Anthropic support requires the optional dependency: "
                "pip install 'rag-document-pipeline[anthropic]'",
            )
        if max_concurrency < 1 or not model:
            msg = "max_concurrency must be positive and model non-empty"
            raise ValueError(msg)
        self._model = model
        self._policy = policy or RetryPolicy()
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._strict = strict_tool
        self._sleep = sleep
        self._nonce = nonce_factory
        secret = api_key.get_secret_value() if isinstance(api_key, SecretStr) else api_key
        self._owns_client = client is None
        self._client = client or anthropic.AsyncAnthropic(
            api_key=secret,
            base_url=base_url,
            timeout=self._policy.request_timeout,
            max_retries=0,
        )

    def __repr__(self) -> str:
        return f"AnthropicMessagesProvider(model={self._model!r}, api_key=<redacted>)"

    @property
    def model_id(self) -> str:
        """Identifier recorded on responses."""
        return f"anthropic:{self._model}"

    async def aclose(self) -> None:
        """Close the HTTP client if this provider created it."""
        if self._owns_client:
            await self._client.close()

    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        """Answer from ``request.contexts`` only; no call is made without contexts."""
        if not request.contexts:
            return GenerationResponse(
                text=DECLINED_TEXT,
                model_id=self.model_id,
                simulated=False,
                finish_reason=FinishReason.NO_CONTEXT,
            )
        user = (
            build_user_message(request, nonce_factory=self._nonce)
            if self._nonce
            else build_user_message(request)
        )
        tool: dict[str, Any] = {
            "name": TOOL_NAME,
            "description": "Submit the final structured answer to the question.",
            "input_schema": OUTPUT_SCHEMA,
        }
        if self._strict:
            tool["strict"] = True

        async def call() -> "Message":
            async with self._semaphore:
                return await self._client.messages.create(
                    model=self._model,
                    max_tokens=request.max_output_tokens,
                    system=SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": user + _TOOL_HINT}],
                    tools=[tool],  # type: ignore[list-item]
                )

        message = await call_with_retries(
            call, sdk=anthropic, policy=self._policy, sleep=self._sleep
        )
        return self._interpret(message, request)

    def _interpret(self, message: "Message", request: GenerationRequest) -> GenerationResponse:
        try:
            stop = message.stop_reason
            if stop == "max_tokens":
                raise invalid_output("response truncated (max_tokens)")
            if stop == "refusal":
                raise invalid_output("the model refused to answer")
            usage = TokenUsage(
                input_tokens=int(message.usage.input_tokens),
                output_tokens=int(message.usage.output_tokens),
            )
            from anthropic.types import TextBlock, ToolUseBlock  # noqa: PLC0415 - SDK present

            blocks = list(message.content)
            tool_input = next(
                (b.input for b in blocks if isinstance(b, ToolUseBlock) and b.name == TOOL_NAME),
                None,
            )
            text = "".join(b.text for b in blocks if isinstance(b, TextBlock))
        except PipelineException:
            raise
        except (AttributeError, TypeError, ValueError):
            raise invalid_output("unexpected response shape") from None
        raw = tool_input if isinstance(tool_input, dict) else text
        if not raw:
            raise invalid_output("no structured answer")
        return to_response(
            parse_model_output(raw), request.contexts, model_id=self.model_id, usage=usage
        )
