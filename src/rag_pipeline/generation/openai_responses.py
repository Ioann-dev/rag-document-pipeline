"""Optional generation provider on the OpenAI **Responses API** (extra ``openai``).

Structured output is requested with ``text.format = json_schema`` (strict). The SDK's own retries
are disabled; retry policy, deadlines, error mapping and usage reporting are explicit here.
Requests never persist server-side (``store=False``). The API key is held only by the SDK client;
errors and ``repr`` never contain it, request text or provider response bodies.
"""

import asyncio
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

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
    from openai.types.responses import Response

try:
    import openai
except ImportError:  # pragma: no cover - exercised by monkeypatching in tests
    openai = None  # type: ignore[assignment]


def openai_generation_available() -> bool:
    """Whether the optional ``openai`` SDK is installed."""
    return openai is not None


class OpenAIResponsesProvider:
    """Answer generation through ``client.responses.create`` with strict structured output."""

    def __init__(
        self,
        *,
        api_key: SecretStr | str,
        model: str,
        base_url: str | None = None,
        policy: RetryPolicy | None = None,
        max_concurrency: int = 2,
        client: "openai.AsyncOpenAI | None" = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        nonce_factory: NonceFactory | None = None,
    ) -> None:
        if openai is None:
            raise PipelineException.of(
                ErrorCode.DEPENDENCY_MISSING,
                PipelineStage.GENERATE,
                "OpenAI support requires the optional dependency: "
                "pip install 'rag-document-pipeline[openai]'",
            )
        if max_concurrency < 1 or not model:
            msg = "max_concurrency must be positive and model non-empty"
            raise ValueError(msg)
        self._model = model
        self._policy = policy or RetryPolicy()
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._sleep = sleep
        self._nonce = nonce_factory
        secret = api_key.get_secret_value() if isinstance(api_key, SecretStr) else api_key
        self._owns_client = client is None
        self._client = client or openai.AsyncOpenAI(
            api_key=secret,
            base_url=base_url,
            timeout=self._policy.request_timeout,
            max_retries=0,
        )

    def __repr__(self) -> str:
        return f"OpenAIResponsesProvider(model={self._model!r}, api_key=<redacted>)"

    @property
    def model_id(self) -> str:
        """Identifier recorded on responses."""
        return f"openai:{self._model}"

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

        async def call() -> "Response":
            async with self._semaphore:
                return await self._client.responses.create(
                    model=self._model,
                    instructions=SYSTEM_PROMPT,
                    input=user,
                    max_output_tokens=request.max_output_tokens,
                    store=False,
                    text={
                        "format": {
                            "type": "json_schema",
                            "name": "rag_answer",
                            "schema": OUTPUT_SCHEMA,
                            "strict": True,
                        }
                    },
                )

        response = await call_with_retries(call, sdk=openai, policy=self._policy, sleep=self._sleep)
        return self._interpret(response, request)

    def _interpret(self, response: "Response", request: GenerationRequest) -> GenerationResponse:
        try:
            status = response.status
            if status == "incomplete":
                reason = getattr(response.incomplete_details, "reason", None)
                raise invalid_output(f"response incomplete ({reason or 'unknown'})")
            if status not in (None, "completed"):
                raise PipelineException.of(
                    ErrorCode.PROVIDER_FAILURE,
                    PipelineStage.GENERATE,
                    f"the provider reported status {status!r}",
                )
            from openai.types.responses import (  # noqa: PLC0415 - SDK present (constructor)
                ResponseOutputMessage,
                ResponseOutputRefusal,
                ResponseOutputText,
            )

            parts = [
                part
                for item in response.output
                if isinstance(item, ResponseOutputMessage)
                for part in item.content
            ]
            if any(isinstance(part, ResponseOutputRefusal) for part in parts):
                raise invalid_output("the model refused to answer")
            text = "".join(p.text for p in parts if isinstance(p, ResponseOutputText))
            usage = (
                TokenUsage(
                    input_tokens=int(response.usage.input_tokens),
                    output_tokens=int(response.usage.output_tokens),
                )
                if response.usage is not None
                else None
            )
        except PipelineException:
            raise
        except (AttributeError, TypeError, ValueError):
            raise invalid_output("unexpected response shape") from None
        if not text:
            raise invalid_output("no output text")
        return to_response(
            parse_model_output(text), request.contexts, model_id=self.model_id, usage=usage
        )
