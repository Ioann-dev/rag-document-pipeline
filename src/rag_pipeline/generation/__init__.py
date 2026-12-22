"""generation package: contract, offline extractive provider, optional LLM providers."""

from rag_pipeline.generation.anthropic_messages import (
    AnthropicMessagesProvider,
    anthropic_generation_available,
)
from rag_pipeline.generation.extractive import ExtractiveGenerationProvider
from rag_pipeline.generation.interfaces import GenerationProvider
from rag_pipeline.generation.openai_responses import (
    OpenAIResponsesProvider,
    openai_generation_available,
)
from rag_pipeline.generation.prompt import SYSTEM_PROMPT, build_user_message
from rag_pipeline.generation.resilience import RetryPolicy

__all__ = [
    "SYSTEM_PROMPT",
    "AnthropicMessagesProvider",
    "ExtractiveGenerationProvider",
    "GenerationProvider",
    "OpenAIResponsesProvider",
    "RetryPolicy",
    "anthropic_generation_available",
    "build_user_message",
    "openai_generation_available",
]
