"""generation package: contract and offline adapter."""

from rag_pipeline.generation.extractive import ExtractiveGenerationProvider
from rag_pipeline.generation.interfaces import GenerationProvider

__all__ = ["ExtractiveGenerationProvider", "GenerationProvider"]
