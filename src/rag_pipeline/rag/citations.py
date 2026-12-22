"""Structural citation validation.

What this proves: every citation refers to a chunk that was **actually supplied as context for
this request**, and its identity, source, span, page and section are exactly those of that chunk;
inline ``[n]`` markers refer only to supplied sources and are all backed by a citation.

What it does NOT prove: that the cited text *entails* the answer. A model can cite a real,
supplied chunk for a claim that chunk does not support, or follow instructions hidden in a chunk
while citing it. Validation reduces fabrication; it does not eliminate hallucination or prompt
injection.
"""

import re
from collections.abc import Awaitable, Callable, Sequence

from rag_pipeline.domain import Citation, GenerationResponse, RetrievalResult

_MARKER = re.compile(r"\[(\d{1,3})\]")
ContentLookup = Callable[[str], Awaitable[str | None]]


def _squash(text: str) -> str:
    return " ".join(text.split())


class CitationValidator:
    """Validates a ``GenerationResponse`` against the contexts the model was given."""

    def __init__(
        self,
        *,
        require_citation: bool = True,
        require_inline_markers: bool = True,
        content_lookup: ContentLookup | None = None,
    ) -> None:
        self._require_citation = require_citation
        self._require_markers = require_inline_markers
        self._lookup = content_lookup

    async def validate(
        self, response: GenerationResponse, contexts: Sequence[RetrievalResult]
    ) -> list[str]:
        """Return a list of violations (empty means structurally valid)."""
        problems: list[str] = []
        if self._require_citation and not response.citations:
            problems.append("the answer has no citations")
        labels = {c.label for c in response.citations}
        markers = {int(m) for m in _MARKER.findall(response.text)}
        problems.extend(
            f"marker [{marker}] has no matching citation" for marker in sorted(markers - labels)
        )
        if self._require_markers and response.citations and not markers:
            problems.append("the answer text contains no inline [n] markers")
        for citation in response.citations:
            problems += await self._check(citation, contexts)
        return problems

    async def _check(self, citation: Citation, contexts: Sequence[RetrievalResult]) -> list[str]:
        tag = f"citation [{citation.label}]"
        if not 1 <= citation.label <= len(contexts):
            return [f"{tag} refers to a source that was not provided"]
        chunk = contexts[citation.label - 1].chunk
        problems: list[str] = []
        if citation.chunk_id != chunk.chunk_id:
            problems.append(f"{tag} has a chunk id that is not the supplied source's")
        if citation.document_id != chunk.document_id:
            problems.append(f"{tag} has a document id that does not match its source")
        if citation.source_uri != chunk.source_uri:
            problems.append(f"{tag} has a source URI that does not match its source")
        if (citation.start_char, citation.end_char) != (chunk.start_char, chunk.end_char):
            problems.append(f"{tag} has a span that is not the source chunk's canonical span")
        if (citation.page_start, citation.page_end) != (chunk.page_start, chunk.page_end):
            problems.append(f"{tag} has page numbers that do not match its source")
        if citation.section != chunk.section:
            problems.append(f"{tag} has a section that does not match its source")
        if citation.also_found_in != contexts[citation.label - 1].also_found_in:
            problems.append(f"{tag} has duplicate-source attribution that does not match")
        if _squash(citation.excerpt) not in _squash(chunk.text):
            problems.append(f"{tag} has an excerpt that does not occur in its source text")
        if self._lookup is not None:
            content = await self._lookup(chunk.document_id)
            if content is None:
                problems.append(f"{tag}: canonical document content is unavailable")
            elif content[chunk.start_char : chunk.end_char] != chunk.text:
                problems.append(f"{tag}: the span does not match canonical document content")
        return problems
