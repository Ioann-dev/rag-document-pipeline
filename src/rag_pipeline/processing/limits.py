"""Resource limits applied by parsers. Plain data so it has no dependency on settings."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ParserLimits:
    """Per-document safeguards. All parsers treat every input as untrusted.

    These limits are checked in-process and cooperatively. They reduce, but do
    not eliminate, the risk from hostile files; they are not a sandbox.
    """

    max_extracted_chars: int = 2_000_000
    max_pdf_pages: int = 500
    max_docx_entries: int = 1_000
    max_docx_uncompressed_bytes: int = 50 * 1024 * 1024
    max_compression_ratio: int = 100

    def __post_init__(self) -> None:
        for name in self.__slots__:
            if getattr(self, name) < 1:
                msg = f"{name} must be positive"
                raise ValueError(msg)
