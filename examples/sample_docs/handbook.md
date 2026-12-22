# Pipeline Handbook

This handbook is a synthetic example written for the repository. It describes a fictional
document pipeline so the ingestion demo has something to chew on.

## Ingestion

Documents are loaded from a single root directory. Hidden files and files whose names suggest
credentials are never read. Each file is checked against its extension and its signature.

## Chunking

A chunk is an exact slice of the normalised text. Paragraph-aware chunking keeps related
sentences together. Heading-aware chunking never crosses a section boundary.

## Citations

A citation records the source URI, the character span and, for PDFs, the page range.
