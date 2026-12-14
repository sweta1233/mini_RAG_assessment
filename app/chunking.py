"""Section-aware token chunking.

Documents are split on Markdown headings first, so a chunk never straddles two
sections and always knows which heading it belongs to (used for citations).
Each section is then cut into windows of `chunk_tokens` tokens that overlap by
`overlap_tokens` tokens (default 1000 / 120 = 12%).
"""
import re
import logging
from dataclasses import dataclass

import tiktoken

HEADING_RE = re.compile(r"^#{1,6}\s+(.+?)\s*$")
_ENCODING = None


class _FallbackEncoding:
    """Offline lexical tokenizer used only when tiktoken's data file is unavailable."""
    _TOKEN_RE = re.compile(r"\s*\w+|\s*[^\w\s]", re.UNICODE)

    def __init__(self):
        self._parts: list[str] = []

    def encode(self, text: str) -> list[int]:
        self._parts = [match.group(0) for match in self._TOKEN_RE.finditer(text)]
        return list(range(len(self._parts)))

    def decode(self, tokens: list[int]) -> str:
        return "".join(self._parts[index] for index in tokens)


@dataclass(frozen=True)
class Chunk:
    index: int
    text: str
    token_count: int
    start_token: int
    end_token: int
    section: str


def _encoding():
    global _ENCODING
    if _ENCODING is None:
        try:
            _ENCODING = tiktoken.get_encoding("cl100k_base")
        except Exception:
            logging.getLogger(__name__).warning(
                "Tokenizer data is unavailable; using approximate lexical chunking until it can be downloaded."
            )
            _ENCODING = _FallbackEncoding()
    return _ENCODING


def _split_sections(text: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, str]] = []
    heading = ""
    buffer: list[str] = []
    for line in text.splitlines(keepends=True):
        match = HEADING_RE.match(line.strip())
        if match:
            body = "".join(buffer)
            if body.strip():
                sections.append((heading, body))
            heading = match.group(1)
            buffer = [line]
        else:
            buffer.append(line)
    body = "".join(buffer)
    if body.strip():
        sections.append((heading, body))
    return sections


def chunk_text(text: str, chunk_tokens: int = 1000, overlap_tokens: int = 120) -> list[Chunk]:
    if chunk_tokens <= 0 or not 0 <= overlap_tokens < chunk_tokens:
        raise ValueError("Invalid chunk settings")
    enc = _encoding()
    step = chunk_tokens - overlap_tokens
    chunks: list[Chunk] = []
    for heading, body in _split_sections(text):
        tokens = enc.encode(body)
        start = 0
        while start < len(tokens):
            end = min(start + chunk_tokens, len(tokens))
            piece = enc.decode(tokens[start:end]).strip()
            if piece:
                chunks.append(
                    Chunk(
                        index=len(chunks),
                        text=piece,
                        token_count=end - start,
                        start_token=start,
                        end_token=end,
                        section=heading,
                    )
                )
            if end >= len(tokens):
                break
            start += step
    return chunks
