"""Thin wrappers around external providers. Keys are passed in, never hard-coded."""
import numpy as np
import voyageai
from openai import OpenAI


class Embedder:
    BATCH_SIZE = 64

    def __init__(self, api_key: str, model: str):
        self._client = voyageai.Client(api_key=api_key)
        self._model = model

    def embed(self, texts: list[str], input_type: str) -> np.ndarray:
        """input_type is 'document' for chunks and 'query' for questions."""
        vectors: list = []
        for i in range(0, len(texts), self.BATCH_SIZE):
            result = self._client.embed(texts[i : i + self.BATCH_SIZE], model=self._model, input_type=input_type)
            vectors.extend(result.embeddings)
        return np.asarray(vectors, dtype=np.float32)


class Reranker:
    def __init__(self, api_key: str, model: str):
        self._client = voyageai.Client(api_key=api_key)
        self._model = model

    def rerank(self, query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
        """Returns (index into documents, relevance score), best first."""
        result = self._client.rerank(query, documents, model=self._model, top_k=min(top_n, len(documents)))
        return [(r.index, float(r.relevance_score)) for r in result.results]


class LLMClient:
    """Groq exposes an OpenAI-compatible API, so the OpenAI SDK works with a different base_url."""

    def __init__(self, api_key: str, model: str, base_url: str = "https://api.groq.com/openai/v1"):
        self._client = OpenAI(api_key=api_key, base_url=base_url)
        self._model = model

    def complete(self, system: str, user: str, max_tokens: int = 600) -> tuple[str, int, int]:
        response = self._client.chat.completions.create(
            model=self._model,
            temperature=0,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        usage = response.usage
        return response.choices[0].message.content or "", usage.prompt_tokens, usage.completion_tokens
