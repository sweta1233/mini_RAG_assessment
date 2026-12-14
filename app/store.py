"""Pinecone serverless vector store.

Index: mini-rag-chunks by default, dense 1024-dimensional cosine vectors.
Records are scoped by a deterministic document id in metadata and use stable
point ids, so re-ingestion replaces rather than duplicates document chunks.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

API_VERSION = "2025-10"
CONTROL_PLANE = "https://api.pinecone.io"
NAMESPACE = "mini-rag"


@dataclass
class VectorHit:
    vector: list[float]
    payload: dict[str, Any]


class VectorStore:
    UPSERT_BATCH = 64

    def __init__(
        self,
        api_key: str,
        index: str,
        dim: int,
        cloud: str = "aws",
        region: str = "us-east-1",
    ):
        self.api_key = api_key
        self.index = index
        self.dim = dim
        self.host = self._ensure_index(cloud, region)

    def _request(self, url: str, method: str = "GET", body: dict | None = None) -> dict:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        request = urllib.request.Request(
            url,
            data=data,
            method=method,
            headers={
                "Api-Key": self.api_key,
                "Accept": "application/json",
                "Content-Type": "application/json",
                "X-Pinecone-Api-Version": API_VERSION,
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                raw = response.read()
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            # Do not include request headers or credentials in surfaced errors.
            raise RuntimeError(f"Pinecone request failed with HTTP {exc.code}.") from None
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError("Could not reach Pinecone. Check network access and index configuration.") from exc

    def _describe_index(self) -> dict | None:
        try:
            return self._request(f"{CONTROL_PLANE}/indexes/{self.index}")
        except RuntimeError as exc:
            if "HTTP 404" in str(exc):
                return None
            raise

    def _ensure_index(self, cloud: str, region: str) -> str:
        index = self._describe_index()
        if index is None:
            try:
                index = self._request(
                    f"{CONTROL_PLANE}/indexes",
                    method="POST",
                    body={
                        "name": self.index,
                        "vector_type": "dense",
                        "dimension": self.dim,
                        "metric": "cosine",
                        "spec": {"serverless": {"cloud": cloud, "region": region}},
                    },
                )
            except RuntimeError as exc:
                # Another app worker may have created it between describe and create.
                if "HTTP 409" not in str(exc):
                    raise
                index = self._describe_index()

        if not index:
            raise RuntimeError("Pinecone did not return the configured index.")
        if index.get("dimension") != self.dim:
            raise RuntimeError(
                f"Pinecone index '{self.index}' has dimension {index.get('dimension')}; expected {self.dim}."
            )

        deadline = time.monotonic() + 120
        while not (index.get("status") or {}).get("ready", False):
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Pinecone index '{self.index}' did not become ready in time.")
            time.sleep(2)
            index = self._describe_index()
            if not index:
                raise RuntimeError(f"Pinecone index '{self.index}' disappeared while starting.")
        host = index.get("host")
        if not host:
            raise RuntimeError(f"Pinecone index '{self.index}' is ready but has no host.")
        return "https://" + host.removeprefix("https://").rstrip("/")

    def upsert(self, points: list[tuple[str, list[float], dict]]) -> None:
        for start in range(0, len(points), self.UPSERT_BATCH):
            batch = points[start : start + self.UPSERT_BATCH]
            vectors = [
                {"id": point_id, "values": vector, "metadata": payload}
                for point_id, vector, payload in batch
            ]
            self._request(
                f"{self.host}/vectors/upsert",
                method="POST",
                body={"namespace": NAMESPACE, "vectors": vectors},
            )

    def search(self, vector: list[float], doc_id: str, limit: int) -> list[VectorHit]:
        result = self._request(
            f"{self.host}/query",
            method="POST",
            body={
                "namespace": NAMESPACE,
                "vector": vector,
                "topK": limit,
                "filter": {"doc_id": {"$eq": doc_id}},
                "includeValues": True,
                "includeMetadata": True,
            },
        )
        return [
            VectorHit(vector=match.get("values", []), payload=match.get("metadata", {}))
            for match in result.get("matches", [])
        ]
