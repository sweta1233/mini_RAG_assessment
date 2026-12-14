"""Runtime configuration. All secrets come from environment variables, never from code."""
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)


def _required(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def _float(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


@dataclass(frozen=True)
class Settings:
    voyage_api_key: str
    groq_api_key: str
    pinecone_api_key: str
    pinecone_index: str
    pinecone_cloud: str
    pinecone_region: str
    embed_model: str
    embed_dim: int
    rerank_model: str
    llm_model: str
    chunk_tokens: int
    chunk_overlap_tokens: int
    retrieve_k: int
    mmr_k: int
    rerank_top_n: int
    min_rerank_score: float
    max_upload_bytes: int
    max_chunks: int
    price_in_per_m: float
    price_out_per_m: float


def load_settings() -> Settings:
    return Settings(
        voyage_api_key=_required("VOYAGE_API_KEY"),
        groq_api_key=_required("GROQ_API_KEY"),
        pinecone_api_key=_required("PINECONE_API_KEY"),
        pinecone_index=os.getenv("PINECONE_INDEX", "mini-rag-chunks"),
        pinecone_cloud=os.getenv("PINECONE_CLOUD", "aws"),
        pinecone_region=os.getenv("PINECONE_REGION", "us-east-1"),
        embed_model=os.getenv("EMBED_MODEL", "voyage-3"),
        embed_dim=_int("EMBED_DIM", 1024),
        rerank_model=os.getenv("RERANK_MODEL", "rerank-2"),
        llm_model=os.getenv("GROQ_MODEL", os.getenv("LLM_MODEL", "openai/gpt-oss-120b")),
        chunk_tokens=_int("CHUNK_TOKENS", 1000),
        chunk_overlap_tokens=_int("CHUNK_OVERLAP_TOKENS", 120),
        retrieve_k=_int("RETRIEVE_K", 20),
        mmr_k=_int("MMR_K", 10),
        rerank_top_n=_int("RERANK_TOP_N", 5),
        min_rerank_score=_float("MIN_RERANK_SCORE", 0.2),
        max_upload_bytes=_int("MAX_UPLOAD_BYTES", 2_000_000),
        max_chunks=_int("MAX_CHUNKS", 300),
        price_in_per_m=_float("LLM_PRICE_IN_PER_M", 0.33),
        price_out_per_m=_float("LLM_PRICE_OUT_PER_M", 0.71),
    )
