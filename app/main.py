"""FastAPI entry point. Serves the API and the single-page frontend."""
import logging
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import load_settings
from .rag import RAGService

log = logging.getLogger("mini_rag")
logging.basicConfig(level=logging.INFO)

app = FastAPI(title="Mini RAG", version="1.0.0")
_service: RAGService | None = None


def service() -> RAGService:
    global _service
    if _service is None:
        try:
            _service = RAGService(load_settings())
        except Exception as exc:
            log.exception("Service initialisation failed")
            error = str(exc)
            if "Pinecone request failed with HTTP 401" in error:
                detail = (
                    "Pinecone rejected PINECONE_API_KEY (HTTP 401). Replace it with a valid key "
                    "in the local .env or hosting environment, then restart the app."
                )
            elif error.startswith("Could not reach Pinecone"):
                detail = (
                    "Pinecone is unreachable from this server. Allow outbound HTTPS to Pinecone, "
                    "then restart the app."
                )
            elif isinstance(exc, (RuntimeError, ValueError)):
                # These exceptions contain only configuration names or sanitized provider
                # status messages. They never include API-key values.
                detail = f"RAG service initialization failed: {error}"
            else:
                detail = (
                    "RAG service could not initialize. Check server logs for missing credentials, "
                    "Pinecone index permissions, or network errors."
                )
            raise HTTPException(
                status_code=503,
                detail=detail,
            )
    return _service


class QueryIn(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    doc_id: str = Field(min_length=8, max_length=64)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/api/documents")
async def upload_document(
    file: UploadFile | None = File(None),
    text: str | None = Form(None),
    title: str | None = Form(None),
) -> dict:
    svc = service()
    limit = svc.settings.max_upload_bytes
    if file is not None and file.filename:
        data = await file.read(limit + 1)
        name = file.filename
    elif text and text.strip():
        data = text.encode("utf-8")
        name = (title or "pasted-text").strip()[:80] + ".txt"
    else:
        raise HTTPException(status_code=400, detail="Upload a file or paste some text.")
    if len(data) > limit:
        raise HTTPException(status_code=413, detail=f"File too large. Limit is {limit // 1_000_000} MB.")
    try:
        return svc.ingest(name, data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception:
        log.exception("Ingestion failed")
        raise HTTPException(status_code=502, detail="Indexing failed upstream. Please try again shortly.")


@app.post("/api/query")
def query(body: QueryIn) -> dict:
    svc = service()
    try:
        result = svc.answer(body.question.strip(), body.doc_id)
    except Exception:
        log.exception("Query failed")
        raise HTTPException(status_code=502, detail="The answer service is unavailable. Please try again shortly.")
    return asdict(result)


STATIC_DIR = Path(__file__).resolve().parent / "static"
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
