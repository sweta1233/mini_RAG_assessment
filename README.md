# Mini RAG

A small retrieval-augmented generation app. Upload a PDF, TXT or Markdown file, or paste text. Ask a question. The answer is generated only from the retrieved passages, carries inline citations such as `[1]` and `[2]`, and links each citation to its source passage. If the document does not contain the answer, the app says so instead of guessing.

- **Live URL:** Not deployed yet. The container is ready for Render or Hugging Face Spaces.
- **GitHub repo:** Not published yet. This workspace is not connected to a GitHub repository.
- **Resume:** Add your public resume URL before submission.

## Architecture

```
            ┌──────────────┐  upload / paste   ┌────────────────────────────────┐
  Browser ─▶│ index.html   │──────────────────▶│ FastAPI  (/api/documents)      │
            │ (static)     │                   │   extract → chunk → embed      │
            │              │◀──── answer ──────│                                │
            └──────────────┘                   │ FastAPI  (/api/query)          │
                    │ question                 │   embed q → top-20 (Pinecone)  │
                    └─────────────────────────▶│   → MMR (10) → rerank (5)      │
                                               │   → grounded LLM answer        │
                                               └──────┬─────────────┬───────────┘
                                                      │             │
                                          ┌───────────▼───┐   ┌─────▼─────────────┐
                                          │ Pinecone      │   │ Voyage (embed,    │
                                          │ vectors +     │   │ rerank) · Groq    │
                                          │ payloads      │   │ (LLM, OpenAI API) │
                                          └───────────────┘   └───────────────────┘
```

## Pipeline

| Stage | Choice | Why |
|---|---|---|
| Extraction | `pypdf` for PDFs (one heading per page), UTF-8 for TXT/MD | Page headings give citations a page number |
| Chunking | Section-aware, 1,000 tokens (tiktoken `cl100k_base`), 120-token overlap (12%) | Within the 800 to 1,200 token range. Splitting on headings keeps each chunk inside one section and gives every chunk a section label. If tokenizer data cannot be downloaded in a local offline environment, a lexical approximation keeps ingestion available; Docker preloads the exact tokenizer |
| Embeddings | Voyage `voyage-3`, 1,024 dims, `input_type` set to `document` for chunks and `query` for questions | Accepts up to 32k tokens per input. Models with a 512-token limit would silently truncate 1,000-token chunks |
| Vector store | Pinecone serverless, index `mini-rag-chunks`, cosine distance, metadata filter on `doc_id` | Managed index; metadata filtering scopes retrieval to one document |
| Retrieval | Top-20 by cosine similarity, then MMR (λ = 0.7) down to 10 | MMR removes near-duplicate chunks from overlapping windows, so the reranker sees diverse candidates |
| Reranking | Voyage `rerank-2` over the 10 MMR survivors, keep top 5 | Cross-encoder scoring is more precise than vector distance alone |
| Refusal gate | Refuse if the top rerank score is below `MIN_RERANK_SCORE` (0.2 by default) or the model replies `NO_ANSWER` | Avoids answers from weak context. Tune the threshold using the eval set |
| Generation | Groq `openai/gpt-oss-120b`, temperature 0, sources in `<source>` tags | Grounded output. Source tags separate untrusted document text from instructions |
| Citations | Parsed from the answer. Cited sources are highlighted; uncited answers are flagged | Lets the user check each claim against the passage it came from |

### Index configuration

- **Index:** `mini-rag-chunks` (configurable via `PINECONE_INDEX`)
- **Dimensions:** 1024, cosine distance
- **Namespace:** `mini-rag`
- **Metadata:** `doc_id`, `source` (uploaded filename/title), `section`, `position`, `text`
- **Upsert strategy:** point id = `uuid5(doc_id:chunk_index)`, and `doc_id` = first 32 hex characters of the SHA-256 of the extracted text. Re-uploading the same document overwrites its points rather than duplicating them.
- **Isolation:** every query applies a metadata filter on `doc_id` within the namespace.

## Run locally

Requires Python 3.11+, a Voyage API key, a Groq API key and a Pinecone API key with permission to create and query a serverless index. On first startup, the app creates the configured index if it does not exist (AWS `us-east-1` by default).

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                # only when .env does not already exist
uvicorn app.main:app --reload
```

Open http://localhost:8000. Keep the existing `.env` when it contains credentials; the template has blank secret fields.

## Configuration

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `VOYAGE_API_KEY` | yes | | Embeddings and reranking |
| `GROQ_API_KEY` | yes | | LLM answers |
| `GROQ_MODEL` | no | `openai/gpt-oss-120b` | Groq chat model |
| `PINECONE_API_KEY` | yes | | Pinecone control and data plane |
| `PINECONE_INDEX` | no | `mini-rag-chunks` | Dense vector index name |
| `PINECONE_CLOUD`, `PINECONE_REGION` | no | `aws`, `us-east-1` | Serverless index location when created automatically |
| `MIN_RERANK_SCORE` | no | `0.2` | Refusal threshold |
| `LLM_PRICE_IN_PER_M`, `LLM_PRICE_OUT_PER_M` | no | `0.33`, `0.71` | USD per million tokens, used for the LLM cost estimate |

Other tuning knobs (`CHUNK_TOKENS`, `RETRIEVE_K`, `MMR_K`, `RERANK_TOP_N`, `MAX_UPLOAD_BYTES`, `MAX_CHUNKS`) are in `.env.example`.

## Tests and evaluation

```bash
pytest                          # chunking and MMR unit tests
python -m eval.run_eval         # gold-set evaluation, writes eval/results.md
```

The gold set (`eval/gold.json`) has 5 answerable question and answer pairs, plus 2 unanswerable questions that test the refusal path. The corpus is `eval/sample_corpus.md`, a fictional handbook.

### Results

Not run yet. The evaluation runner needs the configured Voyage, Groq, and Pinecone
services, and it writes the measured results to `eval/results.md`. Run
`python -m eval.run_eval` after setting `.env`; replace this note with the
result table and its metrics before submission. No evaluation scores are
reported here until that run succeeds.

## Deploy

The app is a single Docker container that serves both the API and the frontend. Set the environment variables from `.env.example` in the host's dashboard. Never commit `.env`.

- **Render (free web service):** New → Web Service → connect the GitHub repo → Runtime: Docker → add the environment variables. Health check path: `/health`.
- **Hugging Face Spaces:** create a Space with SDK "Docker", push the repo, and set `PORT=7860` as a Space variable.

Free tiers sleep after inactivity, so the first request after a pause can take 30 to 60 seconds.

## Security notes

- All keys are read from environment variables on the server. The browser never sees them.
- Uploads are limited to 2 MB and 300 chunks. Files are checked by extension and must contain extractable text.
- Document text is wrapped in `<source>` tags and the system prompt tells the model to ignore instructions inside them.

## Remarks

**What works:** upload and paste ingestion, section-aware chunking with overlap, per-document vector search, MMR diversity, reranking, a refusal gate, inline citations linked to passages, timing and token/cost display, and a deployable container.

**Trade-offs made deliberately**

- **Section-aware chunking** means a short section produces a short chunk. I chose that over merging sections, because a merged chunk can cite the wrong heading.
- **Refusal threshold** is a single fixed number. A better version would calibrate it per corpus using the eval set.
- **Eval set is small.** Five questions on one short handbook is enough to catch regressions and not enough to claim general accuracy. Precision is capped at 1/k with one relevant passage per question, so recall matters more here.
- **Cost estimate covers the LLM only.** Voyage and Pinecone costs are not included. The default GPT-OSS 120B rate is the currently documented uncached rate and may change; update the environment overrides when provider pricing changes.
- **No authentication or rate limiting.** Anyone with the URL can upload and query. For a public demo, the next step is per-IP rate limits and a daily spend cap on the LLM key.

**What I would do next**

1. Add a hybrid lexical retriever (BM25) and fuse it with vector results using reciprocal rank fusion. This helps with exact terms such as IDs and product codes.
2. Measure faithfulness (is every claim supported by a cited passage?) with an LLM judge or RAGAS, not only keyword matching.
3. Use a larger, multi-document eval set and report recall@k for several values of k.
4. Add streaming answers over server-sent events to improve time-to-first-token.
5. Move document storage out of the chunk payload into object storage if file sizes grow.
