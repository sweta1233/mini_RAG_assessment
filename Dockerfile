FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download the tokenizer so the first request does not wait on it.
RUN python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"

COPY app ./app

RUN useradd --create-home appuser
USER appuser

# Free hosts set PORT for you (Render uses 10000, Hugging Face Spaces expects 7860).
ENV PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
