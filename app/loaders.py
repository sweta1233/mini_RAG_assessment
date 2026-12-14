"""Turn an uploaded file into plain text. Supported: .pdf, .txt, .md."""
import io


def extract_text(filename: str, data: bytes) -> str:
    name = filename.lower()
    if name.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
        # Each page becomes a heading so citations can say "Page 3".
        return "\n\n".join(f"## Page {i + 1}\n\n{text}" for i, text in enumerate(pages) if text)
    if name.endswith((".txt", ".md")):
        return data.decode("utf-8", errors="replace")
    raise ValueError("Unsupported file type. Upload a .pdf, .txt or .md file.")
