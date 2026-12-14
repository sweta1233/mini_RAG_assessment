from app.chunking import chunk_text


def test_chunks_respect_max_size():
    text = " ".join(f"word{i}" for i in range(5000))
    chunks = chunk_text(text, chunk_tokens=1000, overlap_tokens=120)
    assert len(chunks) > 1
    assert all(c.token_count <= 1000 for c in chunks)


def test_overlap_is_about_twelve_percent():
    text = " ".join(f"word{i}" for i in range(5000))
    first, second = chunk_text(text, chunk_tokens=1000, overlap_tokens=120)[:2]
    assert first.end_token - second.start_token == 120


def test_chunks_carry_section_headings():
    text = "# Leave\n\n" + "annual leave rules. " * 50 + "\n\n# Travel\n\n" + "meal claims. " * 50
    sections = {c.section for c in chunk_text(text, chunk_tokens=1000, overlap_tokens=120)}
    assert sections == {"Leave", "Travel"}
