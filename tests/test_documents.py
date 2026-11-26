import pytest

from minigpt.documents import (NOT_FOUND, as_sources, context_prompt, load_pages, make_chunks, search,
                               tokenize, with_context)
from minigpt.formatting import format_source, to_markdown
from minigpt.storage import ChatStore


def make_pdf(pages: list[str]) -> bytes:
    """Build a tiny real PDF with one line of text per page."""
    objects = ["<< /Type /Catalog /Pages 2 0 R >>"]
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages)))
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>")
    objects.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for i, text in enumerate(pages):
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET"
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                       f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>")
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    out, offsets = "%PDF-1.4\n", []
    for n, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{n} 0 obj\n{body}\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
    return out.encode("latin-1")


# ---------- reading files ----------
def test_pdf_pages_are_read():
    pages = load_pages("notes.pdf", make_pdf(["Photosynthesis makes sugar.", "Mitochondria make energy."]))
    assert len(pages) == 2
    assert "Photosynthesis" in pages[0] and "Mitochondria" in pages[1]


def test_text_file_is_one_page():
    assert load_pages("notes.md", "# Title\nhello".encode()) == ["# Title\nhello"]


def test_empty_file_is_rejected():
    with pytest.raises(ValueError, match="No text found"):
        load_pages("blank.txt", b"   \n ")


# ---------- chunking ----------
def test_chunks_overlap_and_keep_page_numbers():
    words = [f"w{i}" for i in range(250)]
    chunks = make_chunks([" ".join(words), "second page"], size=100, overlap=20)
    assert [c["page"] for c in chunks] == [1, 1, 1, 2]
    first, second = chunks[0]["text"].split(), chunks[1]["text"].split()
    assert len(first) == 100
    assert first[-20:] == second[:20]           # overlap
    assert chunks[-2]["text"].split()[-1] == "w249"  # nothing lost at the end


def test_no_tiny_leftover_chunk():
    chunks = make_chunks([" ".join(["x"] * 110)], size=100, overlap=20)
    assert len(chunks) == 2  # 0-99 and 80-109, not a third chunk of only repeated words


# ---------- search ----------
CHUNKS = [
    {"name": "bio.pdf", "page": 1, "text": "Photosynthesis turns sunlight, water and carbon dioxide into sugar."},
    {"name": "bio.pdf", "page": 2, "text": "Mitochondria are the powerhouse of the cell and produce energy."},
    {"name": "bio.pdf", "page": 3, "text": "DNA stores genetic information in a double helix."},
]


def test_search_ranks_the_relevant_chunk_first():
    assert search(CHUNKS, "What do mitochondria do?", k=2)[0]["page"] == 2
    assert search(CHUNKS, "how does photosynthesis use sunlight")[0]["page"] == 1


def test_search_returns_only_matching_chunks():
    assert [h["page"] for h in search(CHUNKS, "double helix", k=3)] == [3]


def test_search_falls_back_to_the_start_when_nothing_matches():
    assert [h["page"] for h in search(CHUNKS, "summarize this", k=2)] == [1, 2]
    assert search([], "anything") == []


def test_tokenize_drops_stop_words_and_punctuation():
    assert tokenize("What is the Cell's ENERGY?") == ["cell", "s", "energy"]


# ---------- prompt & sources ----------
def test_context_prompt_numbers_excerpts():
    prompt = context_prompt(CHUNKS[:2], "What makes energy?")
    assert "[1] (bio.pdf, page 1)\nPhotosynthesis" in prompt
    assert "[2] (bio.pdf, page 2)" in prompt
    assert "cite them ([1], [2])" in prompt and NOT_FOUND in prompt
    assert prompt.endswith("Question: What makes energy?")


def test_with_context_wraps_only_the_last_user_message():
    messages = [{"role": "system", "content": "Be nice."}, {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"}, {"role": "user", "content": "What is DNA?"}]
    out = with_context(messages, CHUNKS[2:])
    assert out[:3] == messages[:3]
    assert out[-1]["content"].startswith("Excerpts from my files") and "double helix" in out[-1]["content"]
    assert messages[-1]["content"] == "What is DNA?"  # original (saved) message isn't changed
    assert with_context(messages, []) is messages


def test_sources_are_shortened():
    long = {"name": "a.txt", "page": 1, "text": "word " * 200}
    (src,) = as_sources([long])
    assert len(src["text"]) <= 301 and src["text"].endswith("…")


def test_source_labels_and_export():
    assert format_source(1, {"name": "bio.pdf", "page": 2}) == "[1] bio.pdf, page 2"
    assert format_source(2, {"name": "notes.txt", "page": 1}) == "[2] notes.txt"
    md = to_markdown("Bio", [{"role": "assistant", "content": "Energy [1].", "model": "m",
                              "stats": {"tokens": 1, "seconds": 1, "sources": [CHUNKS[1]]}}])
    assert "*Sources: [1] bio.pdf, page 2*" in md


# ---------- storage ----------
@pytest.fixture
def store(tmp_path):
    return ChatStore(tmp_path / "test.db")


def test_documents_are_stored_per_chat(store):
    chat, other = store.create_chat("a"), store.create_chat("b")
    store.add_document(chat, "bio.pdf", 3, [{"page": c["page"], "text": c["text"]} for c in CHUNKS])
    store.add_document(other, "x.txt", 1, [{"page": 1, "text": "other chat"}])

    assert store.list_documents(chat) == [{"id": 1, "name": "bio.pdf", "pages": 3, "chunks": 3}]
    assert store.get_chunks(chat) == CHUNKS
    assert [c["text"] for c in store.get_chunks(other)] == ["other chat"]


def test_removing_a_document_or_chat_removes_its_chunks(store):
    chat = store.create_chat("a")
    doc = store.add_document(chat, "bio.pdf", 1, [{"page": 1, "text": "hi"}])
    store.delete_document(doc)
    assert store.list_documents(chat) == [] and store.get_chunks(chat) == []

    store.add_document(chat, "bio.pdf", 1, [{"page": 1, "text": "hi"}])
    store.delete_chat(chat)
    with store._db() as conn:
        assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0
