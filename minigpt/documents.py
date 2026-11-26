"""Chat with your files: read PDFs and text files, split them into chunks, and find the chunks
that answer a question (retrieval-augmented generation, RAG).

Retrieval uses BM25, the classic search-engine ranking formula, so it needs no extra model
and runs instantly on CPU.
"""
from __future__ import annotations

import io
import math
import re
from collections import Counter

SUPPORTED_TYPES = ["pdf", "txt", "md", "csv", "py", "json", "html"]
CHUNK_WORDS = 180      # about 250 tokens per chunk
OVERLAP_WORDS = 40     # neighbouring chunks share some words, so answers aren't cut in half
TOP_K = 4              # chunks sent to the model per question
SNIPPET_CHARS = 300

_STOP_WORDS = set("""
a an and are as at be but by can do does for from has have how i if in is it its me my of on or
so that the their there these this to was we what when where which who why will with you your
""".split())


# ---------------------------------------------------------------- reading files
def load_pages(name: str, data: bytes) -> list[str]:
    """Text of a file, one string per page (text files count as a single page)."""
    if name.lower().endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        pages = [page.extract_text() or "" for page in reader.pages]
    else:
        pages = [data.decode("utf-8", errors="replace")]
    if not any(p.strip() for p in pages):
        raise ValueError(f"No text found in {name}. If it's a scanned PDF, it has images instead of text.")
    return pages


def make_chunks(pages: list[str], size: int = CHUNK_WORDS, overlap: int = OVERLAP_WORDS) -> list[dict]:
    """Split pages into overlapping chunks of about `size` words: [{"page": 1, "text": ...}, ...]."""
    step = max(size - overlap, 1)
    chunks = []
    for page_no, text in enumerate(pages, start=1):
        words = text.split()
        for start in range(0, len(words), step):
            piece = words[start:start + size]
            if start and len(piece) <= overlap:  # only repeats the end of the previous chunk
                break
            chunks.append({"page": page_no, "text": " ".join(piece)})
    return chunks


# ---------------------------------------------------------------- search (BM25)
def tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP_WORDS]


def search(chunks: list[dict], query: str, k: int = TOP_K, k1: float = 1.5, b: float = 0.75) -> list[dict]:
    """The k chunks that best match the query, best first.

    If nothing matches (e.g. "summarize this"), the first k chunks are returned, since the
    start of a document is usually the best overview.
    """
    if not chunks:
        return []
    docs = [tokenize(c["text"]) for c in chunks]
    avg_len = sum(map(len, docs)) / len(docs) or 1
    doc_freq = Counter(term for d in docs for term in set(d))
    terms = set(tokenize(query))

    def score(doc: list[str]) -> float:
        counts, total = Counter(doc), 0.0
        for term in terms:
            if term not in counts:
                continue
            idf = math.log(1 + (len(docs) - doc_freq[term] + 0.5) / (doc_freq[term] + 0.5))
            tf = counts[term]
            total += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(doc) / avg_len))
        return total

    scores = [score(d) for d in docs]
    if not any(scores):
        return chunks[:k]
    ranked = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
    return [chunks[i] for i in ranked[:k] if scores[i] > 0]


# ---------------------------------------------------------------- prompt
NOT_FOUND = "I couldn't find that in your files."


def context_prompt(hits: list[dict], question: str) -> str:
    """The question wrapped with numbered excerpts and rules.

    It replaces the user's last message (rather than going in the system prompt) because
    small models follow instructions much better when they sit right next to the question.
    """
    excerpts = "\n\n".join(
        f"[{i}] ({h['name']}, page {h['page']})\n{h['text']}" for i, h in enumerate(hits, start=1)
    )
    numbers = ", ".join(f"[{i}]" for i in range(1, len(hits) + 1))
    return (f"Excerpts from my files:\n\n{excerpts}\n\n"
            f"Answer my question using ONLY these excerpts, and cite them ({numbers}). "
            f"If the excerpts don't say, reply exactly: \"{NOT_FOUND}\" Never guess.\n\n"
            f"Question: {question}")


def with_context(messages: list[dict], hits: list[dict]) -> list[dict]:
    """Copy of the prompt messages with the last user message wrapped in the file excerpts."""
    if not hits or not messages or messages[-1]["role"] != "user":
        return messages
    last = {**messages[-1], "content": context_prompt(hits, messages[-1]["content"])}
    return messages[:-1] + [last]


def as_sources(hits: list[dict]) -> list[dict]:
    """Short versions of the hits, saved with the reply so the UI can show where answers came from."""
    out = []
    for h in hits:
        text = h["text"] if len(h["text"]) <= SNIPPET_CHARS else h["text"][:SNIPPET_CHARS].rsplit(" ", 1)[0] + "…"
        out.append({"name": h["name"], "page": h["page"], "text": text})
    return out
