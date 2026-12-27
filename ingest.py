"""Step 1: read files in docs/, cut them into chunks, embed, save the index."""
import email, json, re
from html.parser import HTMLParser
from pathlib import Path
from pypdf import PdfReader

CHUNK_SIZE = 800   # characters per chunk
OVERLAP = 150      # characters shared by neighbouring chunks
MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class TextOnly(HTMLParser):
    """Keeps visible text; ignores <script> and <style>."""
    def __init__(self):
        super().__init__()
        self.parts, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.skip += 1

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip and data.strip():
            self.parts.append(data.strip())


def html_to_text(path):
    raw = path.read_bytes()
    # Pages saved by a browser are often MHTML (email format), so unwrap them.
    for part in email.message_from_bytes(raw).walk():
        if part.get_content_type() == "text/html":
            raw = part.get_payload(decode=True)
            break
    parser = TextOnly()
    parser.feed(raw.decode("utf-8", errors="ignore"))
    return " ".join(parser.parts)


def load_pages(folder="docs"):
    """Returns a list of (filename, page_number, text)."""
    pages = []
    for path in sorted(Path(folder).iterdir()):
        kind = path.suffix.lower()
        if kind == ".pdf":
            for number, page in enumerate(PdfReader(path).pages, start=1):
                pages.append((path.name, number, page.extract_text() or ""))
        elif kind in (".html", ".htm"):
            pages.append((path.name, 1, html_to_text(path)))
        elif kind == ".txt":
            pages.append((path.name, 1, path.read_text(encoding="utf-8", errors="ignore")))
    return pages


def make_chunks(pages):
    chunks = []
    for source, page, text in pages:
        text = " ".join(text.split())          # tidy up spaces and newlines
        text = re.sub(r"\b\d{10}\b", "", text)  # remove 10-digit phone numbers
        if not text:
            print(f"WARNING: no text in {source}, page {page}")
            continue
        start = 0
        while start < len(text):
            chunks.append({"source": source, "page": page,
                           "text": text[start:start + CHUNK_SIZE]})
            if start + CHUNK_SIZE >= len(text):
                break
            start += CHUNK_SIZE - OVERLAP
    return chunks


def main():
    import faiss
    from sentence_transformers import SentenceTransformer

    chunks = make_chunks(load_pages())
    if not chunks:
        raise SystemExit("No text found. Put your files in the docs folder.")
    print(f"{len(chunks)} chunks. Embedding (slow the first time)...")

    model = SentenceTransformer(MODEL)
    texts = [f'{c["source"]}: {c["text"]}' for c in chunks]
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)

    index = faiss.IndexFlatIP(vectors.shape[1])   # inner product = cosine here
    index.add(vectors)
    faiss.write_index(index, "index.faiss")
    Path("chunks.json").write_text(json.dumps(chunks), encoding="utf-8")
    print("Saved index.faiss and chunks.json")


if __name__ == "__main__":
    main()