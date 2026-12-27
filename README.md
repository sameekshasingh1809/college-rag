# College Document Q&A (RAG)

Ask questions about college documents (PDF, saved web pages, text) and see the passages behind each answer.

## How it works
1. `ingest.py` extracts text, splits it into 800-character chunks (150 overlap), embeds them with all-MiniLM-L6-v2 and stores them in a FAISS index.
2. `rag.py` retrieves the 5 closest chunks and asks Gemini to answer only from them, or to say "Not found in the documents."
3. `app.py` is the Streamlit page.

## Run it
    python -m venv venv
    venv\Scripts\activate        # Mac: source venv/bin/activate
    pip install -r requirements.txt
    # copy .env.example to .env and add your key; put files in docs/
    python ingest.py
    streamlit run app.py

## Limitations
- Scanned pages have no text and are skipped (no OCR).
- Tables (marks, credits, fee slabs) can lose their layout.
- Fixed-size chunks can cut a sentence or section in half.
- Similar documents (B.Tech and M.Tech syllabi) can be confused.
- Saved web pages include menu text, which adds noise.
- Grounding reduces hallucination but does not remove it; check the passages.

## Test results
| Question | Result |
|---|---|
| Minimum attendance for exams | Correct (75%) |
| Late fee on July 15 | Correct daily rate |
| Project report upload date | Correct |
| What is taught in Soft Computing | Mixed M.Tech and B.Tech; prompt changed to separate programmes (retest) |
| Hostel mess menu / cricket World Cup | Correctly refused |

**Live demo:** https://college-rag-npmc24iaoltplufmshjmxf.streamlit.app/
