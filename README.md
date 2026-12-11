# Policy and Contract Q&A (citation-grounded RAG)

Upload a PDF -> chunk (~500 tokens, overlap) -> local embeddings (MiniLM) -> retrieve top passages ->
answer only from them, with page number and quoted source. Says "Not found in document" otherwise.

## Setup
    python -m venv .venv
    .venv\Scripts\activate        # Windows  (Mac/Linux: source .venv/bin/activate)
    pip install -r requirements.txt

## LLM (pick one)
- Free/local: install Ollama, then `ollama pull llama3.2`
- Claude API: set env var `ANTHROPIC_API_KEY`

## Run
    streamlit run app.py
    python evaluate.py docs/your.pdf

## Docs used
Put 2-3 public PDFs in `docs/` (e.g. Apache 2.0 license, a public privacy policy, a sample handbook).

## Results
Hallucination rate: X/5 unanswerable questions answered (fill in after running evaluate.py).
