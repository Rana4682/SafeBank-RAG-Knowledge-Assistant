
# SafeBank RAG Knowledge Assistant

A retrieval-augmented Q&A assistant that answers customer questions **only** from a
provided bank FAQ/policy document — no outside knowledge, no made-up answers.

## Setup

```bash
pip install chromadb groq scikit-learn numpy
export GROQ_API_KEY=your_key_here   # free key at https://console.groq.com/keys
```

## Run

```bash
# Run the 10 test questions and generate test_log.json
python rag_pipeline.py

# Or chat interactively
python rag_pipeline.py --interactive
```

## How it works

1. **Chunking** (`chunk_text`) — splits `data/bank_faq.txt` into ~500-character
   passages on paragraph boundaries, with 100-character overlap so answers near a
   chunk edge aren't cut off.
2. **Embedding** (`TfidfEmbedder`) — TF-IDF vectors reduced to 128 dimensions via
   Truncated SVD (LSA). This is fully local — no external model download, no API
   cost, and no network dependency for the embedding step. (See "Design choices"
   below for why this was picked over an embeddings API.)
3. **Vector store** (`chromadb`) — chunks + embeddings are stored in a persistent
   local Chroma collection (`chroma_db/`).
4. **Retrieval** — on each query, the query is embedded with the same TF-IDF
   vectorizer and the top-3 most similar chunks are retrieved by cosine distance.
5. **Generation** (Groq, `llama-3.1-8b-instant`) — the retrieved chunks are placed
   in the system/user prompt as the *only* allowed context. The model is instructed
   to say "I don't have that information in my knowledge base" rather than guess.

## Files

- `data/bank_faq.txt` — the knowledge base (sample bank FAQ/policy doc)
- `rag_pipeline.py` — chunking, embedding, retrieval, generation
- `test_questions.json` — 10 test questions (8 in-scope, 2 deliberately out-of-scope
  to check the model doesn't hallucinate)
- `test_log.json` — generated after running `rag_pipeline.py`; question, retrieved
  chunks, and answer for each test case
- `DESIGN_NOTES.md` — design choices, trade-offs, and evaluation results
