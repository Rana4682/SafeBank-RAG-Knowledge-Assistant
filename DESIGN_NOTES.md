
# Design Notes — SafeBank RAG Knowledge Assistant

## Problem

Build a Q&A assistant over a small bank FAQ/policy document set that answers
strictly from retrieved context, minimizing hallucination — continuing the
bank customer-service theme from Week 3.

## Architecture decisions

**Chunking strategy**: Paragraph-aware sliding window (~500 chars, 100-char
overlap) rather than fixed-size character chunking. The FAQ doc is structured
as Q&A pairs, so paragraph boundaries keep most Q&A pairs intact in a single
chunk, which improves retrieval precision.

**Embeddings — TF-IDF + SVD instead of a neural embedding API**: The initial
plan was to use a sentence-transformer model via Chroma's default embedding
function. In practice this requires downloading a ~90MB ONNX model at runtime,
which is a network dependency and a failure point (it failed in a sandboxed/
restricted-network environment during testing). Since the corpus is small
(18 chunks) and domain-specific (banking terminology), a classical TF-IDF +
Truncated SVD (LSA) embedding performs well, requires no external download,
and has zero marginal API cost. Trade-off: TF-IDF is a bag-of-words method,
so it's weaker on paraphrased/synonym-heavy queries than a neural embedding
model — worth swapping to `text-embedding-3-small` or a local
sentence-transformer if the corpus grows or query phrasing gets less literal.

**LLM — Groq (`llama-3.1-8b-instant`)**: chosen for low latency and free-tier
availability, good fit for a Q&A assistant that needs to feel responsive.
`temperature=0` to keep answers deterministic and reduce creative drift.

**Hallucination control**: The system prompt explicitly restricts the model to
the provided context and gives it an explicit fallback phrase
("I don't have that information in my knowledge base.") to use instead of
guessing. Two of the 10 test questions were deliberately chosen to be
*out-of-scope* (e.g., asking about a wire routing number or crypto accounts
that don't appear anywhere in the document) specifically to check this
behavior.

## Evaluation

Run `python rag_pipeline.py` to regenerate `test_log.json` with live answers.
For each of the 10 test questions, log:

- Whether the retrieved chunks actually contained the needed information
  (retrieval accuracy)
- Whether the generated answer was correct and grounded in that context
  (answer accuracy)
- Whether the 2 out-of-scope questions triggered the "I don't know" fallback
  instead of a hallucinated answer (hallucination rate)

Fill in observed results here after running against your Groq API key:

| #  | Question                           | Retrieval correct? | Answer correct? | Hallucinated? |
| -- | ---------------------------------- | ------------------ | --------------- | ------------- |
| 1  | Account opening docs               |                    |                 |               |
| 2  | Debit card delivery time           |                    |                 |               |
| 3  | Daily transaction limit            |                    |                 |               |
| 4  | Personal loan salary requirement   |                    |                 |               |
| 5  | Minimum balance fee                |                    |                 |               |
| 6  | Disputing a transaction            |                    |                 |               |
| 7  | Early account closure fee          |                    |                 |               |
| 8  | Loan prepayment                    |                    |                 |               |
| 9  | Wire routing number (out-of-scope) |                    |                 |               |
| 10 | Crypto accounts (out-of-scope)     |                    |                 |               |

## Known limitations / next steps

- TF-IDF embeddings won't generalize well to queries phrased very differently
  from the document's wording — a neural embedding model would help if this
  scales beyond a small FAQ.
- No re-ranking step; for a larger document set, adding a cross-encoder
  re-ranker after initial retrieval would improve precision.
- No conversation memory — each query is independent. A follow-up like
  "what about for gold cards?" wouldn't resolve the reference to a prior
  question.
