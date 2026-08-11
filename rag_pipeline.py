import os
import re
import time
import json
from typing import List, Dict
from dataclasses import dataclass

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

# ============================================================
# MANGA OCR
# ============================================================
import pytesseract
from pdf2image import convert_from_path
from PIL import Image, ImageEnhance, ImageFilter
import cv2
import numpy as np

#  Set TESSERACT_PATH and POPPLER_PATH in your .env file instead of
# hardcoding here — works no matter which drive/folder you installed to.
_tesseract_path = os.environ.get("TESSERACT_PATH")
if _tesseract_path:
    pytesseract.pytesseract.tesseract_cmd = _tesseract_path

POPPLER_PATH = os.environ.get("POPPLER_PATH")  # e.g. X:\poppler-24.02.0\Library\bin

# ============================================================
# LLM - GROQ
# ============================================================
from langchain_groq import ChatGroq

# ============================================================
# CONFIGURATION
# ============================================================
@dataclass
class Config:
    db_dir: str = "./chroma_db"
    chunk_size: int = 500
    chunk_overlap: int = 100
    embedding_model: str = "all-MiniLM-L6-v2"
    #  RATE-LIMIT FIX: llama-3.3-70b-versatile's free tier is capped at
    # a very tight 12,000 TPM, which is what caused the cascading 429s.
    # llama-3.1-8b-instant has a much higher free-tier token budget and
    # is plenty capable for this assignment's Q&A/summary tasks.
    llm_model: str = "llama-3.1-8b-instant"
    ocr_dpi: int = 200
    #  Free-tier Groq TPM budget is tiny (12000). Keep every single call
    # well under that so we never hit a 413 / 429 again.
    max_chars_per_llm_call: int = 9000     # ~2200-2500 tokens of context per call
    map_reduce_batch_delay_sec: float = 3.0  # pacing between map calls
    global_k: int = 60         #  reduced from 100 — fewer map-reduce batches
                                 # means fewer total LLM calls per summary,
                                 # which was the main source of 429 bursts
    precise_k: int = 8
    #  Bumped from 15: multi-part questions ("what's each character's goal,
    # interest, reaction") need enough retrieved chunks to cover several
    # different mentions scattered across the book, not just the single
    # closest match. 15 was too narrow and silently dropped later sub-parts.
    default_k: int = 25

config = Config()

# ============================================================
# LLM INITIALIZATION - GROQ
# ============================================================
#  SECURITY: never hardcode the key. Put GROQ_API_KEY in a .env file
# (same folder as this script) and load it here instead.
from dotenv import load_dotenv
load_dotenv()

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise RuntimeError(
        "❌ GROQ_API_KEY not found. Create a .env file in /backend with:\n"
        "GROQ_API_KEY=your_key_here"
    )

llm = ChatGroq(
    model=config.llm_model,
    api_key=GROQ_API_KEY,
    temperature=0.3,
    max_tokens=1500,   #  capped so a single response can't itself blow the TPM budget
    timeout=60,
    max_retries=0      #  disable the SDK's own internal retries — our tenacity
                        # wrapper below already retries, and having BOTH layers
                        # retry independently was multiplying the number of
                        # requests fired during a rate limit, making it worse.
)

# ============================================================
# EMBEDDINGS
# ============================================================
from functools import lru_cache

@lru_cache(maxsize=1)
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=config.embedding_model,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )

embeddings = get_embeddings()

# ============================================================
# RATE-LIMIT SAFE LLM CALL
# ============================================================
import threading

_last_call_lock = threading.Lock()
_last_call_time = [0.0]
MIN_SECONDS_BETWEEN_CALLS = 5.0  #  raised from 2.5 — this key's real free-tier
                                    # limit is tighter than expected, seen from
                                    # repeated 429 bursts even with pacing

def _pace_llm_call():
    with _last_call_lock:
        now = time.time()
        wait = MIN_SECONDS_BETWEEN_CALLS - (now - _last_call_time[0])
        if wait > 0:
            time.sleep(wait)
        _last_call_time[0] = time.time()

@retry(
    wait=wait_exponential(multiplier=4, min=10, max=90),
    stop=stop_after_attempt(6),
)
def safe_llm_invoke(prompt: str) -> str:
    """Calls the LLM with exponential backoff so 429/rate-limit errors
    from the free Groq tier self-heal instead of crashing the request.
    Also self-paces every call (not just map-reduce batches) so a burst
    of quick single-shot questions can't itself trigger the same
    cascading-429 problem that showed up when back-to-back requests were
    fired without any spacing."""
    _pace_llm_call()
    response = llm.invoke(prompt)
    if hasattr(response, 'content'):
        return response.content
    elif isinstance(response, dict):
        return response.get('text', str(response))
    return str(response)

# ============================================================
# MANGA OCR ENGINE
# ============================================================
class MangaOCREngine:
    # Minimum Tesseract word-confidence (0-100) to keep a word. Below this,
    # Tesseract itself is signaling low certainty — usually stylized SFX
    # lettering or panel art it's misreading as text — so we drop it rather
    # than pass noise downstream into the vector store.
    MIN_WORD_CONFIDENCE = 40

    @staticmethod
    def preprocess_image(image: Image.Image) -> Image.Image:
        gray = image.convert('L')
        enhancer = ImageEnhance.Contrast(gray)
        enhanced = enhancer.enhance(2.0)
        sharpened = enhanced.filter(ImageFilter.SHARPEN)
        img_array = np.array(sharpened)
        _, thresh = cv2.threshold(img_array, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return Image.fromarray(thresh)

    @staticmethod
    def _confident_text(image: Image.Image, lang: str = 'eng+jpn') -> str:
        """
         CUSTOM LOGIC (not just calling image_to_string): runs OCR with
        image_to_data instead, which returns a per-WORD confidence score.
        We rebuild the text using only words Tesseract itself is reasonably
        sure about, and drop everything below MIN_WORD_CONFIDENCE. This is
        what actually reduces the garbled output on stylized manga
        lettering — instead of accepting whatever Tesseract guesses, we
        filter its own uncertainty signal before it ever reaches the vector
        store, rather than storing noisy junk text and hoping retrieval
        works around it later.
        """
        from pytesseract import Output
        data = pytesseract.image_to_data(image, lang=lang, output_type=Output.DICT)
        kept_words = []
        for i, word in enumerate(data['text']):
            word = word.strip()
            if not word:
                continue
            try:
                conf = int(float(data['conf'][i]))
            except (ValueError, TypeError):
                conf = -1
            if conf >= MangaOCREngine.MIN_WORD_CONFIDENCE:
                kept_words.append(word)
        return " ".join(kept_words)

    @staticmethod
    def extract_dialogue_boxes(image: Image.Image) -> List[str]:
        """
         CUSTOM LOGIC: manga dialogue isn't one continuous text block like
        a normal page — it's scattered across separate speech bubbles that
        a plain full-page OCR pass often merges, garbles, or drops entirely.
        This method:
          1. Finds each bubble as its own region via contour detection.
          2. Reconstructs manga READING ORDER — top-to-bottom, and
             right-to-left within the same row — since that's the order a
             reader (and the original Japanese layout convention) follows,
             not the arbitrary order cv2.findContours happens to return
             them in.
          3. OCRs each bubble independently with confidence filtering, so
             one noisy bubble doesn't drag down a clean one next to it.
        """
        img_array = np.array(image.convert('L'))
        _, thresh = cv2.threshold(img_array, 200, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        boxes = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w > 50 and h > 30:
                boxes.append((x, y, w, h))

        # --- Reading-order reconstruction ---
        # Group boxes into rows (bubbles whose vertical centers are close
        # together are treated as "the same row" of panels/bubbles), then
        # sort rows top-to-bottom and, within each row, right-to-left —
        # the standard manga reading order.
        if boxes:
            boxes.sort(key=lambda b: b[1])  # rough top-to-bottom pass first
            row_tolerance = max(h for _, _, _, h in boxes) * 0.6
            rows = []
            current_row = [boxes[0]]
            for box in boxes[1:]:
                _, y, _, h = box
                _, prev_y, _, prev_h = current_row[-1]
                if abs(y - prev_y) <= row_tolerance:
                    current_row.append(box)
                else:
                    rows.append(current_row)
                    current_row = [box]
            rows.append(current_row)

            ordered_boxes = []
            for row in rows:
                row.sort(key=lambda b: -b[0])  # right-to-left within the row
                ordered_boxes.extend(row)
            boxes = ordered_boxes

        dialogues = []
        for (x, y, w, h) in boxes:
            bubble = image.crop((x - 10, y - 10, x + w + 10, y + h + 10))
            processed_bubble = MangaOCREngine.preprocess_image(bubble)
            text = MangaOCREngine._confident_text(processed_bubble)
            if text.strip():
                dialogues.append(text.strip())
        return dialogues

    @staticmethod
    def extract_text_from_manga(file_path: str) -> str:
        all_text = ""
        try:
            #  Find page count first (cheap) instead of converting all
            # pages to images in one shot — that was the silent, memory-heavy
            # step causing long delays with no feedback on big files.
            from pdf2image.pdf2image import pdfinfo_from_path
            info = (pdfinfo_from_path(file_path, poppler_path=POPPLER_PATH)
                    if POPPLER_PATH else pdfinfo_from_path(file_path))
            total_pages = info["Pages"]
            print(f"📖 {total_pages} pages detected. Converting & running OCR in batches...")

            batch_size = 10  # process 10 pages at a time to keep memory low
            page_num = 0
            for start in range(1, total_pages + 1, batch_size):
                end = min(start + batch_size - 1, total_pages)
                kwargs = {"dpi": config.ocr_dpi, "first_page": start, "last_page": end}
                if POPPLER_PATH:
                    kwargs["poppler_path"] = POPPLER_PATH
                images = convert_from_path(file_path, **kwargs)

                for image in images:
                    page_num += 1
                    processed = MangaOCREngine.preprocess_image(image)
                    # ✅ Try confidence-filtered full-page OCR first (custom
                    # logic — not raw image_to_string).
                    text = MangaOCREngine._confident_text(processed)
                    if not text.strip():
                        # Full page gave nothing confident enough — fall back
                        # to per-bubble detection + reading-order + per-bubble
                        # confidence filtering.
                        dialogues = MangaOCREngine.extract_dialogue_boxes(image)
                        text = "\n".join(dialogues)
                    if text.strip():
                        all_text += f"[Page {page_num}]\n{text.strip()}\n\n"
                    print(f"📖 OCR Progress: {page_num}/{total_pages} pages")

            print(f"✅ OCR completed: {total_pages} pages processed")
        except Exception as e:
            print(f"❌ OCR Error: {e}")
            raise
        return all_text

# ============================================================
# DOCUMENT PROCESSOR
# ============================================================
class DocumentProcessor:
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
            is_separator_regex=False
        )

    def process_document(self, file_path: str, book_type: str) -> List[Document]:
        if book_type == "manga":
            extracted_text = MangaOCREngine.extract_text_from_manga(file_path)
            if extracted_text:
                #  Split the OCR text back into one Document PER PAGE using
                # the "[Page N]" markers we inserted during OCR, and store
                # the page number in metadata['page'] the same way PyMuPDF
                # does. This lets manga reuse the exact same page-precision
                # filtering logic as the coding textbook (Bug 1 fix) instead
                # of relying purely on semantic search for "page X" questions.
                page_pattern = re.compile(r'\[Page (\d+)\]\n')
                parts = page_pattern.split(extracted_text)
                docs = []
                # split() on a pattern with one group returns:
                # [text_before_first_match, group1, text1, group2, text2, ...]
                it = iter(parts[1:])  # skip anything before the first "[Page N]"
                for page_str, content in zip(it, it):
                    content = content.strip()
                    if content:
                        docs.append(Document(
                            page_content=content,
                            metadata={
                                "source": "manga",
                                "type": book_type,
                                "page": int(page_str) - 1  # -1 so the generic +1 fix below recovers the real page number
                            }
                        ))
                if not docs:
                    # No "[Page N]" markers found for some reason — fall back
                    # to one big document rather than losing the OCR output.
                    docs = [Document(
                        page_content=extracted_text,
                        metadata={"source": "manga", "type": book_type}
                    )]
                return docs
            else:
                raise ValueError("No text extracted from manga!")

        loader = PyMuPDFLoader(file_path)
        docs = loader.load()
        for doc in docs:
            doc.metadata['type'] = book_type
        return docs

    def create_chunks(self, documents: List[Document]) -> List[Document]:
        chunks = self.text_splitter.split_documents(documents)

        #  BUG 1 FIX (part A): PyMuPDFLoader's 'page' metadata is
        # 0-indexed (page 0 = what a human/PDF viewer calls page 1).
        # We store the human-readable page separately as 'display_page'
        # (an int) so we can do EXACT metadata filtering later instead
        # of relying on fuzzy semantic search for page/line questions.
        for chunk in chunks:
            raw_page = chunk.metadata.get('page', None)
            if isinstance(raw_page, int):
                display_page = raw_page + 1
            else:
                display_page = -1  # unknown / manga combined doc
            chunk.metadata['display_page'] = display_page

            source = chunk.metadata.get('source', 'Unknown')
            chunk.page_content = (
                f"📌 Source: {source} | Page: {display_page}\n"
                f"{chunk.page_content}\n---"
            )
        return chunks

# ============================================================
# PAGE-TEXT CACHE (for exact "page X line Y" answers)
# ============================================================
# The chunker splits a page's text across possibly several ~500-char
# chunks, so no single chunk reliably contains "line 5 of page 34" as a
# clean, countable unit. Instead we cache each page's full RAW text
# (before chunking) to disk, keyed by book_type + page number. At query
# time, "page 34 line 5" can then deterministically index into this cache
# and return the exact line — no LLM guessing, no hallucination.
def _page_cache_path() -> str:
    return os.path.join(config.db_dir, "page_text_cache.json")

def _load_page_cache() -> dict:
    path = _page_cache_path()
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def _save_page_cache(cache: dict):
    os.makedirs(config.db_dir, exist_ok=True)
    with open(_page_cache_path(), "w", encoding="utf-8") as f:
        json.dump(cache, f)

def _cache_raw_pages(documents: List[Document], book_type: str):
    cache = _load_page_cache()
    book_cache = cache.setdefault(book_type, {})
    for doc in documents:
        raw_page = doc.metadata.get('page', None)
        if isinstance(raw_page, int):
            display_page = raw_page + 1
            book_cache[str(display_page)] = doc.page_content
    _save_page_cache(cache)

# ============================================================
# PROCESS & STORE
# ============================================================
def process_and_store_document(file_path: str, book_type: str = "coding") -> str:
    try:
        processor = DocumentProcessor()
        print(f"📖 Processing {book_type} document: {os.path.basename(file_path)}")
        documents = processor.process_document(file_path, book_type)
        _cache_raw_pages(documents, book_type)  # ✅ enables exact "page X line Y" lookups
        chunks = processor.create_chunks(documents)
        print(f"✅ Created {len(chunks)} chunks")

        vector_db = Chroma(
            persist_directory=config.db_dir,
            embedding_function=embeddings
        )

        batch_size = 100
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            vector_db.add_documents(batch)
            print(f"📦 Stored batch {i // batch_size + 1}/{(len(chunks) - 1) // batch_size + 1}")

        return f" Successfully processed {len(chunks)} chunks from {os.path.basename(file_path)}"
    except Exception as e:
        return f"❌ Error processing document: {str(e)}"

# ============================================================
# HELPERS FOR QUERY ROUTING
# ============================================================
GLOBAL_KEYWORDS = ["summarize", "summary", "overview", "entire book", "whole book", "all chapters", "best problem"]
PRECISE_KEYWORDS = ["page", "p.", "line", "paragraph", "section"]

#  Word-form page numbers ("second page", "page ten", "ten page") — the
# digit-only regex was missing all of these, which is why "second page"
# and "ten page" both failed to trigger exact-page filtering.
_NUMBER_WORDS = {
    'first': 1, 'second': 2, 'third': 3, 'fourth': 4, 'fifth': 5, 'sixth': 6,
    'seventh': 7, 'eighth': 8, 'ninth': 9, 'tenth': 10, 'eleventh': 11,
    'twelfth': 12, 'thirteenth': 13, 'fourteenth': 14, 'fifteenth': 15,
    'sixteenth': 16, 'seventeenth': 17, 'eighteenth': 18, 'nineteenth': 19,
    'twentieth': 20,
    'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6,
    'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10, 'eleven': 11, 'twelve': 12,
    'thirteen': 13, 'fourteen': 14, 'fifteen': 15, 'sixteen': 16,
    'seventeen': 17, 'eighteen': 18, 'nineteen': 19, 'twenty': 20,
}

def _extract_target_page(user_message: str):
    """Pull a page number out of queries like 'page 34', 'p. 34', 'pg 34 line 5',
    '5th page', 'page five', 'second page', 'ten page', etc."""
    lowered = user_message.lower()

    # digit right after a page-word: "page 34", "pg 34", "p. 34"
    match = re.search(r'\bp(?:age|g|\.)?\s*(\d+)\b', lowered)
    if match:
        return int(match.group(1))

    # digit right before a page-word, with optional ordinal suffix: "5th page", "34 page"
    match = re.search(r'\b(\d+)(?:st|nd|rd|th)?\s+p(?:age|g)\b', lowered)
    if match:
        return int(match.group(1))

    # word-form number next to "page", either order: "second page" / "page ten"
    for word, num in _NUMBER_WORDS.items():
        if re.search(rf'\b{word}\s+page\b', lowered) or re.search(rf'\bpage\s+{word}\b', lowered):
            return num

    return None

def _extract_page_range(user_message: str):
    """Pull a page RANGE out of queries like 'page 67-76', 'pages 67 to 76',
    'summary from page 67-76', 'page number 67-76'. Returns (start, end) or None."""
    lowered = user_message.lower()
    match = re.search(
        r'\bp(?:ages?|g|\.)?(?:\s+number)?\s*(\d+)\s*(?:-|to|through|–)\s*(\d+)\b',
        lowered
    )
    if match:
        start, end = int(match.group(1)), int(match.group(2))
        if start > end:
            start, end = end, start
        return (start, end)
    return None

def _extract_line_number(user_message: str):
    """Pull a line number out of queries like 'page 34 line 5', 'line 12'."""
    match = re.search(r'\bline\s+(\d+)\b', user_message.lower())
    return int(match.group(1)) if match else None

def _batch_docs_by_char_budget(docs: List[Document], char_budget: int) -> List[List[Document]]:
    """Splits retrieved docs into batches that each stay under the LLM's
    per-call token budget, so we never trigger a 413 again."""
    batches, current, current_len = [], [], 0
    for doc in docs:
        content_len = len(doc.page_content)
        if current and current_len + content_len > char_budget:
            batches.append(current)
            current, current_len = [], 0
        current.append(doc)
        current_len += content_len
    if current:
        batches.append(current)
    return batches

def _map_reduce_answer(docs: List[Document], user_message: str, history_text: str) -> str:
    """
     BUG 2 FIX: instead of stuffing every retrieved chunk into one giant
    prompt (which caused the 46,669-token / 413 error against Groq's
    12,000 TPM free-tier limit), we:
      1. Split the chunks into small batches that each fit comfortably
         under the TPM budget.
      2. Summarize each batch separately ("map"), pacing calls so we don't
         burst past the per-minute token limit.
      3. Combine those batch summaries into one final answer ("reduce").
    This lets the assistant reason over the *whole* book without ever
    sending an oversized single request.
    """
    batches = _batch_docs_by_char_budget(docs, config.max_chars_per_llm_call)
    partial_summaries = []

    for i, batch in enumerate(batches):
        batch_text = "\n\n".join(d.page_content for d in batch)
        map_prompt = f"""You are helping build a summary of a textbook, section by section.
Read ONLY this section and extract key points, arguments, and details relevant to: "{user_message}"

Rules:
- Use ONLY what is actually written in this section below. Do not use outside knowledge.
- If this section has nothing relevant to the question, reply exactly: "Nothing relevant in this section."
- Do not invent themes, characters, or topics that are not present in the text below.

Section {i + 1} of {len(batches)}:
{batch_text}

Concise, strictly grounded notes on this section:"""
        try:
            summary = safe_llm_invoke(map_prompt)
        except Exception as e:
            summary = f"[Section {i + 1} could not be summarized: {e}]"
        partial_summaries.append(f"Section {i + 1}: {summary}")

        #  Pace requests so we stay under the free-tier tokens-per-minute cap.
        if i < len(batches) - 1:
            time.sleep(config.map_reduce_batch_delay_sec)

    combined = "\n\n".join(partial_summaries)

    # The reduce step itself could also be large if the book is huge;
    # if so, recursively reduce it in the same char budget.
    reduce_docs = [Document(page_content=combined)]
    while len("\n\n".join(d.page_content for d in reduce_docs)) > config.max_chars_per_llm_call:
        sub_batches = _batch_docs_by_char_budget(reduce_docs, config.max_chars_per_llm_call)
        new_summaries = []
        for i, batch in enumerate(sub_batches):
            batch_text = "\n\n".join(d.page_content for d in batch)
            condense_prompt = f"Condense these section notes into fewer, denser notes, keeping everything relevant to: \"{user_message}\"\n\n{batch_text}\n\nCondensed notes:"
            new_summaries.append(safe_llm_invoke(condense_prompt))
            if i < len(sub_batches) - 1:
                time.sleep(config.map_reduce_batch_delay_sec)
        reduce_docs = [Document(page_content="\n\n".join(new_summaries))]

    final_prompt = f"""You are a helpful Study Tutor. Use ONLY the section notes gathered from this specific book to answer the question.

Previous conversation:
{history_text}

Section notes gathered from the book:
{reduce_docs[0].page_content}

Question: {user_message}

Rules:
- Base your answer strictly on the section notes above. Do not bring in outside knowledge or unrelated topics.
- If the notes say "Nothing relevant" for most/all sections, say the book doesn't clearly address this question rather than inventing an answer.
- Cite page numbers where the notes mention them.

Answer:"""
    return safe_llm_invoke(final_prompt)

# ============================================================
# RAG QUERY SYSTEM
# ============================================================
def query_rag_system(user_message: str, book_type: str = "coding", history: list = []) -> str:
    try:
        vector_db = Chroma(
            persist_directory=config.db_dir,
            embedding_function=embeddings
        )

        #  BUG 3 FIX: the frontend pushes the user's current message into
        # chatHistory BEFORE calling the API, so `history` arrives with the
        # current question already sitting as its own last entry. Left as-is,
        # "previous conversation" ends up literally containing the current
        # question again, which is why "what did I just ask?" was echoing
        # itself back instead of the real previous turn. Strip that duplicate
        # trailing entry before building the history text.
        trimmed_history = history
        if history and history[-1].get('role') == 'user' and history[-1].get('content') == user_message:
            trimmed_history = history[:-1]

        history_text = ""
        for msg in trimmed_history[-5:]:
            role = "User" if msg.get('role') == 'user' else "Assistant"
            history_text += f"{role}: {msg.get('content', '')}\n"

        lowered = user_message.lower()

        #  Memory/meta questions ("what did I just ask?", "repeat your last
        # answer") should be answered PURELY from conversation history, with
        # no book retrieval mixed in. Doing both at once was what caused the
        # confused, self-contradicting answers — the "answer only from book
        # context" instruction and the "tell me our chat history" request
        # were fighting each other in the same prompt.
        MEMORY_KEYWORDS = [
            "what did i just ask", "what did i ask", "what was my last question",
            "what was my previous question", "what did you just say",
            "repeat your last answer", "what did i say"
        ]
        if any(kw in lowered for kw in MEMORY_KEYWORDS):
            memory_prompt = f"""You are a helpful Study Tutor having an ongoing conversation with the user.

Conversation so far:
{history_text}

The user is now asking: {user_message}

Answer ONLY by referring to the conversation above — do not bring in any book/document content. Be short and direct about what was actually said.

Answer:"""
            return safe_llm_invoke(memory_prompt)

        is_global = any(kw in lowered for kw in GLOBAL_KEYWORDS)
        is_precise = any(p in lowered for p in PRECISE_KEYWORDS)
        page_range = _extract_page_range(user_message) if is_precise else None
        target_page = _extract_target_page(user_message) if (is_precise and not page_range) else None
        target_line = _extract_line_number(user_message) if is_precise else None

        #  PAGE RANGE support: "summary from page 67-76", "pages 67 to 76".
        # Without this, the single-page regex would only ever catch the
        # first number (67) and silently ignore pages 68-76.
        if page_range is not None:
            start, end = page_range
            page_list = list(range(start, end + 1))
            docs = vector_db.similarity_search(
                user_message,
                k=max(config.precise_k, len(page_list) * 3),
                filter={"$and": [{"display_page": {"$in": page_list}}, {"type": book_type}]}
            )
            if not docs:
                docs = vector_db.as_retriever(
                    search_kwargs={"k": config.default_k, "filter": {"type": book_type}}
                ).invoke(user_message)

            #  FIX: this used to dump every retrieved doc into ONE prompt,
            # which occasionally exceeded the token budget and threw a 429.
            # But routing to the whole-book map-reduce function was WRONG for
            # page ranges: that function's map-step tells the model to say
            # "nothing relevant" for any batch that doesn't seem to answer
            # the question — which made sense for whole-book summaries (where
            # retrieval isn't perfectly targeted) but actively hurt here,
            # since every doc in `docs` was ALREADY exact-filtered to pages
            # {start}-{end}. The model kept wrongly discarding batches as
            # "irrelevant" and concluding "the book doesn't address this."
            # Fix: a dedicated range-summarizer with no relevance-skipping —
            # everything retrieved here is relevant by construction.
            total_chars = sum(len(d.page_content) for d in docs)
            if total_chars <= config.max_chars_per_llm_call:
                context = "\n\n".join(doc.page_content for doc in docs)
                prompt = f"""You are a helpful Study Tutor.

Previous conversation:
{history_text}

Context from textbook (pages {start}-{end}):
{context}

Question: {user_message}

Answer based ONLY on the context above, covering the full page range if the content is available. If some pages in the range have no extractable content, say so rather than skipping silently. Cite page numbers when possible.

Answer:"""
                return safe_llm_invoke(prompt)
            else:
                # Range too large for one call — summarize in batches, but
                # WITHOUT the "skip if irrelevant" instruction, since these
                # docs are already known to be from the requested page range.
                batches = _batch_docs_by_char_budget(docs, config.max_chars_per_llm_call)
                partial_notes = []
                for i, batch in enumerate(batches):
                    batch_text = "\n\n".join(d.page_content for d in batch)
                    batch_prompt = f"""This is content from pages {start}-{end} of a book (this batch is part {i + 1} of {len(batches)}).

{batch_text}

Summarize everything in this batch clearly and completely — do not skip or omit content, all of it is from the requested page range. Note which page(s) each point is from where possible.

Summary:"""
                    try:
                        partial_notes.append(safe_llm_invoke(batch_prompt))
                    except Exception as e:
                        partial_notes.append(f"[part {i + 1} could not be summarized: {e}]")
                    if i < len(batches) - 1:
                        time.sleep(config.map_reduce_batch_delay_sec)

                combined = "\n\n".join(partial_notes)
                final_prompt = f"""You are a helpful Study Tutor. Combine these notes (all confirmed to be from pages {start}-{end}) into one clear, complete answer.

Previous conversation:
{history_text}

Notes from pages {start}-{end}:
{combined}

Question: {user_message}

Answer:"""
                return safe_llm_invoke(final_prompt)

        #  NEW: "page X line Y" — answer deterministically from the raw
        # per-page text cache instead of asking the LLM to guess a line
        # number out of a ~500-char chunk (which was unreliable/hallucinated).
        if target_page is not None and target_line is not None:
            cache = _load_page_cache()
            page_text = cache.get(book_type, {}).get(str(target_page))
            if page_text:
                lines = [l.strip() for l in page_text.split('\n') if l.strip()]
                if 1 <= target_line <= len(lines):
                    return (
                        f"On page {target_page}, line {target_line} reads:\n\n"
                        f"\"{lines[target_line - 1]}\"\n\n"
                        f"(Note: line numbers follow the order text was extracted from the "
                        f"PDF, which may not always match the PDF viewer's visual line breaks "
                        f"exactly — but the page and line ordering are accurate.)"
                    )
                else:
                    return (
                        f"Page {target_page} only has {len(lines)} lines of extracted text, "
                        f"so there's no line {target_line} on that page."
                    )
            # If we have no raw-page cache entry for this page (e.g. it was
            # genuinely empty/image-only), fall through to the normal
            # page-precision flow below so we still give a sensible answer.

        #  BUG 1 FIX (part B): if the user asked about a specific page,
        # don't rely on semantic similarity at all — filter by the exact
        # 'display_page' metadata we stored during chunking. Semantic
        # search on "page 34 line 5" was the reason this kept failing.
        if target_page is not None:
            #  scope to the current book_type so a Novel/Manga upload in another
            # session can never leak into a Coding-textbook answer (or vice versa)
            docs = vector_db.similarity_search(
                user_message,
                k=config.precise_k,
                filter={"$and": [{"display_page": target_page}, {"type": book_type}]}
            )
            exact_match = bool(docs)
            if not docs:
                # Some pages genuinely have little/no text (section breaks, images,
                # a paragraph that spills across a page boundary). Widen to the
                # neighbouring pages before giving up on exact matching.
                docs = vector_db.similarity_search(
                    user_message,
                    k=config.precise_k,
                    filter={"$and": [
                        {"display_page": {"$in": [target_page - 1, target_page, target_page + 1]}},
                        {"type": book_type}
                    ]}
                )
            if not docs:
                # Last resort: semantic search, still scoped to this book_type
                docs = vector_db.as_retriever(
                    search_kwargs={"k": config.precise_k, "filter": {"type": book_type}}
                ).invoke(user_message)

            context = "\n\n".join(doc.page_content for doc in docs)

            #  Disambiguation fix: when the exact page wasn't found and we
            # fell back to nearby/semantic content, make that explicit in the
            # instructions — otherwise the model would present unrelated-page
            # content as if it were an answer about the requested page
            # (e.g. confusingly citing "page 79" content for a "page 120"
            # question without ever saying it's a substitute, not a match).
            if exact_match:
                fallback_note = ""
            else:
                fallback_note = (
                    f"\nIMPORTANT: Page {target_page} itself was not found with usable "
                    f"content. The context below is the closest related content found "
                    f"elsewhere in the book — it is NOT page {target_page}. If you use it, "
                    f"clearly state which page it actually came from and that page "
                    f"{target_page} could not be found, rather than implying it answers "
                    f"the question about page {target_page}.\n"
                )

            prompt = f"""You are a helpful Study Tutor.

Previous conversation:
{history_text}

Context from textbook (filtered to the requested page where possible):
{context}
{fallback_note}
Question: {user_message}

Answer based ONLY on the context above. If the answer is not in the context, say "I cannot find this information in the textbook." Be concise and cite page numbers when possible.

Answer:"""
            return safe_llm_invoke(prompt)

        #  BUG 2 FIX: global questions use map-reduce instead of stuffing
        # k=300 chunks into a single oversized prompt.
        if is_global:
            docs = vector_db.as_retriever(
                search_kwargs={"k": config.global_k, "filter": {"type": book_type}}
            ).invoke(user_message)
            return _map_reduce_answer(docs, user_message, history_text)

        # Normal question -> standard single-shot retrieval (small k, safe size)
        docs = vector_db.as_retriever(
            search_kwargs={"k": config.default_k, "filter": {"type": book_type}}
        ).invoke(user_message)
        context = "\n\n".join(doc.page_content for doc in docs)

        prompt = f"""You are a helpful Study Tutor.

Previous conversation:
{history_text}

Context from textbook:
{context}

Question: {user_message}

Answer based ONLY on the context above. If the answer is not in the context, say "I cannot find this information in the textbook." Be concise and cite page numbers when possible.

Answer:"""
        return safe_llm_invoke(prompt)

    except Exception as e:
        return f"❌ Error: {str(e)}"

# ============================================================
# CLEANUP
# ============================================================
def cleanup():
    import shutil
    if os.path.exists(config.db_dir):
        shutil.rmtree(config.db_dir)
        print("🧹 Cleaned up vector database")

# ============================================================
# CHECK EXISTING DOCUMENT (for "already uploaded?" UI status)
# ============================================================
def check_existing_document(book_type: str = "coding") -> dict:
    """Returns whether a document is already embedded for this book_type,
    so the frontend can skip asking the user to re-upload every time."""
    try:
        vector_db = Chroma(
            persist_directory=config.db_dir,
            embedding_function=embeddings
        )
        result = vector_db.get(where={"type": book_type}, limit=1)
        exists = len(result.get("ids", [])) > 0
        return {"exists": exists, "book_type": book_type}
    except Exception as e:
        return {"exists": False, "book_type": book_type, "error": str(e)}

print("🚀 RAG System Initialized Successfully!")
print(f"✅ LLM: {config.llm_model} (via Groq)")
print(f"✅ Embeddings: {config.embedding_model}")
print(f"✅ Database: {config.db_dir}")