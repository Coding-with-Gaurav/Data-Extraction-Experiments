import re
import spacy
import pandas as pd
import logging
from logging.handlers import RotatingFileHandler

# -------------------------
# CONFIG
# -------------------------
TXT_PATH = "/home/cair3/Gaurav/Data Extraction experiment/ocr.txt"
OUTPUT_EXCEL = "ocr_chunk_output.xlsx"
CHUNKS_CSV = "ocr_chunks_validate.csv"
LOG_FILE = "ocr_pipeline.log"

BOOK_NAME = "The_Great_Mutiny"

CHUNK_SIZE = 10
OVERLAP = 3

# -------------------------
# LOGGING SETUP
# -------------------------
logger = logging.getLogger("OCR_PIPELINE")
logger.setLevel(logging.INFO)

file_handler = RotatingFileHandler(
    LOG_FILE,
    maxBytes=5 * 1024 * 1024,   # 5 MB
    backupCount=3
)
formatter = logging.Formatter(
    "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)
file_handler.setFormatter(formatter)

console_handler = logging.StreamHandler()
console_handler.setFormatter(formatter)

logger.addHandler(file_handler)
logger.addHandler(console_handler)

# -------------------------
# NLP / REGEX
# -------------------------
logger.info("Loading spaCy model...")
nlp = spacy.load("en_core_web_sm")

DATE_REGEX = re.compile(
    r"\b(1[6-9]\d{2}|18\d{2}|19\d{2})\b|"
    r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\b",
    re.IGNORECASE
)

PAGE_PATTERN = re.compile(
    r"<----- Page (\d+) ----->(.*?)(?=<----- Page|\Z)",
    re.DOTALL
)

# -------------------------
# FUNCTIONS
# -------------------------
def extract_pages(text):
    logger.info("Extracting pages from raw text")
    pages = []
    matches = PAGE_PATTERN.findall(text)
    logger.info("Pages detected: %d", len(matches))

    for page_no, block in matches:
        content = extract_text_from_page(block)
        pages.append({
            "page": int(page_no),
            "text": content
        })

    return pages


def extract_text_from_page(block):
    match = re.search(
        r"Text:\s*\n(.*?)(?=\nTables:|\nExtracted Images|\Z)",
        block,
        flags=re.DOTALL
    )
    if not match:
        return ""

    text = match.group(1).strip()
    if text in ["- None", "None", ""]:
        return ""

    return text


def split_sentences(pages):
    logger.info("Splitting pages into sentences")
    sentences = []

    for p in pages:
        if not p["text"]:
            continue

        doc = nlp(p["text"])
        for sent in doc.sents:
            sentences.append({
                "page": p["page"],
                "sentence": sent.text.strip()
            })

    logger.info("Total sentences created: %d", len(sentences))
    return sentences


def create_chunks(sentences):
    logger.info("Creating chunks (size=%d, overlap=%d)", CHUNK_SIZE, OVERLAP)
    chunks = []
    i, cid = 0, 1

    while i < len(sentences):
        window = sentences[i:i + CHUNK_SIZE]
        pages = sorted(set(s["page"] for s in window))
        text = " ".join(s["sentence"] for s in window)

        chunks.append({
            "chunk_id": f"C{cid}",
            "page_range": f"{pages[0]}–{pages[-1]}",
            "source": f"{BOOK_NAME}/page#{pages[0]}–{pages[-1]}",
            "text": text
        })

        cid += 1
        i += (CHUNK_SIZE - OVERLAP)

    logger.info("Total chunks created: %d", len(chunks))
    return chunks


def extract_signals(text):
    doc = nlp(text)
    persons, locations, actions, dates = set(), set(), set(), set()

    for ent in doc.ents:
        if ent.label_ == "PERSON":
            persons.add(ent.text)
        elif ent.label_ in ("GPE", "LOC"):
            locations.add(ent.text)

    for tok in doc:
        if tok.pos_ == "VERB":
            actions.add(tok.lemma_)

    for m in DATE_REGEX.findall(text):
        dates.add(m[0] or m[1])

    return persons, dates, locations, actions


def flag_chunk(p, d, l, a):
    if not (p or d or l or a):
        return "NO_DATA"
    if p and d and a:
        return "STRONG_SIGNAL"
    if p and a:
        return "ACTIVITY"
    return "WEAK_SIGNAL"


# -------------------------
# MAIN
# -------------------------
def main():
    try:
        logger.info("Starting OCR extraction pipeline")

        logger.info("Reading input file: %s", TXT_PATH)
        with open(TXT_PATH, "r", encoding="utf-8") as f:
            raw = f.read()

        pages = extract_pages(raw)
        logger.info("Pages detected: %d", len(pages))
        pages = [p for p in pages if p["page"] >= 25]
        logger.info("Pages kept after filtering: %d", len(pages))
        sentences = split_sentences(pages)
        chunks = create_chunks(sentences)

        rows = []
        for c in chunks:
            p, d, l, a = extract_signals(c["text"])

            rows.append({
                "Chunk_ID": c["chunk_id"],
                "Page_Range": c["page_range"],
                "Source": c["source"],
                "Persons": ", ".join(p),
                "Dates": ", ".join(d),
                "Locations": ", ".join(l),
                "Actions": ", ".join(a),
                "Flag": flag_chunk(p, d, l, a),
                "Text": c["text"]
            })

        # ---- WRITE FULL PIPELINE OUTPUT (EXCEL) ----
        df = pd.DataFrame(rows)
        df.to_excel(OUTPUT_EXCEL, index=False)
        logger.info("Excel written: %s", OUTPUT_EXCEL)

        # ---- WRITE VALIDATION CHUNKS FILE (CSV) ----
        df_chunks = df[["Chunk_ID", "Source", "Text"]]
        df_chunks.to_csv(CHUNKS_CSV, index=False, encoding="utf-8")
        logger.info("Chunk validation CSV written: %s", CHUNKS_CSV)

        logger.info("Pipeline completed successfully")

    except Exception:
        logger.exception("Pipeline failed due to an error")
        raise


# -------------------------
# ENTRY POINT
# -------------------------
if __name__ == "__main__":
    main()
