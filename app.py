import re
import csv
import json
import torch
import logging
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from tqdm import tqdm

# =====================================================
# LOGGING
# =====================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler("rebel_pipeline.log", mode="w", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# =====================================================
# CONFIG
# =====================================================
MODEL_NAME = "Babelscape/rebel-large"
INPUT_FILE = "ocr.txt"

CHUNKS_FILE = "chunks.csv"
RELATIONS_FILE = "relations-full.json"

BOOK_NAME = "The_Great_Mutiny"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

PAGE_PATTERN = r"<----- Page (\d+) ----->"
MAX_CHUNKS = None

# Chunking (REBEL-optimal)
MIN_WORDS = 80
MAX_WORDS = 180
OVERLAP = 30
MAX_INPUT_TOKENS = 512  # increased limit for better context

logger.info(f"Device: {DEVICE}")

# =====================================================
# LOAD MODEL (Phase-2 only uses it)
# =====================================================
logger.info("Loading REBEL model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
model.to(DEVICE)
model.eval()
logger.info("Model loaded")

# =====================================================
# PHASE 1 — OCR → CHUNKS
# =====================================================
def extract_pages(raw_text):
    pages = []
    current_page = None
    capture = False
    buffer = []

    for line in raw_text.splitlines():
        page_match = re.match(PAGE_PATTERN, line)
        if page_match:
            if buffer and current_page:
                pages.append((current_page, " ".join(buffer)))
                buffer = []
            current_page = int(page_match.group(1))
            capture = False
            continue

        if line.strip() == "Text:":
            capture = True
            continue

        if capture:
            if re.match(
                r"(Tables:|Extracted Images|Extracted Handwritten|Page Headers|Section Headers)",
                line
            ):
                capture = False
                continue

            if line.strip():
                buffer.append(line.strip())

    if buffer and current_page:
        pages.append((current_page, " ".join(buffer)))

    return pages

def semantic_chunk(text):
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start + MAX_WORDS
        chunk = " ".join(words[start:end])

        if len(chunk.split()) >= MIN_WORDS:
            chunks.append(chunk)

        start += MAX_WORDS - OVERLAP

    return chunks

def phase1_create_chunks():
    logger.info("PHASE 1: Creating chunks")

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        raw_text = f.read()

    pages = extract_pages(raw_text)
    chunk_id = 0

    with open(CHUNKS_FILE, "w", encoding="utf-8", newline="") as csv_f:
        writer = csv.DictWriter(
            csv_f,
            fieldnames=["chunk_id", "page_number", "chunk_text", "source_url"]
        )
        writer.writeheader()

        for page, text in tqdm(pages, desc="Chunking pages"):
            text = re.sub(r"\s+", " ", text)
            chunks = semantic_chunk(text)

            for chunk in chunks:
                writer.writerow({
                    "chunk_id": chunk_id,
                    "page_number": page,
                    "chunk_text": chunk,
                    "source_url": f"{BOOK_NAME}/page#{page}"
                })
                chunk_id += 1

    logger.info(f"PHASE 1 complete — {chunk_id} chunks created")

# =====================================================
# PHASE 2 — CHUNKS → REBEL → RELATIONS
# =====================================================
def rebel_generate(text):
    try:
        inputs = tokenizer(
            text,  # No prompt!
            return_tensors="pt",
            truncation=True,
            max_length=MAX_INPUT_TOKENS,
        ).to(DEVICE)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_length=512,        # Increase for multiple triplets
                num_beams=5,           # Better quality
                early_stopping=True,
                length_penalty=0.0,    # Default, avoids short outputs
            )
        # Do NOT skip_special_tokens here — we need them for parsing!
        return tokenizer.decode(outputs[0], skip_special_tokens=False)
    except Exception:
        logger.exception("REBEL generation failed")
        return ""

def parse_rebel_output(text):
    triplets = []
    text = text.strip().replace("<s>", "").replace("</s>", "").replace("<pad>", "")
    
    # Split into individual triplet sections
    parts = re.split(r"<triplet>", text)
    
    for part in parts:
        part = part.strip()
        if not part:
            continue
        
        # Extract head (before <subj>)
        subj_match = re.search(r"<subj>", part)
        if not subj_match:
            continue
        head = part[:subj_match.start()].strip()
        
        # Extract tail (between <subj> and <obj>)
        obj_match = re.search(r"<obj>", part)
        if not obj_match:
            continue
        tail = part[subj_match.end():obj_match.start()].strip()
        
        # Extract relation (after <obj>)
        relation = part[obj_match.end():].strip()
        
        if head and tail and relation:
            triplets.append({
                "head": head,
                "type": relation,
                "tail": tail
            })
    
    return triplets

def phase2_extract_relations():
    logger.info("PHASE 2: Extracting relations")
    with open(RELATIONS_FILE, "w", encoding="utf-8") as out_f:
        with open(CHUNKS_FILE, "r", encoding="utf-8") as csv_f:
            reader = csv.DictReader(csv_f)
            for i, row in enumerate(tqdm(reader, desc="Processing chunks")):
                if MAX_CHUNKS is not None and i >= MAX_CHUNKS:  # For testing: stop after 25 chunks
                    break
                chunk_text = row["chunk_text"]
                chunk_id = int(row["chunk_id"])
                rebel_out = rebel_generate(chunk_text)
                if i < 5:  # Log first 5 for debugging
                    logger.info(f"Chunk {chunk_id} raw REBEL output:\n{rebel_out}")
                triplets = parse_rebel_output(rebel_out)
                logger.info(f"Chunk {chunk_id} parsed triplets: {triplets}")  # Temporary debug
                if not triplets:
                    continue
                for t in triplets:
                    record = {
                        "head": t["head"],
                        "type": t["type"],
                        "tail": t["tail"],
                        "chunk_id": chunk_id,
                        "page_number": row["page_number"],
                        "source_url": row["source_url"]
                    }
                    json.dump(record, out_f, ensure_ascii=False)
                    out_f.write("\n")
    logger.info(f"PHASE 2 complete — relations written to {RELATIONS_FILE}")

# =====================================================
# RUN
# =====================================================
if __name__ == "__main__":
    logger.info("Starting two-phase REBEL pipeline")

    phase1_create_chunks()
    phase2_extract_relations()

    logger.info("Pipeline completed successfully")