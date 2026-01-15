# -------- Auto-install dependency if missing --------
try:
    from pypdf import PdfReader
except ImportError:
    import os
    os.system("pip install pypdf")
    from pypdf import PdfReader

import json
from pathlib import Path

# -------- Paths --------
RAW_DATA_DIR = Path("data/raw")
OUTPUT_PATH = Path("data/processed/knowledge_chunks.json")
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# -------- Config (TUNED FOR YOUR PDFs) --------
MIN_WORDS = 60
MAX_WORDS = 180

# -------- PDF Loader --------
def load_pdf_text(pdf_path):
    reader = PdfReader(pdf_path)
    lines = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            for line in text.split("\n"):
                line = line.strip()
                if line:
                    lines.append(line)
    return lines

# -------- Line-based Chunking --------
def chunk_lines(lines, source):
    chunks = []

    current_lines = []
    current_word_count = 0

    for line in lines:
        words = line.split()
        if len(words) < 3:
            continue

        # If adding this line exceeds max size → flush
        if current_word_count + len(words) > MAX_WORDS:
            if current_word_count >= MIN_WORDS:
                chunks.append({
                    "source": source,
                    "word_count": current_word_count,
                    "content": " ".join(current_lines)
                })
            current_lines = []
            current_word_count = 0

        current_lines.append(line)
        current_word_count += len(words)

    # Flush last chunk
    if current_word_count >= MIN_WORDS:
        chunks.append({
            "source": source,
            "word_count": current_word_count,
            "content": " ".join(current_lines)
        })

    return chunks

# -------- Main Pipeline --------
def main():
    all_chunks = []

    for pdf_file in RAW_DATA_DIR.glob("*.pdf"):
        print(f"Processing: {pdf_file.name}")
        lines = load_pdf_text(pdf_file)
        chunks = chunk_lines(lines, source=pdf_file.name)
        all_chunks.extend(chunks)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2, ensure_ascii=False)

    print(f"\n Saved {len(all_chunks)} high-quality chunks")
    print(f" Output: {OUTPUT_PATH}")

    # -------- Verification --------
    lengths = [c["word_count"] for c in all_chunks]
    print("\n Chunk Statistics")
    print("Min words:", min(lengths))
    print("Max words:", max(lengths))
    print("Avg words:", sum(lengths) // len(lengths))

# -------- Entry --------
if __name__ == "__main__":
    main()


