from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data" / "processed" / "extracted_text.json"
OUTPUT_FILE = ROOT / "data" / "processed" / "chunks.json"

CHUNK_SIZE = 120
OVERLAP = 30

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    records = json.load(file)

chunks = []

for record in records:

    words = record["text"].split()

    for start in range(0, len(words), CHUNK_SIZE - OVERLAP):

        end = start + CHUNK_SIZE
        chunk_text = " ".join(words[start:end])

        chunks.append({
            "chunk_id": f"CHUNK_{len(chunks) + 1:04d}",
            "paper_id": record["paper_id"],
            "source": record["source"],
            "page_number": record["page_number"],
            "text": chunk_text,
            "image_path": f"data/images/{record['paper_id']}/page_{record['page_number']}.png"
        })

        if end >= len(words):
            break

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    json.dump(chunks, file, indent=4, ensure_ascii=False)

print("Chunking completed!")
print("Total pages:", len(records))
print("Total chunks:", len(chunks))
print("Saved to:", OUTPUT_FILE)
