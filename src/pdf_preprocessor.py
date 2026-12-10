from pathlib import Path
import pymupdf
import json

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "papers"
OUTPUT_DIR = ROOT / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

records = []
pdf_files = sorted(DATA_DIR.glob("*.pdf"))

for pdf_file in pdf_files:

    with pymupdf.open(pdf_file) as doc:

        print(f"Processing: {pdf_file.name}")

        for page_number, page in enumerate(doc, start=1):

            text = page.get_text().strip()

            records.append({
                "paper_id": pdf_file.stem,
                "source": pdf_file.name,
                "page_number": page_number,
                "text": text
            })

output_file = OUTPUT_DIR / "extracted_text.json"

with open(output_file, "w", encoding="utf-8") as file:
    json.dump(records, file, indent=4, ensure_ascii=False)

print("\nExtraction completed!")
print("Total PDFs:", len(pdf_files))
print("Total pages extracted:", len(records))
print("Pages without text:", sum(not r["text"] for r in records))
print("Saved to:", output_file)
