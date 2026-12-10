from pathlib import Path
import pymupdf

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "papers"

pdf_files = sorted(DATA_DIR.glob("*.pdf"))

print("Total PDFs found:", len(pdf_files))

for pdf_file in pdf_files:

    with pymupdf.open(pdf_file) as doc:

        print("\n" + "=" * 50)
        print("File name:", pdf_file.name)
        print("Total pages:", len(doc))

        text = doc[0].get_text()

        print("Extracted text:")
        print(text[:500])
