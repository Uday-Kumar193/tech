
import json
import re
import fitz

from pathlib import Path


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

PAPERS_DIR = BASE_DIR / "data/papers"
IMAGES_DIR = BASE_DIR / "data/images"
PAGES_DIR = IMAGES_DIR / "pages"

METADATA_FILE = IMAGES_DIR / "image_metadata.json"

DPI = 180

PAGES_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# IDENTIFY FIGURE AND TABLE CAPTIONS
# ==========================================

def extract_captions(text):

    captions = []

    pattern = re.compile(
        r"^\s*(?:figure|fig\.?|table|chart)\s*"
        r"[A-Za-z]?\d+",
        re.IGNORECASE
    )

    for line in text.splitlines():

        line = line.strip()

        if pattern.match(line):

            captions.append(line)

    return captions


# ==========================================
# PROCESS A SINGLE RESEARCH PAPER
# ==========================================

def process_paper(pdf_path):

    records = []

    relative_pdf = pdf_path.relative_to(PAPERS_DIR)

    paper_dir = PAGES_DIR / relative_pdf.with_suffix("")

    paper_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nProcessing: {pdf_path.name}")

    with fitz.open(str(pdf_path)) as document:

        if document.needs_pass:

            print("Skipping password-protected PDF.")
            return records

        for page_index, page in enumerate(document):

            page_number = page_index + 1

            try:

                # Extract page text
                try:

                    page_text = page.get_text(
                        "text",
                        sort=True
                    )

                except Exception:

                    page_text = ""

                # Identify possible captions
                captions = extract_captions(page_text)

                # Generate image filename
                image_path = (
                    paper_dir /
                    f"page_{page_number:03d}.png"
                )

                # Render complete PDF page
                pixmap = page.get_pixmap(
                    dpi=DPI,
                    alpha=False,
                    annots=False
                )

                # Save page image
                pixmap.save(str(image_path))

                # Store source information
                metadata = {

                    "paper_name": pdf_path.stem,

                    "pdf_file": pdf_path.name,

                    "pdf_path": pdf_path.relative_to(
                        BASE_DIR
                    ).as_posix(),

                    "page_number": page_number,

                    "image_path": image_path.relative_to(
                        BASE_DIR
                    ).as_posix(),

                    "caption_candidates": captions,

                    "page_text": page_text,

                    "width": pixmap.width,

                    "height": pixmap.height,

                    "dpi": DPI
                }

                records.append(metadata)

                print(
                    f"Page {page_number}: "
                    f"Image saved | "
                    f"Captions: {len(captions)}"
                )

            except Exception as error:

                print(
                    f"Unable to process page "
                    f"{page_number}: "
                    f"{type(error).__name__}"
                )

    return records


# ==========================================
# PROCESS ALL RESEARCH PAPERS
# ==========================================

def extract_all_images():

    if not PAPERS_DIR.exists():

        raise FileNotFoundError(
            "data/papers folder not found."
        )

    pdf_files = sorted(
        path for path in PAPERS_DIR.rglob("*")
        if path.is_file()
        and path.suffix.lower() == ".pdf"
    )

    if not pdf_files:

        raise FileNotFoundError(
            "No PDF files found in data/papers."
        )

    print("=" * 60)
    print("ResearchIQ Visual Extraction")
    print("=" * 60)

    print(f"Total PDF files: {len(pdf_files)}")

    all_metadata = []

    successful_papers = 0

    for pdf_path in pdf_files:

        try:

            records = process_paper(pdf_path)

            all_metadata.extend(records)

            if records:

                successful_papers += 1

        except Exception as error:

            print(
                f"Unable to process {pdf_path.name}: "
                f"{type(error).__name__}"
            )

    if not all_metadata:

        raise RuntimeError(
            "No page images were generated."
        )

    # Save image metadata
    with open(
        METADATA_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            all_metadata,
            file,
            indent=4,
            ensure_ascii=False
        )

    caption_pages = sum(
        bool(item["caption_candidates"])
        for item in all_metadata
    )

    print("\n" + "=" * 60)
    print("Visual extraction completed!")
    print("=" * 60)

    print(f"Total PDF files: {len(pdf_files)}")

    print(
        f"PDFs with extracted pages: "
        f"{successful_papers}"
    )

    print(
        f"Total page images: "
        f"{len(all_metadata)}"
    )

    print(
        f"Pages with possible captions: "
        f"{caption_pages}"
    )

    print(f"Images saved to: {PAGES_DIR}")

    print(f"Metadata saved to: {METADATA_FILE}")


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    extract_all_images()
