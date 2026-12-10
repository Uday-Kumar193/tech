
import json
import re
import sys
import shutil
import tempfile
import subprocess
import fitz

from pathlib import Path


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
PAPERS_DIR = DATA_DIR / "papers"
PENDING_DIR = DATA_DIR / "pending_papers"

MAX_FILE_SIZE = 25 * 1024 * 1024
MAX_PAGES = 100

PAPERS_DIR.mkdir(parents=True, exist_ok=True)
PENDING_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# VALIDATE AND SAVE UPLOADED PDF
# ==========================================

def stage_pdf(filename, file_bytes):

    filename = Path(
        filename.replace("\\", "/")
    ).name

    if Path(filename).suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    if not file_bytes:
        raise ValueError("The uploaded file is empty.")

    if len(file_bytes) > MAX_FILE_SIZE:
        raise ValueError("Maximum file size is 25 MB.")

    if not file_bytes.startswith(b"%PDF-"):
        raise ValueError("Invalid PDF file.")

    # Sanitize filename
    stem = re.sub(
        r"[^A-Za-z0-9_-]+",
        "_",
        Path(filename).stem
    ).strip("_-")

    stem = stem[:100] or "paper"

    reserved = {
        "CON", "PRN", "AUX", "NUL",
        *[f"COM{i}" for i in range(1, 10)],
        *[f"LPT{i}" for i in range(1, 10)]
    }

    if stem.upper() in reserved:
        stem = "paper_" + stem

    safe_name = stem + ".pdf"

    # Validate PDF structure
    try:

        document = fitz.open(
            stream=file_bytes,
            filetype="pdf"
        )

    except Exception:

        raise ValueError(
            "Unable to open the uploaded PDF."
        ) from None

    with document:

        if document.needs_pass:
            raise ValueError(
                "Password-protected PDFs are not supported."
            )

        if document.page_count == 0:
            raise ValueError("PDF contains no pages.")

        if document.page_count > MAX_PAGES:
            raise ValueError(
                "Maximum 100 pages per uploaded PDF."
            )

        has_text = any(
            page.get_text("text").strip()
            for page in document
        )

        if not has_text:
            raise ValueError(
                "Scanned-only PDFs require OCR."
            )

    # Prevent accidental filename overwrites
    existing_names = {
        path.name.casefold()
        for folder in [PAPERS_DIR, PENDING_DIR]
        for path in folder.iterdir()
        if path.is_file()
    }

    if safe_name.casefold() in existing_names:

        raise ValueError(
            f"{safe_name} already exists."
        )

    destination = PENDING_DIR / safe_name

    with destination.open("xb") as file:
        file.write(file_bytes)

    return safe_name


# ==========================================
# VERIFY GENERATED INDEX
# ==========================================

def verify_index(new_papers):

    import faiss

    vector_dir = DATA_DIR / "vector_store"

    with open(
        vector_dir / "metadata.json",
        encoding="utf-8"
    ) as file:

        chunks = json.load(file)

    index = faiss.read_index(
        str(vector_dir / "faiss.index")
    )

    if index.ntotal != len(chunks):
        raise RuntimeError(
            "FAISS index and metadata mismatch."
        )

    if index.ntotal == 0:
        raise RuntimeError("FAISS index is empty.")

    with open(
        DATA_DIR / "images/image_metadata.json",
        encoding="utf-8"
    ) as file:

        images = json.load(file)

    indexed_names = {
        Path(
            str(chunk.get("source", ""))
            .replace("\\", "/")
        ).name.casefold()
        for chunk in chunks
    }

    visual_names = {
        image["pdf_file"].casefold()
        for image in images
    }

    for paper in new_papers:

        if paper.name.casefold() not in indexed_names:
            raise RuntimeError(
                f"Text indexing failed for {paper.name}."
            )

        if paper.name.casefold() not in visual_names:
            raise RuntimeError(
                f"Visual indexing failed for {paper.name}."
            )

    print(f"Total indexed chunks: {len(chunks)}")
    print(f"Total page images: {len(images)}")


# ==========================================
# REBUILD RESEARCH COLLECTION
# ==========================================

def rebuild_collection():

    pending = sorted(
        PENDING_DIR.glob("*.pdf")
    )

    if not pending:

        print("No pending research papers.")
        return

    print(f"New papers to process: {len(pending)}")

    generated_folders = [
        DATA_DIR / "processed",
        DATA_DIR / "vector_store",
        DATA_DIR / "images"
    ]

    # Backup existing generated data
    backup_dir = Path(
        tempfile.mkdtemp(
            prefix="reindex_backup_",
            dir=DATA_DIR
        )
    )

    print("Backing up existing research index...")

    for folder in generated_folders:

        if folder.exists():

            shutil.copytree(
                folder,
                backup_dir / folder.name
            )

    added_papers = []

    try:

        # Add pending papers to collection
        for paper in pending:

            destination = PAPERS_DIR / paper.name

            with destination.open("xb") as file:

                added_papers.append(destination)

                file.write(paper.read_bytes())

            print(f"Added: {paper.name}")

        # Execute existing processing scripts
        scripts = [
            "pdf_preprocessor",
            "chunking",
            "embeddings",
            "vector_store",
            "image_extractor"
        ]

        for script in scripts:

            print("\n" + "=" * 60)
            print(f"Running {script}.py")
            print("=" * 60)

            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    f"src.{script}"
                ],
                cwd=BASE_DIR,
                check=True
            )

        # Verify final index
        verify_index(added_papers)

    except (Exception, KeyboardInterrupt):

        print("\nIngestion failed.")
        print("Restoring previous research index...")

        for paper in added_papers:

            paper.unlink(missing_ok=True)

        for folder in generated_folders:

            if folder.exists():
                shutil.rmtree(folder)

            saved = backup_dir / folder.name

            if saved.exists():
                shutil.copytree(saved, folder)

        print("Previous index restored.")
        print("Pending papers have been retained.")

        raise

    # Remove successfully processed pending copies
    for paper in pending:

        paper.unlink()

    print("\n" + "=" * 60)
    print("RESEARCH COLLECTION UPDATED SUCCESSFULLY")
    print("=" * 60)

    print(
        "Total research papers:",
        len(list(PAPERS_DIR.glob("*.pdf")))
    )

    print("Restart Streamlit to load the new index.")
    print(f"Previous index backup: {backup_dir.name}")


if __name__ == "__main__":

    rebuild_collection()
