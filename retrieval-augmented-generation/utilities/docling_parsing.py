# Fix macOS SSL certificate verification for model downloads
import ssl, os, certifi
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

"""
docling_parsing.py
==================
Parses four documents using Docling. Each section is wrapped in its own
function — comment/uncomment calls in main() to choose what runs.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
FIRST-TIME SETUP — read before running
Run OFF the Walmart network the FIRST time only.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Step 1 — Install dependencies (one time only):

    pip3 install docling pypdf

Step 2 — 
    On first run, Docling downloads several AI model weights from Hugging Face:
      - Layout detection model   (~300 MB)
      - OCR model (EasyOCR)      (~100 MB)
    Walmart's network blocks Hugging Face, so the download will fail or hang.

    At home   → disconnect VPN before running.
    In office → switch Wi-Fi from "Walmart" to a personal hotspot or guest network.

    After the first run all models are cached locally at:
        ~/.cache/huggingface/hub/
        ~/.EasyOCR/
    All subsequent runs work on any network — no download needed.

    Expect the first run to take several minutes even on a fast connection.

Step 3 — Run the script:

    python3 docling_parsing.py

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  1. parse_pdf()            — docling.pdf vs pypdf side-by-side
  2. parse_nonreadable_pdf()— NonReadable_PDF.pdf: OCR + embedded image extraction
  3. parse_pptx()           — evolution-of-ai.pptx
  4. parse_docx()           — evolution-of-ai.docx
"""

from pathlib import Path
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import PictureItem
from pypdf import PdfReader

# ── Paths ──────────────────────────────────────────────────────────────────────
SCRIPT_DIR       = Path(__file__).parent
DATA_DIR         = SCRIPT_DIR.parent / "data"
PDF_PATH         = DATA_DIR / "docling.pdf"
PPTX_PATH        = DATA_DIR / "evolution-of-ai.pptx"
DOCX_PATH        = DATA_DIR / "evolution-of-ai.docx"
SCANNED_PDF_PATH = DATA_DIR / "NonMachineReadableDoc.pdf"
OUTPUT_DIR       = DATA_DIR / "output_docling_parsing"
IMAGES_OUT_DIR   = OUTPUT_DIR / "nonreadable_images"

# ── Converters ─────────────────────────────────────────────────────────────────
# Default — used for docling.pdf, PPTX, DOCX
converter = DocumentConverter()

# Image-aware — used for NonReadable_PDF.pdf
# generate_picture_images=True  → extracts embedded image objects from the PDF
# images_scale=2.0              → higher resolution for OCR and saved images
scanned_converter = DocumentConverter(
    format_options={
        InputFormat.PDF: PdfFormatOption(
            pipeline_options=PdfPipelineOptions(
                do_ocr=True,
                generate_picture_images=True,
                generate_page_images=True,
                images_scale=2.0,
            )
        )
    }
)


# ── Helpers ────────────────────────────────────────────────────────────────────

def section(title: str) -> None:
    bar = "=" * 72
    print(f"\n{bar}\n  {title}\n{bar}")


def save(filename: str, content: str) -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    path = OUTPUT_DIR / filename
    path.write_text(content, encoding="utf-8")
    print(f"  → saved: {path}")


def preview(text: str, chars: int = 600) -> str:
    text = text.strip()
    if not text:
        return "  (no text extracted)"
    snippet = text[:chars]
    if len(text) > chars:
        snippet += f"\n  … [{len(text) - chars} more chars]"
    return snippet


# ── Parsers ────────────────────────────────────────────────────────────────────

def parse_pdf():
    """docling.pdf — pypdf plain-text extraction vs Docling layout-aware parsing."""
    section("1. docling.pdf  —  pypdf  vs  Docling")

    # pypdf
    print("\n── pypdf extraction ──────────────────────────────────────────────────────")
    print("  Uses pdfminer under the hood — plain text per page, no layout analysis.")
    pypdf_pages: list[str] = []
    try:
        reader = PdfReader(str(PDF_PATH))
        print(f"  Pages found: {len(reader.pages)}")
        for i, page in enumerate(reader.pages, 1):
            text = page.extract_text() or ""
            pypdf_pages.append(f"--- Page {i} ---\n{text}")
        pypdf_full = "\n\n".join(pypdf_pages)
        print(f"  Total chars: {len(pypdf_full)}")
        print(f"\n  Preview:\n{preview(pypdf_full)}")
    except Exception as exc:
        pypdf_full = f"ERROR: {exc}"
        print(f"  ERROR: {exc}")
    save("pdf_pypdf.txt", pypdf_full)

    # Docling
    print("\n── Docling extraction ────────────────────────────────────────────────────")
    print("  Layout-aware pipeline: detects headings, tables, lists, reading order.")
    try:
        result     = converter.convert(str(PDF_PATH))
        docling_md = result.document.export_to_markdown()
        print(f"  Total chars: {len(docling_md)}")
        print(f"\n  Preview:\n{preview(docling_md)}")
    except Exception as exc:
        docling_md = f"ERROR: {exc}"
        print(f"  ERROR: {exc}")
    save("pdf_docling.md", docling_md)

    # Comparison
    print("\n── Comparison ────────────────────────────────────────────────────────────")
    pypdf_chars   = len(pypdf_full) if "ERROR" not in pypdf_full else 0
    docling_chars = len(docling_md) if "ERROR" not in docling_md else 0
    ratio         = (docling_chars / pypdf_chars) if pypdf_chars > 0 else float("inf")
    print(f"  pypdf chars   : {pypdf_chars:,}")
    print(f"  Docling chars : {docling_chars:,}  ({ratio:.1f}x ratio)")
    save("pdf_comparison.md", f"""# PDF Extraction Comparison: pypdf vs Docling

## File
{PDF_PATH.name}

## pypdf
- Chars extracted : {pypdf_chars:,}
- Approach        : plain text per page via pdfminer
- Preserves       : raw character stream
- Loses           : reading order, tables, headings, multi-column layout

## Docling
- Chars extracted : {docling_chars:,}  ({ratio:.1f}x vs pypdf)
- Approach        : layout analysis + optional OCR
- Preserves       : headings, tables (as Markdown), lists, logical reading order

## Key Differences
| Aspect              | pypdf              | Docling                        |
|---------------------|--------------------|--------------------------------|
| Tables              | Flattened / broken | Rendered as Markdown tables    |
| Multi-column layout | Mixed / misordered | Correct reading order          |
| Headings            | Plain text         | Markdown # / ## hierarchy      |
| Scanned PDFs        | Empty              | OCR pipeline (EasyOCR)         |
""")


def parse_nonreadable_pdf():
    """NonReadable_PDF.pdf — scanned PDF: OCR text recovery + embedded image extraction."""
    section("2. NonReadable_PDF.pdf  —  pypdf  vs  Docling (OCR + images)")
    IMAGES_OUT_DIR.mkdir(parents=True, exist_ok=True)

    # pypdf
    print("\n── pypdf extraction ──────────────────────────────────────────────────────")
    print("  Expected result: EMPTY — pypdf cannot read scanned/image-based PDFs.")
    scanned_pypdf_pages: list[str] = []
    try:
        reader = PdfReader(str(SCANNED_PDF_PATH))
        print(f"  Pages found: {len(reader.pages)}")
        for i, page in enumerate(reader.pages, 1):
            text = page.extract_text() or ""
            scanned_pypdf_pages.append(f"--- Page {i} ---\n{text if text else '(empty)'}")
        scanned_pypdf_full = "\n\n".join(scanned_pypdf_pages)
        alpha_chars = len([c for c in scanned_pypdf_full if c.isalpha()])
        print(f"  Alpha chars extracted: {alpha_chars}  ({'has text' if alpha_chars > 0 else 'EMPTY'})")
        print(f"\n  Result:\n{preview(scanned_pypdf_full)}")
    except Exception as exc:
        scanned_pypdf_full = f"ERROR: {exc}"
        print(f"  ERROR: {exc}")
    save("nonreadable_pypdf.txt", scanned_pypdf_full)

    # Docling with OCR + image extraction
    print("\n── Docling extraction (OCR + image extraction) ──────────────────────────")
    print("  generate_picture_images=True  → embedded images extracted to disk.")
    print("  generate_page_images=True     → full page renders available.")
    try:
        result          = scanned_converter.convert(str(SCANNED_PDF_PATH))
        doc             = result.document
        scanned_docling = doc.export_to_markdown()
        print(f"  Total chars (markdown): {len(scanned_docling)}")

        saved_images = 0
        for element, _level in doc.iterate_items():
            if isinstance(element, PictureItem) and element.image is not None:
                img_path = IMAGES_OUT_DIR / f"picture_{saved_images + 1}.png"
                element.image.pil_image.save(str(img_path))
                saved_images += 1
                print(f"  → saved image: {img_path}")

        print(f"  Embedded images extracted: {saved_images}")
        print(f"\n  Preview:\n{preview(scanned_docling)}")
    except Exception as exc:
        scanned_docling = f"ERROR: {exc}"
        print(f"  ERROR: {exc}")
    save("nonreadable_docling.md", scanned_docling)


def parse_pptx():
    """evolution-of-ai.pptx — Docling slide text and layout extraction."""
    section("3. evolution-of-ai.pptx  —  Docling")
    try:
        result    = converter.convert(str(PPTX_PATH))
        pptx_md   = result.document.export_to_markdown()
        num_items = len(result.document.texts)
        print(f"  Text items detected : {num_items}")
        print(f"  Chars (markdown)    : {len(pptx_md):,}")
        print(f"\n  Preview:\n{preview(pptx_md)}")
    except Exception as exc:
        pptx_md = f"ERROR: {exc}"
        print(f"  ERROR: {exc}")
    save("pptx_docling.md", pptx_md)


def parse_docx():
    """evolution-of-ai.docx — Docling Word document extraction."""
    section("4. evolution-of-ai.docx  —  Docling")
    try:
        result    = converter.convert(str(DOCX_PATH))
        docx_md   = result.document.export_to_markdown()
        num_items = len(result.document.texts)
        print(f"  Text items detected : {num_items}")
        print(f"  Chars (markdown)    : {len(docx_md):,}")
        print(f"\n  Preview:\n{preview(docx_md)}")
    except Exception as exc:
        docx_md = f"ERROR: {exc}"
        print(f"  ERROR: {exc}")
    save("docx_docling.md", docx_md)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    parse_pdf()                # docling.pdf — pypdf vs Docling comparison
    parse_nonreadable_pdf()    # NonReadable_PDF.pdf — OCR + image extraction
    parse_pptx()               # evolution-of-ai.pptx
    parse_docx()               # evolution-of-ai.docx

    section("DONE")
    print(f"\n  Output directory: {OUTPUT_DIR}/\n")
    print("  Files written:")
    for f in sorted(OUTPUT_DIR.rglob("*")):
        if f.is_file():
            size_kb = f.stat().st_size / 1024
            rel = f.relative_to(OUTPUT_DIR)
            print(f"    {str(rel):<40}  {size_kb:6.1f} KB")


if __name__ == "__main__":
    main()
