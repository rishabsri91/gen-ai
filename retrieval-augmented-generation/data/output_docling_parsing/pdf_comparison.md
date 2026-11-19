# PDF Extraction Comparison: pypdf vs Docling

## File
docling.pdf

## pypdf
- Chars extracted : 48,412
- Approach        : plain text per page via pdfminer
- Preserves       : raw character stream
- Loses           : reading order, tables, headings, multi-column layout

## Docling
- Chars extracted : 29,391  (0.6x vs pypdf)
- Approach        : layout analysis + optional OCR
- Preserves       : headings, tables (as Markdown), lists, logical reading order

## Key Differences
| Aspect              | pypdf              | Docling                        |
|---------------------|--------------------|--------------------------------|
| Tables              | Flattened / broken | Rendered as Markdown tables    |
| Multi-column layout | Mixed / misordered | Correct reading order          |
| Headings            | Plain text         | Markdown # / ## hierarchy      |
| Scanned PDFs        | Empty              | OCR pipeline (EasyOCR)         |
