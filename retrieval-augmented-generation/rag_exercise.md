# Exercise: RAG Pipeline on the Walmart Earnings Release

## Goal

Build a RAG pipeline that lets you ask natural-language questions about Walmart's **FY26 Q2 Earnings Release** PDF.

Ask Wibey: *"Read `rag_exercise.md` and write the code for me."*

---

## Source document

```
retrieval-augmented-generation/data/pdf-docs/Earnings Release (FY26 Q2).pdf
```

---

## What to build

Create a new file called **`rag_pipeline_earnings.py`** inside the `retrieval-augmented-generation/` folder.

It should follow the exact same structure as the existing **`rag_pipeline.py`** — same imports, same `build_clients()`, same `embed()` helper — with these two differences:

1. **Load the PDF instead of markdown files.**
   Use `PyPDF2.PdfReader` to extract text page by page. Each page becomes one chunk in the vector database. Skip pages that return empty text.

2. **Use a separate ChromaDB folder and collection name** so it doesn't overwrite the existing demo database.
   - `CHROMA_DB_PATH  = "./chroma_earnings"`
   - `COLLECTION_NAME = "earnings_rag"`
   - `PDF_PATH` should be resolved relative to the script file using `os.path.abspath(__file__)`, pointing to `data/pdf-docs/Earnings Release (FY26 Q2).pdf`

Everything else — `build_clients`, `embed`, `setup_chroma`, `index_documents`, `retrieve`, `generate_answer`, and the interactive `main` loop — should work the same way as `rag_pipeline.py`.

---

## How to run

```bash
cd retrieval-augmented-generation
python3 rag_pipeline_earnings.py
```

---

## Suggested test questions

- What was Walmart's total revenue in Q2 FY26?
- How did the e-commerce segment perform?
- What was the operating income and how did it change year over year?
- What guidance did Walmart provide for the full year?
- What are the key highlights from the earnings release?
