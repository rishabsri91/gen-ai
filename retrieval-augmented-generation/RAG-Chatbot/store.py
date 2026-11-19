import chromadb
from ai import ai_client
from config import settings
import PyPDF2


class ChromaStore:
    def __init__(self, persist_path: str, collection_name: str):
        self.client = chromadb.PersistentClient(path=persist_path)
        # cosine similarity — equivalent to Milvus COSINE metric
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_file(self, file_name: str, file_path: str):
        if file_path.lower().endswith(".pdf"):
            with open(file_path, "rb") as pdf_file:
                pdf_reader = PyPDF2.PdfReader(pdf_file)
                for i, page in enumerate(pdf_reader.pages):
                    content = page.extract_text()
                    if not content.strip():
                        continue
                    embedding = ai_client.embed_text(content)
                    doc_id = f"{file_name}_page_{i + 1}"
                    self.collection.upsert(
                        ids=[doc_id],
                        embeddings=[embedding],
                        documents=[content],
                        metadatas=[{"file_name": file_name, "page_number": i + 1}],
                    )

        elif file_path.lower().endswith(".txt"):
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
            embedding = ai_client.embed_text(content)
            self.collection.upsert(
                ids=[file_name],
                embeddings=[embedding],
                documents=[content],
                metadatas=[{"file_name": file_name, "page_number": None}],
            )

        else:
            raise ValueError(f"Unsupported file type: {file_path}")

    def search_query(self, question: str, top_k: int):
        """Return results in the same shape as MilvusStore so main.py is unchanged."""
        embedding = ai_client.embed_text(question)
        results = self.collection.query(
            query_embeddings=[embedding],
            n_results=min(top_k, self.collection.count() or top_k),
            include=["documents", "metadatas", "distances"],
        )

        # Normalise into the Milvus result format:
        # [[{"entity": {"text": ..., "page_number": ..., "file_name": ...}, "distance": ...}, ...]]
        hits = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            hits.append({
                "entity": {
                    "text": doc,
                    "page_number": meta.get("page_number"),
                    "file_name": meta.get("file_name"),
                },
                "distance": dist,
            })

        return [hits]  # wrap in list to match Milvus search_results[0] access pattern


chroma_store = ChromaStore(
    persist_path=settings.VECTOR_STORE_PATH,
    collection_name=settings.VECTOR_STORE_COLLECTION_NAME,
)
