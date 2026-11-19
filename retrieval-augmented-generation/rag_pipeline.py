"""
RAG Pipeline with ChromaDB
===========================
Demonstrates a simple Retrieval-Augmented Generation pipeline:
  1. Load markdown documents from data/
  2. Generate embeddings via the Element LLM Gateway
  3. Store and index them in a local ChromaDB persistent store
  4. Answer questions by retrieving relevant context + generating a response
"""

import os
import ssl
import getpass
from glob import glob

import warnings
warnings.filterwarnings("ignore")

import httpx
import chromadb
from openai import AzureOpenAI
from tqdm import tqdm

# ─── Config ───────────────────────────────────────────────────────────────────

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WMT_CA_PATH = os.path.join(REPO_ROOT, "ca-bundle.crt")

GATEWAY_URL = "https://<your-llm-gateway-endpoint>"
EMBEDDING_DEPLOYMENT = "text-embedding-3-small"
GENERATION_DEPLOYMENT = "gpt-4.1-mini@2025-04-14"
API_VERSION = "2024-10-21"

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CHROMA_DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_demo")
COLLECTION_NAME = "my_rag_collection"

TOP_K = 3  # number of similar documents to retrieve

# ─── Client Setup ─────────────────────────────────────────────────────────────

def build_clients(api_key: str):
    """Build embedding and generation AzureOpenAI clients using the Element Gateway."""
    _headers = {
        "X-Api-Key": api_key,
        "Content-Type": "application/json"
    }
    context = ssl.create_default_context()
    context.load_verify_locations(WMT_CA_PATH)
    http_client = httpx.Client(verify=context, headers=_headers)

    embedding_client = AzureOpenAI(
        api_key="<ignored>",
        http_client=http_client,
        azure_endpoint=GATEWAY_URL,
        azure_deployment=EMBEDDING_DEPLOYMENT,
        api_version=API_VERSION
    )

    generation_client = AzureOpenAI(
        api_key="<ignored>",
        http_client=http_client,
        azure_endpoint=GATEWAY_URL,
        azure_deployment=GENERATION_DEPLOYMENT,
        api_version=API_VERSION
    )

    return embedding_client, generation_client

# ─── Step 1: Load Documents ───────────────────────────────────────────────────

def load_documents() -> list[str]:
    """
    Load all markdown files from data/ and split by '# ' headings.
    Each split chunk becomes one document in the knowledge base.
    """
    text_lines = []
    md_files = glob(os.path.join(DATA_DIR, "*.md"))

    for file_path in md_files:
        with open(file_path, "r") as f:
            content = f.read()
        text_lines += content.split("# ")

    print(f"Loaded {len(text_lines)} document chunks from {len(md_files)} files.")
    return text_lines

# ─── Step 2: Embeddings ───────────────────────────────────────────────────────

def embed(text: str, embedding_client: AzureOpenAI) -> list[float]:
    """Generate a single embedding vector for the given text."""
    return (
        embedding_client.embeddings.create(input=text, model=EMBEDDING_DEPLOYMENT)
        .data[0]
        .embedding
    )

# ─── Step 3: ChromaDB Setup ───────────────────────────────────────────────────

def setup_chroma() -> chromadb.Collection:
    """
    Connect to a local ChromaDB persistent store and reuse the collection if
    it already exists, or create it fresh on first run.
    """
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    print(f"ChromaDB collection '{COLLECTION_NAME}' ready ({collection.count()} docs).")
    return collection

# ─── Step 4: Index Documents ──────────────────────────────────────────────────

def index_documents(text_lines: list[str], collection: chromadb.Collection, embedding_client: AzureOpenAI):
    """Embed all document chunks and insert them into ChromaDB."""
    ids, embeddings, documents = [], [], []

    for i, line in enumerate(tqdm(text_lines, desc="Embedding documents")):
        ids.append(str(i))
        embeddings.append(embed(line, embedding_client))
        documents.append(line)

    collection.add(ids=ids, embeddings=embeddings, documents=documents)
    print(f"Inserted {len(ids)} documents into ChromaDB.")

# ─── Step 5: Retrieve ─────────────────────────────────────────────────────────

def retrieve(question: str, collection: chromadb.Collection, embedding_client: AzureOpenAI) -> list[tuple[str, float]]:
    """Embed the question and retrieve the top-K most similar documents."""
    results = collection.query(
        query_embeddings=[embed(question, embedding_client)],
        n_results=TOP_K,
    )
    # ChromaDB returns cosine distance (0 = identical, 2 = opposite).
    # Convert to similarity score: similarity = 1 - distance
    return [
        (doc, 1 - dist)
        for doc, dist in zip(results["documents"][0], results["distances"][0])
    ]

# ─── Step 6: Generate ─────────────────────────────────────────────────────────

def generate_answer(question: str, retrieved_docs: list[tuple[str, float]], generation_client: AzureOpenAI) -> str:
    """Augment the question with retrieved context and generate an answer."""
    context = "\n".join([doc for doc, _ in retrieved_docs])

    system_prompt = "You are an AI assistant. You are able to find answers to the questions from the contextual passage snippets provided. Use the following pieces of information enclosed in <context> tags to provide an answer to the question enclosed in <question> tags. If you cannot answer from the provided context, answer from your internal knowledge, but make sure that you call it out very clearly."
    user_prompt = f"""
<context>
{context}
</context>
<question>
{question}
</question>"""
    print(f"Final Augmented Prompt to the LLM : {system_prompt}  {user_prompt}")
    response = generation_client.chat.completions.create(
        model=GENERATION_DEPLOYMENT,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return response.choices[0].message.content

# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    #api_key = getpass.getpass("Enter your Element Gateway API key: ")
    api_key = ""
    embedding_client, generation_client = build_clients(api_key)

    # Step 1: Load documents
    text_lines = load_documents()

    # Step 2: Verify embedding endpoint with a test call
    test_embedding = embed("This is a test", embedding_client)
    print(f"Embedding dimension : {len(test_embedding)}")
    print(f"Sample (first 8)    : {[round(v, 6) for v in test_embedding[:8]]}")

    # Step 3: Set up ChromaDB collection
    collection = setup_chroma()

    # Step 4: Embed and index all documents (skip if collection already populated)
    if collection.count() == 0:
        index_documents(text_lines, collection, embedding_client)
    else:
        print(f"Skipping indexing — collection already has {collection.count()} docs.")

    # Step 5 + 6: Interactive RAG loop
    print("\nRAG pipeline ready. Type your question (or 'quit' to exit).\n")
    while True:
        question = input("Question: ").strip()
        if not question or question.lower() in ("quit", "exit"):
            break

        retrieved = retrieve(question, collection, embedding_client)

        print(f"\nTop {TOP_K} retrieved chunks:")
        for i, (text, score) in enumerate(retrieved, 1):
            print(f"  [{i}] score={score:.4f} — {text[:1000].strip()}...")

        answer = generate_answer(question, retrieved, generation_client)
        print(f"\nAnswer:\n{answer}\n")
        print("─" * 60)


if __name__ == "__main__":
    main()
