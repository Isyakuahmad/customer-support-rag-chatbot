"""
ingest.py
---------
Standalone data-ingestion script for the Customer Support RAG Chatbot.

Run this locally (never on Streamlit Cloud) whenever you add or update the
PDFs in ./data/. It will:

  1. Load every PDF in ./data/
  2. Split them into overlapping text chunks
  3. Embed each chunk with Google's Gemini embedding model
  4. Create the Pinecone index (if it doesn't exist yet) and upsert the
     chunks into it

Re-running this script on unchanged PDFs will NOT create duplicates: each
chunk gets a stable, content-derived ID, so re-ingesting just overwrites the
same vectors.

Usage:
    python ingest.py
"""

import hashlib
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone, ServerlessSpec

class GeminiEmbedding2RAGEmbeddings(GoogleGenerativeAIEmbeddings):
    """Apply Gemini Embedding 2's documented asymmetric RAG text prefixes."""

    def embed_documents(self, texts: list[str], **kwargs) -> list[list[float]]:
        prepared = [f"title: none | text: {text}" for text in texts]
        return super().embed_documents(prepared, **kwargs)

    def embed_query(self, text: str, **kwargs) -> list[float]:
        prepared = f"task: question answering | query: {text}"
        return super().embed_query(prepared, **kwargs)


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
load_dotenv()  # reads a local .env file into os.environ, if one exists

DATA_DIR = Path("data")
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

# Google retired text-embedding-004 (shut down Jan 2026). gemini-embedding-2
# is the current replacement; output_dimensionality truncates it back down
# to 768 so it still fits a low-cost Pinecone Serverless index.
EMBEDDING_MODEL = "gemini-embedding-2-preview"
EMBEDDING_DIMENSION = 768  # must match app.py and the Pinecone index

PINECONE_CLOUD = "aws"
PINECONE_REGION = "us-east-1"
UPSERT_BATCH_SIZE = 100  # keep individual upsert requests small & reliable

GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY")
PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.environ.get("PINECONE_INDEX_NAME")


def check_config() -> None:
    """Fail fast with a clear message if required secrets are missing."""
    missing = [
        name
        for name, value in (
            ("GOOGLE_API_KEY", GOOGLE_API_KEY),
            ("PINECONE_API_KEY", PINECONE_API_KEY),
            ("PINECONE_INDEX_NAME", PINECONE_INDEX_NAME),
        )
        if not value
    ]
    if missing:
        print(f"❌ Missing required configuration: {', '.join(missing)}")
        print("   Add them to a .env file in the project root. See README.md.")
        sys.exit(1)


def load_pdfs(data_dir: Path) -> list:
    """Load every PDF in data_dir into a flat list of page-level Documents."""
    print(f"📂 Loading PDFs from ./{data_dir}/ ...")

    if not data_dir.exists():
        print(f"❌ '{data_dir}/' folder not found. Create it and add PDFs first.")
        sys.exit(1)

    pdf_paths = sorted(data_dir.glob("*.pdf"))
    if not pdf_paths:
        print(f"❌ No PDF files found in '{data_dir}/'. Add at least one PDF and re-run.")
        sys.exit(1)

    documents = []
    for pdf_path in pdf_paths:
        try:
            loaded = PyPDFLoader(pdf_path).load()
            documents.extend(loaded)
            print(f"   • {pdf_path.name}: {len(loaded)} page(s)")
        except Exception as exc:
            print(f"   ⚠️  Skipped '{pdf_path.name}' — could not read it ({exc})")

    if not documents:
        print("❌ None of the PDFs could be read. Nothing to ingest.")
        sys.exit(1)

    print(f"✅ Loaded {len(documents)} page(s) from {len(pdf_paths)} PDF source file(s).")
    return documents


def split_documents(documents: list) -> list:
    print(f"✂️  Splitting into chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}) ...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(documents)
    print(f"✅ Created {len(chunks)} text chunk(s).")
    return chunks


def make_chunk_id(doc) -> str:
    """Stable, content-derived ID so re-running ingestion overwrites the same
    vectors instead of creating duplicates."""
    source = Path(str(doc.metadata.get("source", "unknown"))).name
    page = doc.metadata.get("page", 0)
    content_hash = hashlib.sha256(doc.page_content.encode("utf-8")).hexdigest()[:12]
    return f"{source}-p{page}-{content_hash}"


def get_or_create_index(pc: Pinecone):
    if not pc.has_index(PINECONE_INDEX_NAME):
        print(
            f"🆕 Index '{PINECONE_INDEX_NAME}' not found — creating it "
            f"(dimension={EMBEDDING_DIMENSION}, metric=cosine, serverless "
            f"{PINECONE_CLOUD}/{PINECONE_REGION}) ..."
        )
        pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=EMBEDDING_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(cloud=PINECONE_CLOUD, region=PINECONE_REGION),
        )
        while not pc.describe_index(PINECONE_INDEX_NAME).status["ready"]:
            time.sleep(1)
        print("✅ Index created and ready.")
    else:
        print(f"ℹ️  Using existing index '{PINECONE_INDEX_NAME}'.")

    return pc.Index(PINECONE_INDEX_NAME)


def main() -> None:
    check_config()

    documents = load_pdfs(DATA_DIR)
    chunks = split_documents(documents)

    print("🔑 Connecting to Google Generative AI and Pinecone ...")
    try:
        embeddings = GeminiEmbedding2RAGEmbeddings(
            model=EMBEDDING_MODEL,
            google_api_key=GOOGLE_API_KEY,
            output_dimensionality=EMBEDDING_DIMENSION,
        )
        pc = Pinecone(api_key=PINECONE_API_KEY)
        index = get_or_create_index(pc)
    except Exception as exc:
        print(f"❌ Could not connect to Google AI / Pinecone: {exc}")
        sys.exit(1)

    vector_store = PineconeVectorStore(index=index, embedding=embeddings)

    print(f"🚀 Upserting {len(chunks)} chunk(s) into Pinecone index '{PINECONE_INDEX_NAME}' ...")
    try:
        total_upserted = 0
        for start in range(0, len(chunks), UPSERT_BATCH_SIZE):
            batch = chunks[start : start + UPSERT_BATCH_SIZE]
            batch_ids = [make_chunk_id(doc) for doc in batch]
            vector_store.add_documents(documents=batch, ids=batch_ids)
            total_upserted += len(batch)
            print(f"   ✅ Upserted {total_upserted}/{len(chunks)} chunks")
    except Exception as exc:
        print(f"❌ Upsert failed: {exc}")
        sys.exit(1)

    print("🎉 Ingestion complete! Your knowledge base is ready to query.")


if __name__ == "__main__":
    main()
