import chromadb
import pdfplumber
from anthropic import Anthropic
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()

DOCUMENTS_PATH = "webapp/documents"
CHROMA_PATH = "webapp/chroma_db"

anthropic_client = Anthropic()
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = chroma_client.get_or_create_collection(name="webapp_docs")

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    """
    Divides the text into chunks of the specified size, removing empty lines.
    """
    text = "\n".join(line for line in text.splitlines() if line.strip())
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start += chunk_size - overlap
    return [c for c in chunks if len(c) > 50]

def index_document(filepath: str, filename: str) -> int:
    """
    Removes the existing chunks from the collection and indexes the new document.
    """
    existing = collection.get(where={"source": filename})
    if existing["ids"]:
        collection.delete(ids=existing["ids"])

    if filepath.endswith(".pdf"):
        with pdfplumber.open(filepath) as pdf:
            text = "\n".join(
                page.extract_text() or "" 
                for page in pdf.pages
            )
    else:
        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read()

    chunks = chunk_text(text)
    embeddings = embedding_model.encode(chunks).tolist()

    collection.add(
        documents=chunks,
        embeddings=embeddings,
        ids=[f"{filename}_chunk_{i}" for i in range(len(chunks))],
        metadatas=[{"source": filename} for _ in chunks]
    )
    return len(chunks)

def get_documents() -> list[str]:
    """
    Returns a list of unique document names in the collection.
    """
    results = collection.get()
    sources = set()
    for meta in results["metadatas"]:
        if meta:
            sources.add(meta.get("source", "unknown"))
    return list(sources)

def delete_document(filename: str):
    """
    delete existing chunks from the collection
    """
    existing = collection.get(where={"source": filename})
    if existing["ids"]:
        collection.delete(ids=existing["ids"])


def expand_query(query: str) -> str:
    """
    Remake the query into keywords for semantic search.
    """
    response = anthropic_client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=100,
        temperature=0.0,
        system="Riformula la domanda come keyword tecniche separate da spazi per ricerca semantica. Solo keyword, niente altro.",
        messages=[{"role": "user", "content": query}]
    )
    return response.content[0].text.strip()

def rag_chat(query: str, history: list[dict]) -> dict:

    expanded = expand_query(query)
    query_embedding = embedding_model.encode([expanded]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=3,
        include=["documents", "metadatas"]
    )

    chunks = results["documents"][0]
    metadatas = results["metadatas"][0]

    sources = list(set(
        meta.get("source", "unknown")
        for meta in metadatas if meta
    ))

    context = "\n\n---\n\n".join(
        f"[{meta.get('source', 'unknown')}]\n{chunk}"
        for chunk, meta in zip(chunks, metadatas)
    )

    messages = history + [{
        "role": "user",
        "content": f"Contesto:\n{context}\n\nDomanda: {query}"
    }]

    response = anthropic_client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=1024,
        system="Sei un assistente che risponde basandosi sul contesto fornito. "
                "Se la risposta non è nel contesto dillo esplicitamente. "
                "Rispondi nella stessa lingua della domanda. "
                "Usa testo semplice senza markdown.",
        messages=messages
    )

    return {
        "answer": response.content[0].text,
        "sources": sources
    }