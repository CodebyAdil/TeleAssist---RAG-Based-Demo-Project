"""
Telecom Technical Reference RAG Assistant
=========================================
A Retrieval-Augmented Generation (RAG) pipeline built with LangChain, ChromaDB,
HuggingFace embeddings, and Groq LLM.

Architecture:
    1. Load & Chunk  : PyPDFLoader + RecursiveCharacterTextSplitter
    2. Embed & Store : all-MiniLM-L6-v2 embeddings -> Chroma vector store
    3. Retrieve      : Top-k semantic similarity search
    4. Generate      : LCEL chain grounding Qwen3-32B (via Groq) in retrieved context

Usage:
    python rag_telecom_assistant.py
    python rag_telecom_assistant.py --query "What is VoLTE?" --debug
"""

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

DEFAULT_PDF_PATH = Path(__file__).parent / "telecom_guide.pdf"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "qwen/qwen3-32b"

SYSTEM_PROMPT = """\
You are a helpful telecom assistant.
Answer the question using ONLY the context provided below.
If the context does not contain enough information, say so clearly.

Context:
{context}
"""


def load_environment() -> None:
    """Load environment variables and verify GROQ_API_KEY is set."""
    load_dotenv()
    if not os.getenv("GROQ_API_KEY"):
        raise EnvironmentError(
            "GROQ_API_KEY not found. Set it in a .env file or environment variables."
        )


def load_and_chunk_pdf(
    pdf_path: Path, chunk_size: int = 600, chunk_overlap: int = 100
) -> list:
    """Load a PDF and split its pages into overlapping text chunks."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found at: {pdf_path}")

    loader = PyPDFLoader(str(pdf_path))
    pages = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " "],
    )
    chunks = splitter.split_documents(pages)
    print(f"Loaded {len(pages)} pages -> {len(chunks)} chunks.")
    return chunks


def build_vector_store(chunks: list, model_name: str = EMBEDDING_MODEL) -> Chroma:
    """Embed document chunks and store them in an in-memory Chroma vector DB."""
    print(f"Loading embedding model ({model_name})...")
    embeddings = HuggingFaceEmbeddings(model_name=model_name)

    print("Building Chroma vector store...")
    vector_store = Chroma.from_documents(chunks, embeddings)
    print(f"Vector store ready ({vector_store._collection.count()} vectors).")
    return vector_store


def format_docs(docs: list) -> str:
    """Join retrieved document chunks into a single context string."""
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


def build_rag_chain(retriever, model_name: str = LLM_MODEL):
    """Assemble the LCEL RAG chain: retriever -> prompt -> LLM -> string output."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{question}"),
    ])

    llm = ChatGroq(
        model=model_name,
        temperature=0,
        reasoning_format="parsed",
    )

    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )


def inspect_retrieval(retriever, query: str) -> None:
    """Print the retrieved chunks and their source pages for debugging."""
    docs = retriever.invoke(query)
    print(f"\n[Debug] Retrieved {len(docs)} chunks for: {query!r}")
    for i, doc in enumerate(docs, 1):
        page = doc.metadata.get("page", "?")
        print(f"{'=' * 50}\nChunk {i} (page {page})\n{'=' * 50}")
        print(doc.page_content)
    print()


def interactive_qa(chain, retriever) -> None:
    """Run an interactive streaming Q&A loop in the terminal."""
    print("\nTelecom RAG Assistant — type 'quit' to exit, or '/debug <question>' to inspect chunks.\n")
    while True:
        user_input = input("Your question: ").strip()
        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        if not user_input:
            continue

        if user_input.startswith("/debug "):
            query = user_input[len("/debug "):].strip()
            inspect_retrieval(retriever, query)
        else:
            query = user_input

        print("\nAnswer:")
        for chunk in chain.stream(query):
            print(chunk, end="", flush=True)
        print("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Telecom Technical Reference RAG Assistant")
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF_PATH, help="Path to PDF file")
    parser.add_argument("--k", type=int, default=3, help="Number of chunks to retrieve")
    parser.add_argument("--query", type=str, help="Run a single query instead of interactive mode")
    parser.add_argument("--debug", action="store_true", help="Print retrieved chunks before answering")
    args = parser.parse_args()

    load_environment()
    chunks = load_and_chunk_pdf(args.pdf)
    vector_store = build_vector_store(chunks)
    retriever = vector_store.as_retriever(search_kwargs={"k": args.k})
    chain = build_rag_chain(retriever)

    if args.query:
        if args.debug:
            inspect_retrieval(retriever, args.query)
        print(f"Q: {args.query}\n\nA: {chain.invoke(args.query)}")
    else:
        interactive_qa(chain, retriever)


if __name__ == "__main__":
    main()
