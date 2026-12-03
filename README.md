# Telecom Technical Reference RAG Assistant

A Retrieval-Augmented Generation (RAG) application built with **LangChain**, **ChromaDB**, **HuggingFace Embeddings**, and **Groq (Qwen3-32B)** to answer questions grounded in a private PDF document (`telecom_guide.pdf`).

## Architecture

```text
PDF Document ──► PyPDFLoader ──► RecursiveCharacterTextSplitter (chunks)
                                              │
                                              ▼
                                 all-MiniLM-L6-v2 Embeddings
                                              │
                                              ▼
User Query ──► Similarity Search ──► Chroma Vector Store (top-k chunks)
                                              │
                                              ▼
                                 LCEL Prompt + Qwen3-32B (Groq) ──► Grounded Answer
```

## Key Features
- **Document Chunking:** Splits PDF pages into overlapping chunks (`chunk_size=600`, `chunk_overlap=100`) to preserve context across boundaries.
- **Semantic Retrieval:** Uses `sentence-transformers/all-MiniLM-L6-v2` embeddings with an in-memory Chroma vector store.
- **Hallucination Guardrails:** System prompt instructs the LLM to answer *only* using retrieved context.
- **Interactive & CLI Modes:** Supports streaming terminal Q&A, single-query execution, and retrieval debugging (`/debug` or `--debug`) to inspect retrieved chunks and source pages.

## Setup

1. **Install dependencies:**
   ```bash
   pip install langchain langchain-community langchain-chroma langchain-groq langchain-huggingface pypdf sentence-transformers python-dotenv
   ```

2. **Configure your Groq API key:**
   Create a `.env` file in this directory:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```

## Usage

**Interactive Q&A mode:**
```bash
python rag_telecom_assistant.py
```
Inside interactive mode, prefix any question with `/debug ` to inspect the retrieved chunks before the answer is generated.

**Single query mode:**
```bash
python rag_telecom_assistant.py --query "What is VoLTE and how does it improve call quality?"
```

**With retrieval debugging:**
```bash
python rag_telecom_assistant.py --query "What is SIM swap fraud?" --debug --k 3
```

## Example Questions
- *"What is the difference between 4G and 5G?"*
- *"How do I fix a SIM card that is not being detected?"*
- *"What is SIM swap fraud and how can I protect myself?"*
- *"How does international roaming work and what charges should I expect?"*
