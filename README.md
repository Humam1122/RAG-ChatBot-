# PDF RAG Chatbot

A production-style Retrieval-Augmented Generation (RAG) chatbot built with Streamlit, LangChain, ChromaDB, OpenAI, and Mistral. Users can upload a PDF, index it into a persistent vector database, and ask questions grounded in the PDF content.

## Architecture

```text
.
├── app.py              # Streamlit UI, file upload, chat loop, retrieval + generation
├── create_database.py  # PDF ingestion, splitting, embedding, ChromaDB persistence
├── requirements.txt    # Python dependencies
├── .env                # API key placeholders
├── uploaded_docs/      # Created at runtime for uploaded PDFs
└── chroma_db/          # Created at runtime for persistent Chroma vector data
```

## RAG Pipeline

1. **Loading**: `PyPDFLoader` reads PDF pages into LangChain `Document` objects.
2. **Splitting**: `RecursiveCharacterTextSplitter` creates overlapping chunks with `chunk_size=1000` and `chunk_overlap=200`.
3. **Embedding**: Chunks are embedded with either OpenAI `text-embedding-3-small` or Mistral `mistral-embed`.
4. **Storage**: Embeddings and metadata are persisted in the local `chroma_db/` directory.
5. **Retrieval**: Chroma retrieves the top relevant chunks for each user query.
6. **Generation**: A chat model answers using retrieved context and conversation history.

## Setup

### 1. Create and activate a virtual environment

```bash
python -m venv .venv

# macOS/Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure API keys

Edit `.env` and replace the placeholders:

```env
OPENAI_API_KEY=your_api_key_here
MISTRAL_API_KEY=your_api_key_here
```

You only need the key for the providers you select in the app. For example, if both embedding and chat providers are set to OpenAI, only `OPENAI_API_KEY` is required.

## Run the application

```bash
streamlit run app.py
```

Then open the local Streamlit URL, upload a PDF, click **Index PDF**, and start asking questions.

## Optional: index a PDF from the command line

```bash
python create_database.py --pdf path/to/document.pdf --embedding-provider openai
```

Mistral embeddings are also supported:

```bash
python create_database.py --pdf path/to/document.pdf --embedding-provider mistral
```

## Notes for production hardening

- Use per-user/per-document Chroma collection names instead of resetting `chroma_db/` for each upload.
- Store uploaded documents in object storage, not local disk.
- Add authentication and authorization.
- Add rate limiting and request logging.
- Add file size, page count, and MIME-type validation.
- Add background jobs for large-document indexing.
- Add evaluation tests for retrieval quality and answer faithfulness.
