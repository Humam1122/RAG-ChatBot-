"""Streamlit RAG chatbot for querying an uploaded PDF.

RAG workflow implemented in this app:
1. Loading   -> User uploads a PDF; PyPDFLoader reads its pages.
2. Splitting -> RecursiveCharacterTextSplitter creates overlapping chunks.
3. Embedding -> OpenAI or Mistral embeddings convert chunks into vectors.
4. Retrieval -> Chroma retriever fetches chunks relevant to the user question.
5. Generation -> Chat model answers using retrieved context and conversation history.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal

import streamlit as st
from dotenv import load_dotenv
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.history_aware_retriever import create_history_aware_retriever
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_community.vectorstores import Chroma
from langchain_core.chat_history import BaseChatMessageHistory, InMemoryChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_mistralai import ChatMistralAI
from langchain_openai import ChatOpenAI

from create_database import (
    DEFAULT_CHROMA_DIR,
    DEFAULT_COLLECTION_NAME,
    get_embeddings,
    index_pdf,
)

# Load API keys and other config from .env.
load_dotenv()

UPLOAD_DIR = Path("uploaded_docs")
UPLOAD_DIR.mkdir(exist_ok=True)
INDEX_METADATA_PATH = Path(DEFAULT_CHROMA_DIR) / "index_metadata.json"

ChatProvider = Literal["openai", "mistral", "groq"]
EmbeddingProvider = Literal["openai", "mistral", "local"]


st.set_page_config(
    page_title="PDF RAG Chatbot",
    page_icon="📄",
    layout="wide",
)


def load_index_metadata() -> dict:
    """Load metadata for an existing Chroma index, if available."""
    if not INDEX_METADATA_PATH.exists():
        return {}
    try:
        return json.loads(INDEX_METADATA_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def validate_key(provider: str, key_name: str) -> bool:
    """Check whether a real API key is available for the selected provider."""
    if provider == "local":
        return True
    value = os.getenv(key_name)
    if not value or value == "your_api_key_here":
        st.error(f"{provider} requires `{key_name}`. Add it to your `.env` file and restart Streamlit.")
        return False
    return True


def get_chat_model(provider: ChatProvider = "openai"):
    """Generation: create the LLM used to answer questions."""
    if provider == "groq":
        if not validate_key("Groq", "GROQ_API_KEY"):
            st.stop()
        from langchain_groq import ChatGroq
        return ChatGroq(model="llama-3.3-70b-versatile", temperature=0.1)

    if provider == "mistral":
        if not validate_key("Mistral", "MISTRAL_API_KEY"):
            st.stop()
        return ChatMistralAI(model="mistral-large-latest", temperature=0.1)

    if not validate_key("OpenAI", "OPENAI_API_KEY"):
        st.stop()
    return ChatOpenAI(model="gpt-4o-mini", temperature=0.1)


def load_vector_store(embedding_provider: EmbeddingProvider) -> Chroma:
    """Load the persisted Chroma vector store from disk."""
    embeddings = get_embeddings(embedding_provider)
    return Chroma(
        persist_directory=DEFAULT_CHROMA_DIR,
        embedding_function=embeddings,
        collection_name=DEFAULT_COLLECTION_NAME,
    )


def format_sources(docs) -> str:
    """Create a compact source list from retrieved document metadata."""
    if not docs:
        return ""

    lines = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "uploaded PDF")
        page = doc.metadata.get("page")
        page_label = f", page {page + 1}" if isinstance(page, int) else ""
        snippet = doc.page_content[:220].replace("\n", " ")
        lines.append(f"{i}. `{Path(source).name}`{page_label}: {snippet}...")
    return "\n".join(lines)


def build_rag_chain(chat_provider: ChatProvider, embedding_provider: EmbeddingProvider):
    """Retrieval + Generation: create a history-aware RAG chain.

    The history-aware retriever rewrites follow-up questions into standalone questions,
    improving retrieval when the user asks things like "what about the second point?".
    """
    llm = get_chat_model(chat_provider)
    vector_store = load_vector_store(embedding_provider)

    # Retriever: fetch top-k chunks related to the user's question.
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})

    contextualize_q_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Given a chat history and the latest user question, rewrite the latest "
                "question as a standalone question. Do not answer it; only reformulate it "
                "if needed, otherwise return it as-is.",
            ),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )

    history_aware_retriever = create_history_aware_retriever(
        llm,
        retriever,
        contextualize_q_prompt,
    )

    qa_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful assistant answering questions about an uploaded PDF. "
                "Use ONLY the retrieved context below to answer. If the answer is not in "
                "the context, say you do not know based on the document. Be concise, cite "
                "page numbers when metadata is available, and avoid making unsupported claims.\n\n"
                "Retrieved context:\n{context}",
            ),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )

    document_chain = create_stuff_documents_chain(llm, qa_prompt)
    retrieval_chain = create_retrieval_chain(history_aware_retriever, document_chain)
    return retrieval_chain


def get_session_history(session_id: str) -> BaseChatMessageHistory:
    """Return the LangChain message history stored in Streamlit session state."""
    if "langchain_histories" not in st.session_state:
        st.session_state.langchain_histories = {}

    if session_id not in st.session_state.langchain_histories:
        st.session_state.langchain_histories[session_id] = InMemoryChatMessageHistory()

    return st.session_state.langchain_histories[session_id]


def reset_chat() -> None:
    """Clear Streamlit and LangChain chat state."""
    st.session_state.messages = []
    st.session_state.langchain_histories = {}


# ----------------------------- UI -----------------------------------------

st.title("📄 Production-Style RAG Chatbot")
st.caption("Upload a PDF, index it into ChromaDB, then ask questions grounded in the document.")

# Check which keys are configured
has_openai = os.getenv("OPENAI_API_KEY") not in (None, "your_api_key_here", "")
has_mistral = os.getenv("MISTRAL_API_KEY") not in (None, "your_api_key_here", "")
has_groq = os.getenv("GROQ_API_KEY") not in (None, "your_api_key_here", "")

fallback_chat_provider = "openai"
if has_groq:
    fallback_chat_provider = "groq"
elif has_mistral:
    fallback_chat_provider = "mistral"

fallback_embedding_provider = "local"

# Initialize Streamlit state. If an index already exists from a previous run, use
# index_metadata.json to remember the file name and embedding provider.
index_metadata = load_index_metadata()
if "messages" not in st.session_state:
    st.session_state.messages = []
if "is_indexed" not in st.session_state:
    st.session_state.is_indexed = Path(DEFAULT_CHROMA_DIR).exists()
if "indexed_file" not in st.session_state:
    indexed_source = index_metadata.get("pdf_path")
    st.session_state.indexed_file = Path(indexed_source).name if indexed_source else None
if "index_embedding_provider" not in st.session_state:
    metadata_provider = index_metadata.get("embedding_provider")
    st.session_state.index_embedding_provider = (
        metadata_provider if metadata_provider in {"openai", "mistral", "local"} else None
    )

with st.sidebar:
    st.header("Configuration")

    embedding_options = ["local", "openai", "mistral"]
    default_embedding = st.session_state.index_embedding_provider or fallback_embedding_provider
    embedding_provider: EmbeddingProvider = st.selectbox(
        "Embedding provider",
        options=embedding_options,
        index=embedding_options.index(default_embedding),
        help="Provider used to create vector embeddings for PDF chunks.",
    )

    if (
        st.session_state.is_indexed
        and st.session_state.index_embedding_provider
        and embedding_provider != st.session_state.index_embedding_provider
    ):
        st.warning(
            f"Current index was embedded with `{st.session_state.index_embedding_provider}`. "
            "Click **Index PDF** to rebuild it with the newly selected provider."
        )

    chat_options = ["groq", "openai", "mistral"]
    chat_provider: ChatProvider = st.selectbox(
        "Chat model provider",
        options=chat_options,
        index=chat_options.index(fallback_chat_provider),
        help="Provider used for response generation.",
    )

    uploaded_pdf = st.file_uploader("Upload a PDF", type=["pdf"])
    index_button = st.button("Index PDF", type="primary", disabled=uploaded_pdf is None)

    if st.button("Reset chat"):
        reset_chat()
        st.success("Chat history cleared.")

    st.divider()
    st.markdown(
        """
        **Pipeline**
        1. Load PDF with `PyPDFLoader`
        2. Split text into overlapping chunks
        3. Embed chunks
        4. Save vectors in `chroma_db/`
        5. Retrieve relevant chunks for each question
        6. Generate grounded answers
        """
    )

# Save and index uploaded PDF when the user clicks the button.
if index_button and uploaded_pdf is not None:
    pdf_path = UPLOAD_DIR / uploaded_pdf.name
    pdf_path.write_bytes(uploaded_pdf.getbuffer())

    with st.status("Indexing PDF...", expanded=True) as status:
        try:
            st.write("Loading PDF pages...")
            st.write("Splitting into overlapping chunks...")
            st.write("Embedding chunks and persisting to ChromaDB...")

            result = index_pdf(
                pdf_path=pdf_path,
                persist_directory=DEFAULT_CHROMA_DIR,
                collection_name=DEFAULT_COLLECTION_NAME,
                embedding_provider=embedding_provider,
                chunk_size=1000,
                chunk_overlap=200,
                reset=True,
            )

            st.session_state.is_indexed = True
            st.session_state.indexed_file = uploaded_pdf.name
            st.session_state.index_embedding_provider = result["embedding_provider"]
            reset_chat()

            status.update(label="Indexing complete", state="complete")
            st.success(
                f"Indexed `{uploaded_pdf.name}`: "
                f"{result['pages_loaded']} pages, {result['chunks_created']} chunks."
            )
        except Exception as exc:
            st.session_state.is_indexed = False
            status.update(label="Indexing failed", state="error")
            st.exception(exc)

if st.session_state.indexed_file:
    provider_note = st.session_state.index_embedding_provider or "unknown provider"
    st.info(
        f"Current indexed document: `{st.session_state.indexed_file}` "
        f"(embeddings: `{provider_note}`)."
    )
elif st.session_state.is_indexed:
    st.info("A ChromaDB index already exists in `chroma_db/`. Upload and index a PDF to replace it.")
else:
    st.warning("Upload and index a PDF before asking questions.")

# Display existing messages.
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Sources"):
                st.markdown(message["sources"])

user_question = st.chat_input(
    "Ask a question about the uploaded PDF...",
    disabled=not st.session_state.is_indexed,
)

if user_question:
    st.session_state.messages.append({"role": "user", "content": user_question})
    with st.chat_message("user"):
        st.markdown(user_question)

    try:
        # Query using the same embedding provider that created the index. Mixing
        # providers can cause vector dimension mismatches and poor retrieval.
        active_embedding_provider = st.session_state.index_embedding_provider or embedding_provider
        rag_chain = build_rag_chain(chat_provider, active_embedding_provider)

        # RunnableWithMessageHistory keeps conversational context across turns.
        conversational_rag_chain = RunnableWithMessageHistory(
            rag_chain,
            get_session_history,
            input_messages_key="input",
            history_messages_key="chat_history",
            output_messages_key="answer",
        )

        with st.chat_message("assistant"):
            with st.spinner("Retrieving relevant chunks and generating an answer..."):
                response = conversational_rag_chain.invoke(
                    {"input": user_question},
                    config={"configurable": {"session_id": "pdf_rag_session"}},
                )

                answer = response.get("answer", "I could not generate an answer.")
                context_docs = response.get("context", [])
                sources = format_sources(context_docs)

                st.markdown(answer)
                if sources:
                    with st.expander("Sources"):
                        st.markdown(sources)

        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )

    except Exception as exc:
        st.error("Something went wrong while answering the question.")
        st.exception(exc)
