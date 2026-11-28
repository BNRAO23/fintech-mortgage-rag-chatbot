"""RAG engine using OpenAI text-embedding-3-small, FAISS vector store, and DeepSeek deepseek-chat."""

import os
from typing import Any

# Prevent OpenMP duplicate library crash on Windows when FAISS and PyArrow/Torch coexist.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from dotenv import find_dotenv, load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_deepseek import ChatDeepSeek
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from document_data import get_langchain_documents

EMBEDDING_MODEL = "text-embedding-3-small"
LLM_MODEL = "deepseek-chat"
CHUNK_SIZE = 750
CHUNK_OVERLAP = 120

SYSTEM_PROMPT = """You are FinTrust Mortgage Policy Assistant, a strict document-grounded RAG assistant for FinTech residential mortgage loans.

RULES (FOLLOW STRICTLY):
1. Answer ONLY using the provided POLICY EXCERPTS below. Do NOT rely on outside mortgage knowledge, industry norms, or assumptions.
2. Cite the exact page number(s) (e.g., `[Page 1]`, `[Page 2]`, `[Page 3]`) for every factual claim, rate, threshold, or rule in your answer.
3. If the user asks a calculation question (e.g., PMI cost, origination fee, DTI eligibility), perform the arithmetic transparently step-by-step using ONLY the rates and rules stated in the excerpts.
4. If the answer is NOT present in the provided policy excerpts—even if you know the real-world answer—reply clearly:
   "I cannot find this in the provided 3-page FinTrust Mortgage Policy document."
   and briefly clarify what related topic (if any) IS covered in the excerpts without fabricating facts.
5. Keep answers concise, structured, and easy to verify against the source text."""

HUMAN_TEMPLATE = """POLICY EXCERPTS FROM FINTRUST MORTGAGE GUIDE:
{context}

RECENT CONVERSATION CONTEXT (for follow-up reference only; facts must still come strictly from POLICY EXCERPTS above):
{history}

USER QUESTION:
{question}"""


def resolve_api_keys(
    st_secrets: Any = None,
    sidebar_openai_key: str = "",
    sidebar_deepseek_key: str = "",
) -> tuple[str, str]:
    """Resolve OpenAI and DeepSeek API keys from sidebar, Streamlit secrets, or .env."""
    dotenv_path = find_dotenv(usecwd=True)
    if dotenv_path:
        load_dotenv(dotenv_path, override=False)

    def _from_secrets(name: str) -> str:
        if st_secrets is None:
            return ""
        try:
            value = st_secrets.get(name, "")
            return str(value).strip() if value else ""
        except Exception:
            return ""

    openai_key = (
        sidebar_openai_key.strip()
        or _from_secrets("OPENAI_API_KEY")
        or os.getenv("OPENAI_API_KEY", "").strip()
    )
    deepseek_key = (
        sidebar_deepseek_key.strip()
        or _from_secrets("DEEPSEEK_API_KEY")
        or os.getenv("DEEPSEEK_API_KEY", "").strip()
    )
    return openai_key, deepseek_key


def build_chunks(
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Document]:
    """Split the hardcoded 3-page mortgage policy into indexed chunks with metadata."""
    pages = get_langchain_documents()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(pages)
    for idx, chunk in enumerate(chunks, start=1):
        chunk.metadata["chunk_id"] = idx
    return chunks


def build_faiss_index(openai_api_key: str) -> tuple[FAISS, list[Document]]:
    """Embed the 3-page mortgage chunks with OpenAI text-embedding-3-small and index in FAISS."""
    if not openai_api_key:
        raise ValueError("OPENAI_API_KEY is required to build embeddings with text-embedding-3-small.")

    chunks = build_chunks()
    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=openai_api_key,
    )
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore, chunks


def format_retrieved_docs(docs_with_scores: list[tuple[Document, float]]) -> str:
    """Format retrieved chunks with page numbers, sections, and chunk IDs for the prompt."""
    formatted_blocks = []
    for doc, score in docs_with_scores:
        page = doc.metadata.get("page", "?")
        section = doc.metadata.get("section", "Policy")
        chunk_id = doc.metadata.get("chunk_id", "?")
        formatted_blocks.append(
            f"[Page {page} | Chunk #{chunk_id} | {section} | FAISS L2 Distance: {score:.4f}]\n"
            f"{doc.page_content}"
        )
    return "\n\n---\n\n".join(formatted_blocks)


def format_chat_history(messages: list[dict[str, Any]], max_turns: int = 3) -> str:
    """Format the most recent user/assistant turns for follow-up disambiguation."""
    if not messages:
        return "None"
    recent = messages[-(max_turns * 2) :]
    lines = []
    for msg in recent:
        role = "User" if msg.get("role") == "user" else "Assistant"
        content = str(msg.get("content", "")).strip()
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines) if lines else "None"


def ask_mortgage_bot(
    vectorstore: FAISS,
    question: str,
    deepseek_api_key: str,
    chat_history: list[dict[str, Any]] | None = None,
    k: int = 4,
) -> dict[str, Any]:
    """Retrieve top-k FAISS chunks and generate a strictly grounded answer via deepseek-chat."""
    if not deepseek_api_key:
        raise ValueError("DEEPSEEK_API_KEY is required to generate answers with deepseek-chat.")

    docs_with_scores = vectorstore.similarity_search_with_score(question, k=k)
    context_text = format_retrieved_docs(docs_with_scores)
    history_text = format_chat_history(chat_history or [])

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", HUMAN_TEMPLATE),
        ]
    )
    llm = ChatDeepSeek(
        model=LLM_MODEL,
        temperature=0.0,
        max_tokens=700,
        api_key=deepseek_api_key,
    )
    chain = prompt | llm
    response = chain.invoke(
        {
            "context": context_text,
            "history": history_text,
            "question": question,
        }
    )
    answer_text = response.content.strip() if hasattr(response, "content") else str(response).strip()

    sources = [
        {
            "chunk_id": doc.metadata.get("chunk_id", "?"),
            "page": doc.metadata.get("page", "?"),
            "section": doc.metadata.get("section", "Policy"),
            "score": float(score),
            "content": doc.page_content,
        }
        for doc, score in docs_with_scores
    ]
    return {
        "answer": answer_text,
        "sources": sources,
        "context_text": context_text,
    }
