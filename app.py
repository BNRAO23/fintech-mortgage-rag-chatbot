"""Streamlit RAG Chatbot for FinTech Mortgage Loans (OpenAI embeddings + FAISS + DeepSeek)."""

import html
import re

import streamlit as st

from document_data import (
    DOCUMENT_DOMAIN,
    DOCUMENT_NMLS,
    DOCUMENT_TITLE,
    MORTGAGE_POLICY_PAGES,
)
from rag_engine import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL,
    LLM_MODEL,
    ask_mortgage_bot,
    build_faiss_index,
    resolve_api_keys,
)

st.set_page_config(
    page_title="FinTrust Mortgage RAG Chatbot",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

SAMPLE_QUESTIONS = [
    "Can a borrower with a 745 FICO, 46% DTI, and 7 months reserves qualify if their rent went up 12%?",
    "How much monthly PMI would a borrower pay on a $400,000 loan at 90% LTV with a 710 credit score?",
    "What happens to the $4,500 First-Time Homebuyer Closing Grant if I sell the home after 24 months?",
    "When can I waive the appraisal using an AVM, and when is a Full Interior URAR Appraisal required?",
    "Does the 3-business-day Right of Rescission apply to a home purchase, and is there a prepayment penalty?",
    "Do you offer commercial warehouse loans or accept cryptocurrency as down payment collateral?",
]


@st.cache_resource(show_spinner="Indexing 3-page Mortgage Policy into FAISS with OpenAI text-embedding-3-small...")
def get_cached_vectorstore(openai_api_key: str):
    """Build and cache the FAISS vector index once per OpenAI API key."""
    return build_faiss_index(openai_api_key)


def highlight_keyword(text: str, keyword: str) -> str:
    """Safely HTML-escape text and highlight search matches for document inspection."""
    escaped = html.escape(text)
    cleaned = keyword.strip()
    if not cleaned:
        return escaped.replace("\n", "<br>")
    pattern = re.compile(re.escape(html.escape(cleaned)), re.IGNORECASE)
    highlighted = pattern.sub(
        lambda m: f"<mark style='background-color:#fde047;color:#111827;padding:0 2px;border-radius:3px;'>{m.group(0)}</mark>",
        escaped,
    )
    return highlighted.replace("\n", "<br>")


def render_sources_expander(sources: list[dict]):
    """Render retrieved FAISS chunks so the user can verify answer grounding."""
    if not sources:
        return
    pages_cited = sorted({f"Page {s['page']}" for s in sources})
    label = f"🔍 Verify Grounding — {len(sources)} Retrieved FAISS Chunks ({', '.join(pages_cited)})"
    with st.expander(label, expanded=False):
        st.caption(
            "These exact chunks were retrieved from the FAISS vector index using OpenAI "
            f"`{EMBEDDING_MODEL}` and passed to `{LLM_MODEL}`. Lower L2 distance = closer semantic match."
        )
        for s in sources:
            st.markdown(
                f"**Page {s['page']}** • Chunk `#{s['chunk_id']}` • *{s['section']}* "
                f"• L2 Distance: `{s['score']:.4f}`"
            )
            st.code(s["content"], language=None)


def init_session_state():
    """Initialize chat history and UI state."""
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Hello! I am the **FinTrust Digital Mortgage Policy Assistant**.\n\n"
                    "I answer questions **strictly based on our hardcoded 3-page FinTech Mortgage Lending Policy** "
                    "(indexed in FAISS with `text-embedding-3-small` and answered by `deepseek-chat`).\n\n"
                    "Ask a question below, pick a sample question from the sidebar, or open the "
                    "**Source Document Viewer** tab to verify every answer line-by-line."
                ),
                "sources": [],
            }
        ]
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None


init_session_state()

# --- Sidebar ---
with st.sidebar:
    st.markdown("### 🏦 FinTech • Mortgage Loans")
    st.caption(DOCUMENT_TITLE)

    st.divider()
    st.markdown("#### ⚙️ Model & Vector Stack")
    st.markdown(
        f"- **Embeddings:** `{EMBEDDING_MODEL}` (OpenAI)\n"
        f"- **LLM:** `{LLM_MODEL}` (DeepSeek)\n"
        f"- **Vector DB:** `FAISS` (in-memory)\n"
        f"- **Chunking:** `{CHUNK_SIZE}` chars / `{CHUNK_OVERLAP}` overlap"
    )

    st.divider()
    st.markdown("#### 🔑 API Configuration")
    env_openai, env_deepseek = resolve_api_keys(st_secrets=st.secrets)

    sidebar_openai = ""
    sidebar_deepseek = ""
    if env_openai:
        st.success("OpenAI Key loaded (Secrets / .env)", icon="✅")
    else:
        sidebar_openai = st.text_input(
            "OPENAI_API_KEY",
            type="password",
            placeholder="sk-...",
            help="Used for OpenAI text-embedding-3-small embeddings.",
        )

    if env_deepseek:
        st.success("DeepSeek Key loaded (Secrets / .env)", icon="✅")
    else:
        sidebar_deepseek = st.text_input(
            "DEEPSEEK_API_KEY",
            type="password",
            placeholder="sk-...",
            help="Used for deepseek-chat answer generation.",
        )

    openai_key, deepseek_key = resolve_api_keys(
        st_secrets=st.secrets,
        sidebar_openai_key=sidebar_openai,
        sidebar_deepseek_key=sidebar_deepseek,
    )

    st.divider()
    top_k = st.slider(
        "Retrieved chunks (Top-K)",
        min_value=2,
        max_value=8,
        value=4,
        help="Number of top matching FAISS chunks supplied as context to deepseek-chat.",
    )

    st.divider()
    st.markdown("#### 💡 Interesting Questions to Try")
    for idx, q in enumerate(SAMPLE_QUESTIONS):
        tag = "🚫 Out-of-scope test" if idx == len(SAMPLE_QUESTIONS) - 1 else f"Q{idx + 1}"
        if st.button(f"{tag}: {q[:62]}...", key=f"sample_q_{idx}", use_container_width=True, help=q):
            st.session_state.pending_question = q

    st.divider()
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = [st.session_state.messages[0]]
        st.session_state.pending_question = None
        st.rerun()

# --- Main Header ---
st.title("🏦 FinTrust Mortgage Loans — Grounded RAG Chatbot")
st.caption(f"{DOCUMENT_DOMAIN} • {DOCUMENT_NMLS}")

# Build FAISS index if OpenAI key is available
vectorstore = None
indexed_chunks = []
index_error = None

if openai_key:
    try:
        vectorstore, indexed_chunks = get_cached_vectorstore(openai_key)
    except Exception as exc:
        index_error = str(exc)

# --- Two-tab Workspace: Chat + Full Document Viewer ---
tab_chat, tab_doc = st.tabs(
    [
        "💬 Mortgage RAG Chatbot",
        f"📄 Source Document Viewer (3 Pages • {len(indexed_chunks) if indexed_chunks else '?'} FAISS Chunks)",
    ]
)

with tab_chat:
    if not openai_key or not deepseek_key:
        st.warning(
            "Please configure both `OPENAI_API_KEY` and `DEEPSEEK_API_KEY` in `.streamlit/secrets.toml` "
            "(Streamlit Cloud **App Settings → Secrets**), `.env` (local), or in the sidebar to start chatting."
        )
    elif index_error:
        st.error(f"Failed to build FAISS index with `{EMBEDDING_MODEL}`: {index_error}")
    else:
        st.info(
            f"FAISS knowledge base ready: **{len(MORTGAGE_POLICY_PAGES)} pages** indexed into "
            f"**{len(indexed_chunks)} semantic chunks**. Ask anything covered in the policy—or test out-of-scope questions!",
            icon="📚",
        )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                render_sources_expander(msg["sources"])

    user_input = st.chat_input("Ask a question about FinTrust Mortgage Loans...")
    active_question = user_input or st.session_state.pending_question
    if st.session_state.pending_question:
        st.session_state.pending_question = None

    if active_question:
        if not openai_key or not deepseek_key:
            st.error("Both `OPENAI_API_KEY` and `DEEPSEEK_API_KEY` are required before submitting a question.")
        elif vectorstore is None:
            st.error("FAISS vector index is not ready. Please check your `OPENAI_API_KEY`.")
        else:
            st.session_state.messages.append({"role": "user", "content": active_question})
            with st.chat_message("user"):
                st.markdown(active_question)

            with st.chat_message("assistant"):
                with st.spinner("Retrieving FAISS context and querying deepseek-chat..."):
                    try:
                        result = ask_mortgage_bot(
                            vectorstore=vectorstore,
                            question=active_question,
                            deepseek_api_key=deepseek_key,
                            chat_history=st.session_state.messages[:-1],
                            k=top_k,
                        )
                        answer_text = result["answer"]
                        sources = result["sources"]
                        st.markdown(answer_text)
                        render_sources_expander(sources)
                        st.session_state.messages.append(
                            {
                                "role": "assistant",
                                "content": answer_text,
                                "sources": sources,
                            }
                        )
                    except Exception as exc:
                        err_msg = f"Error generating response: {exc}"
                        st.error(err_msg)
                        st.session_state.messages.append(
                            {
                                "role": "assistant",
                                "content": err_msg,
                                "sources": [],
                            }
                        )

with tab_doc:
    st.subheader("📄 Hardcoded 3-Page Mortgage Policy Document")
    st.markdown(
        "Use this viewer to inspect the exact text indexed into FAISS and verify that every bot answer "
        "is **100% grounded** in the source document."
    )

    col_filter, col_search = st.columns([1, 2])
    with col_filter:
        page_filter = st.selectbox(
            "Filter by page",
            options=["All Pages", "Page 1", "Page 2", "Page 3"],
            index=0,
        )
    with col_search:
        search_term = st.text_input(
            "Search & highlight text in document",
            placeholder="Try: PMI, 48%, AVM, rescission, recast, Clawback...",
        )

    pages_to_show = [
        p
        for p in MORTGAGE_POLICY_PAGES
        if page_filter == "All Pages" or f"Page {p['page_number']}" == page_filter
    ]

    for page in pages_to_show:
        match_count = 0
        if search_term.strip():
            match_count = len(re.findall(re.escape(search_term.strip()), page["content"], re.IGNORECASE))
        badge = f" — {match_count} match(es)" if search_term.strip() else ""
        with st.expander(f"Page {page['page_number']}: {page['title']}{badge}", expanded=True):
            rendered_html = highlight_keyword(page["content"], search_term)
            st.markdown(
                f"<div style='font-family: ui-monospace, SFMono-Regular, Menlo, monospace; "
                f"font-size: 0.88rem; line-height: 1.55; padding: 14px; border-radius: 8px; "
                f"border: 1px solid rgba(128,128,128,0.28); background-color: rgba(128,128,128,0.06);'>"
                f"{rendered_html}</div>",
                unsafe_allow_html=True,
            )

    if indexed_chunks:
        st.divider()
        with st.expander(f"🧩 FAISS Chunk Inspector ({len(indexed_chunks)} chunks indexed)", expanded=False):
            st.caption(
                f"Document split with `RecursiveCharacterTextSplitter(chunk_size={CHUNK_SIZE}, chunk_overlap={CHUNK_OVERLAP})`."
            )
            for chunk in indexed_chunks:
                cid = chunk.metadata.get("chunk_id", "?")
                pg = chunk.metadata.get("page", "?")
                sec = chunk.metadata.get("section", "")
                st.markdown(f"**Chunk #{cid}** • Page {pg} • *{sec}* ({len(chunk.page_content)} chars)")
                st.code(chunk.page_content, language=None)
