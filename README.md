# FinTrust Mortgage Loans — Grounded Streamlit RAG Chatbot

A Streamlit-based Retrieval-Augmented Generation (RAG) chatbot for the **FinTech — Residential Mortgage Loans** domain.

## Stack
- **UI:** Streamlit
- **Embeddings:** OpenAI `text-embedding-3-small`
- **Vector Store:** FAISS (`faiss-cpu`)
- **LLM:** DeepSeek `deepseek-chat`
- **Knowledge Base:** Hardcoded 3-page *FinTrust Digital Mortgage Lending Policy & Underwriting Guide (v2026.4)* with an interactive **Source Document Viewer** and per-answer **Retrieved Chunk Inspector** for grounding verification.

## Run Locally
1. Create a `.env` file (or `.streamlit/secrets.toml`) with:
   ```toml
   OPENAI_API_KEY = "sk-..."
   DEEPSEEK_API_KEY = "sk-..."
   ```
2. Install dependencies and launch Streamlit:
   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```

## Deploy to Streamlit Community Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Select the repository, branch (`main`), and main file path (`app.py`).
4. Open **Advanced settings → Secrets** and add:
   ```toml
   OPENAI_API_KEY = "sk-..."
   DEEPSEEK_API_KEY = "sk-..."
   ```
5. Click **Deploy**.
