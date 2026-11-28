# 💬 Customer Support RAG Chatbot

A free-tier, production-ready Retrieval-Augmented Generation (RAG) chatbot
built with **LangChain**, **Google Gemini**, and a **Pinecone Serverless**
vector index — deployed on **Streamlit Community Cloud**.

The bot answers customer questions strictly from your own PDF
documentation, and politely declines to answer when the information isn't
in the knowledge base (to avoid hallucinations).

> **A note on model choice:** Gemini 2.5 Flash and text-embedding-004 —
> the models originally planned for this project — were both retired by
> Google during 2026. This build uses their current replacements instead:
> **Gemini 3.8 Flash** for chat, and **Gemini Embedding 2** (truncated to
> 768 dimensions) for embeddings. The Embedding 2 integration uses Google's documented
> asymmetric RAG text prefixes rather than the legacy `task_type` parameter.
> Both models are defined as single constants near
> the top of `app.py` and `ingest.py`, so swapping in whatever Google ships
> next is a one-line change in each file. All the package versions below
> were installed and tested together — see the comments in
> `requirements.txt` for two dependency traps worth knowing about.

---

## 0. Requirements

- Python **3.10 or newer**
- Git and a GitHub account

## 1. Accounts you'll need (all have free tiers)

| Service | What it's for | Sign up |
|---|---|---|
| **Google AI Studio** | Free Gemini API key (chat model + embeddings) | https://aistudio.google.com/app/apikey |
| **Pinecone** | Free Serverless vector database | https://app.pinecone.io/ |
| **Streamlit Community Cloud** | Free hosting for the chatbot | https://share.streamlit.io/ |
| **GitHub** | Hosts your code so Streamlit Cloud can deploy it | https://github.com/ |

---

## 2. Create your Pinecone index

You don't have to create it manually — `ingest.py` creates it automatically
the first time you run it, using the settings below. Manual creation is
only useful if you want to double-check the config first:

| Setting | Value |
|---|---|
| **Name** | e.g. `customer-support-bot` (must match `PINECONE_INDEX_NAME`) |
| **Dimension** | `768` |
| **Metric** | `cosine` |
| **Type** | Serverless |
| **Cloud / Region** | AWS `us-east-1` (free-tier eligible) |

---

## 3. Local installation

```bash
# 1. Clone your repository
git clone https://github.com/Isyakuahmad/customer-support-rag-chatbot.git
cd customer-support-rag-chatbot

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate      # on Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Set your local secrets

Copy the template with `cp .env.example .env` (on Windows: `copy .env.example .env`)
and fill in your real values. `.env` is already excluded by `.gitignore`, so it
will never be committed. It should look like this:

```env
GOOGLE_API_KEY=your_google_ai_studio_api_key
PINECONE_API_KEY=your_pinecone_api_key
PINECONE_INDEX_NAME=customer-support-bot
```

> Get `GOOGLE_API_KEY` from https://aistudio.google.com/app/apikey and
> `PINECONE_API_KEY` from the API Keys page in the Pinecone console. Paste
> the real values only into this local file (or Streamlit Cloud's Secrets
> panel in Section 6) — never into code, and never into a chat with an AI
> assistant, since that's not a secure place to store them.

### Add your knowledge base

1. Create a `data/` folder in the project root.
2. Drop in the PDF file(s) you want the bot to learn from (FAQs, manuals,
   policies, etc.).

### Run ingestion

This reads your PDFs, chunks them, embeds them, and upserts them into
Pinecone. Run it **once**, and again any time you update your PDFs —
re-running it on unchanged PDFs overwrites the same vectors instead of
duplicating them:

```bash
python ingest.py
```

You should see progress logs like:

```
📂 Loading PDFs from ./data/ ...
   • policies.pdf: 12 page(s)
✅ Loaded 12 page(s) from 1 PDF source file(s).
✂️  Splitting into chunks (size=1000, overlap=150) ...
✅ Created 34 text chunk(s).
🔑 Connecting to Google Generative AI and Pinecone ...
🆕 Index 'customer-support-bot' not found — creating it (dimension=768, metric=cosine, serverless aws/us-east-1) ...
✅ Index created and ready.
🚀 Upserting 34 chunk(s) into Pinecone index 'customer-support-bot' ...
   ✅ Upserted 34/34 chunks
🎉 Ingestion complete! Your knowledge base is ready to query.
```

### Run the chatbot locally

```bash
streamlit run app.py
```

Open the URL shown in your terminal (usually `http://localhost:8501`).

---

## 4. Deploy to Streamlit Community Cloud

1. Push your repository (including `app.py`, `ingest.py`,
   `requirements.txt`, `.gitignore`, and `README.md` — **never commit
   `.env`**) to GitHub.
2. Go to https://share.streamlit.io/ and sign in with GitHub.
3. Click **New app**, select your repository, branch, and set
   **Main file path** to `app.py`.
4. Before (or after) deploying, open **Settings → Secrets** for the app
   and paste in:

   ```toml
   GOOGLE_API_KEY = "your_google_ai_studio_api_key"
   PINECONE_API_KEY = "your_pinecone_api_key"
   PINECONE_INDEX_NAME = "customer-support-bot"
   ```

5. Click **Save**, then **Deploy** (or reboot the app if it's already
   running). Streamlit Cloud will install `requirements.txt` and launch
   `app.py` automatically.
6. If the deploy fails on the Python version, open **Advanced settings**
   before deploying and pick Python 3.11 or 3.12.

> ⚠️ Note: `ingest.py` is meant to be run **locally**, not on Streamlit
> Cloud — it populates your Pinecone index ahead of time. The deployed
> app (`app.py`) only *reads* from that index; it never re-ingests PDFs.

---

## 5. Project structure

```
.
├── app.py                         # Streamlit chat UI (deployed app)
├── ingest.py                      # Local script: embed & upsert PDFs into Pinecone
├── requirements.txt               # Pinned Python dependencies
├── README.md                      # This file
├── LICENSE                        # MIT license
├── .gitignore                     # Keeps secrets, venvs, and PDFs out of git
├── .env.example                   # Template for local secrets (copy to .env)
├── .streamlit/
│   ├── config.toml                # Theme + server settings
│   └── secrets.toml.example       # Template for Streamlit secrets
├── .github/
│   └── workflows/
│       └── ci.yml                 # Installs deps + compile/import smoke test
└── data/
    └── .gitkeep                   # Keeps the folder in git; your PDFs go here (never committed)
```

---

## 6. Troubleshooting

- **"Missing required configuration" error in the app** — you haven't set
  all three secrets (`GOOGLE_API_KEY`, `PINECONE_API_KEY`,
  `PINECONE_INDEX_NAME`) in Streamlit Cloud's Secrets panel, or locally in
  `.env`.
- **"Pinecone index does not exist yet" error in the app** — run
  `python ingest.py` locally first; the app only reads from an index that
  already has data in it.
- **Bot says it doesn't know an answer that's clearly in your PDF** — make
  sure you've run `python ingest.py` *after* adding the PDF, and that the
  `PINECONE_INDEX_NAME` in the app's environment matches the index you
  ingested into.
- **Dimension mismatch error from Pinecone** — your index wasn't created
  with dimension `768`. Delete it and let `ingest.py` recreate it, or
  create a new index manually with the settings in Section 2.
- **`pip install` fails with a dependency conflict** — you've likely
  changed one of the pinned versions in `requirements.txt`. The two
  trickiest constraints are noted as comments right above the relevant
  lines in that file (`langchain-core` needs to satisfy all three LangChain
  integration packages at once, and Pinecone's SDK must stay below the
  version where `langchain-pinecone` stops supporting it).
- **Google or Pinecone deprecates a model/SDK again in the future** — the
  model names live in one constant each (`CHAT_MODEL`, `EMBEDDING_MODEL`)
  at the top of `app.py` and `ingest.py`. Check
  https://ai.google.dev/gemini-api/docs/models for current Gemini model
  names before changing them, and keep `EMBEDDING_DIMENSION` matching
  whatever your Pinecone index was created with.
