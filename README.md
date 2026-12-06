# Multi-Provider LLM Document Q&A

A local Streamlit app for asking questions about uploaded PDF, DOCX, and TXT
documents with Google Gemini or Groq. It uses local Sentence
Transformers embeddings and FAISS retrieval; document content and usage history
are stored locally in SQLite.

## Requirements

- Windows 10/11, Python 3.11 (recommended) or Python 3.10, and pip. Google
  client libraries warn that Python 3.10 is no longer receiving updates.
- An API key from Google Gemini and/or Groq, depending on which provider you use.
- The first start downloads the embedding model
  `sentence-transformers/all-MiniLM-L6-v2` from Hugging Face and may take a few
  minutes. It runs locally afterward.

## Setup on Windows

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
# Edit .env and add GOOGLE_API_KEY and/or GROQ_API_KEY if needed.
streamlit run app.py
```

In PowerShell, if script activation is restricted, use:
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Deploying to Streamlit Community Cloud

1. Push this project to a GitHub repository. Keep `.env`, `.streamlit/secrets.toml`,
   and everything under `data/` out of Git; the included `.gitignore` does this.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), create an app
   from the repository, select the branch, and set the app file to `app.py`.
   Choose Python 3.11 in the deployment's advanced settings.
3. Add the provider keys in the app's **Advanced settings → Secrets** using TOML:

   ```toml
   GOOGLE_API_KEY = "your-google-api-key"
   GROQ_API_KEY = "your-groq-api-key"
   ```

   Add only the key(s) for providers you plan to use. The app reads these from
   Streamlit secrets in the cloud and from environment variables / `.env` locally.

**Cloud storage and privacy:** Streamlit Community Cloud's local filesystem is
not durable. Uploaded documents, the FAISS index, and SQLite history stored under
`data/` can be lost when the app restarts or is redeployed. This app also uses a
single shared local database and upload directory, not per-user isolation. Keep
the app private and use only with trusted users and non-sensitive documents.
Durable storage and user-level access isolation require a separate storage and
authentication design.

## Using the app

1. Add PDF, DOCX, or TXT files in **Document Management** (25 MB maximum per
   file).
2. Select **Chat**, choose or start a conversation in the sidebar, select
   documents and a provider/model, then ask a question. Conversations are saved
   locally and titled from their first question.
3. Use **Activity Log** to review recent questions, answers, and model requests.
4. Review guardrail behavior and stored request metrics in the corresponding
   pages.

The application stores uploads, a native FAISS index, and its SQLite database
under `data/`. These are local files and are excluded from Git by default.
Conversation history, activity records, and usage metrics are also persisted in
the local SQLite database. Deleting a document in the UI removes its content
and rebuilds the index.

## Providers and free-tier notes

- **Google Gemini** uses `gemini-4-hydrogen` by default. Google currently lists
  free input/output tokens for this model on the free tier, subject to account,
  region, and quota limits. See Google's [model catalog](https://aistudio.google.com/docs/models)
  and [pricing](https://aistudio.google.com/docs/pricing).
- **Groq** uses `openai/gpt-oss-20b` by default and also offers
  `openai/gpt-oss-120b`. Models and free developer limits can change; check the
  current Groq [model catalog](https://console.groq.com/docs/models).
Estimated cloud costs use editable public paid rates in `.env`; they are rough
estimates and don't model free-tier usage, billing, or rate changes. Gemini/Groq
response tokens are counted from provider usage metadata when available;
otherwise token counts are estimated locally.

## Guardrails and privacy

The app rejects common prompt-injection phrasing in user questions, tells the
model to treat document text as untrusted evidence, requires evidence-linked
answers, and rejects answers without citations to the retrieved sources (except
an explicit insufficient-evidence response). These are defense-in-depth
measures, not a guarantee against prompt injection or hallucinations.

Documents, chat history, and usage records stay in the local `data/` directory.
When using Gemini or Groq, retrieved document excerpts and the question are sent
to that provider. Review the provider's data policies before uploading
sensitive documents. The application does not send documents anywhere unless
you make a request through a cloud provider.

## Development

Run focused tests:
```powershell
python -m pytest
```

Main modules:

- `docqa/providers/`: common interface, provider clients, and router
- `docqa/documents/`: extraction, chunking, and upload lifecycle
- `docqa/embeddings/`: local embeddings and safe FAISS index handling
- `docqa/rag/`: retrieval and grounded answer generation
- `docqa/guardrails/`: input and output checks
- `docqa/monitoring/`: token, latency, and cost tracking
- `docqa/database/`: SQLite persistence
- `docqa/ui/`: dashboard pages

