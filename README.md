# MediTrust

Hospital chatbot: FastAPI backend with a RAG pipeline (FAISS + LLM providers) and a static HTML/JS frontend.

```
MediTrust/
├── backend/
│   ├── app/
│   │   ├── main.py            FastAPI entry point
│   │   ├── api/               routes (admin, auth, chat, doctors, health) + dependencies
│   │   ├── core/              config, security (jwt, password)
│   │   ├── database/          MongoDB connection
│   │   ├── schemas/          pydantic schemas
│   │   ├── services/          auth, document_service, rag_ingestion
│   │   ├── ai/
│   │   │   ├── providers/     LLM providers (gemini, groq, openrouter, mock)
│   │   │   ├── embeddings/    embedding providers
│   │   │   ├── vectorstore/   FAISS store
│   │   │   ├── rag/           chain, retriever, loader, splitter, prompts
│   │   │   ├── evaluation/    LangSmith datasets, evaluators, judges
│   │   │   └── tracing/       tracing config
│   │   └── cli/               admin + evaluation CLIs
│   ├── scripts/               maintenance scripts (run from backend/: python -m scripts.audit_db, scripts.link_doctor_photos)
│   ├── tests/                 pytest suite
│   ├── doctor_photos/         doctor photos (jpg), served at /doctor_photos
│   ├── data/                  runtime data: uploads, vector store, eval reports (git-ignored)
│   ├── requirements.txt, .env.example
├── frontend/
│   ├── *.html                 pages (index, login, signup, chat, admin-*)
│   ├── css/ js/               styles and scripts
│   └── dev/                   markdown rendering test page
├── data/seed/                 sample doctor + diabetes datasets
├── docs/                      reports (audit, LangSmith verification) and docs/logs/ old test outputs
└── README.md
```

## Run locally

```bash
# backend (from backend/)
pip install -r requirements.txt        # copy .env.example to .env first
uvicorn app.main:app --reload          # API at http://127.0.0.1:8000/api/v1

# frontend (from frontend/), any static server works
python -m http.server 5500             # open http://localhost:5500
```

The frontend talks to `http://127.0.0.1:8000/api/v1` (`API_BASE` in `frontend/js/auth.js`).

## Frontend

- Teal/navy theme with design tokens in `frontend/css/style.css`; fonts are Inter, Plus Jakarta Sans and JetBrains Mono (Google Fonts).
- Responsive down to 320px wide and short landscape screens: the chat history and the admin sidebar become drawers at 1024px or narrower, the mobile nav menu scrolls on short screens, the admin documents table becomes cards on phones, and chat messages stay in a readable column on large monitors.
- Chat renders Markdown (lists, tables, code), has copy and feedback buttons, and keeps the composer visible on every size.
- There is no build step, linter or type check for the frontend. Check JS syntax with `node --check frontend/js/*.js`.

## Doctor photos

Put photos in `backend/doctor_photos/` named after the doctor (`dr_deven.jpg`, `dr_mahesh.jpg`, ...; jpg, png or webp, ideally square), then from `backend/`:

```bash
python -m scripts.link_doctor_photos           # preview
python -m scripts.link_doctor_photos --apply   # save the paths to the database
```

The seed endpoint in `backend/app/api/routes/doctors/routes.py` uses these same file names, so re-seeding keeps the photos.
