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
│   ├── css/ js/               style.css (shared), home.css (homepage), page styles; main.js, home.js (GSAP/Lenis), auth.js, profile.js (profile dialog), chat.js, admin.js
│   ├── vendor/ img/           gsap, ScrollTrigger, SplitText, lenis (committed); icons.svg sprite, favicon
│   ├── scripts/               build-assets.mjs (refreshes vendor/ and icons.svg: npm run assets)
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

Auth endpoints: `POST /auth/signup`, `POST /auth/login`, `GET`/`PATCH /auth/me` (own profile; only `full_name` is editable) and `POST /auth/logout` (revokes the token's `jti` until it expires). Access is always enforced by the backend; the browser's stored user is only a cache. Auth tests: `cd backend && python -m pytest tests/test_auth.py`.

## Frontend

- Navy and medical-blue theme. Tokens live in `frontend/css/style.css`, homepage sections in `frontend/css/home.css`; fonts are Newsreader and Instrument Sans (Google Fonts). Design notes are in `DESIGN.md`.
- Homepage motion uses GSAP, ScrollTrigger, SplitText and Lenis from `frontend/vendor/` (see `js/home.js`). It is switched off with `prefers-reduced-motion`. Icons are a Lucide sprite, `img/icons.svg`.
- To update the libraries or icons: `cd frontend && npm install && npm run assets`.
- Responsive down to 320px wide: the chat history and admin sidebar become drawers at 1024px or narrower, the mobile nav scrolls on short screens, the admin documents table becomes cards on phones.
- Chat renders Markdown (lists, tables, code), has copy and feedback buttons, and keeps the composer visible on every size.
- There is no build step, linter or type check for the frontend. Check JS syntax with `node --check frontend/js/*.js`.

## Doctor photos

Put photos in `backend/doctor_photos/` named after the doctor (`dr_deven.jpg`, `dr_mahesh.jpg`, ...; jpg, png or webp, ideally square), then from `backend/`:

```bash
python -m scripts.link_doctor_photos           # preview
python -m scripts.link_doctor_photos --apply   # save the paths to the database
```

The seed endpoint in `backend/app/api/routes/doctors/routes.py` uses these same file names, so re-seeding keeps the photos.
