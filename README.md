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
│   ├── scripts/               one-off maintenance scripts (run from backend/: python -m scripts.audit_db)
│   ├── tests/                 pytest suite
│   ├── doctor_photos/         static doctor images (served at /doctor_photos)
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
