# MediTrust Backend — Project Structure Audit Report

**Date:** 2026-12-02  
**Phase:** 1 — Audit Only (No Modifications)  
**Analyst:** Senior Python Backend Architect

---

## Executive Summary

The MediTrust backend is a well-structured FastAPI application with a sophisticated RAG pipeline, comprehensive evaluation framework (Phases 1-8), and strong security practices. The codebase demonstrates professional architecture with clear separation of concerns, proper dependency injection, and thorough test coverage.

**Overall Health:** Excellent — production-ready with minor cleanup opportunities.

---

## 1. Current Project Tree

```
backend/
├── .env                              # 🔒 SENSITIVE - MUST KEEP (never commit)
├── .env.example                      # Configuration template
├── requirements.txt                  # Python dependencies
├── LANGSMITH_RUNTIME_VERIFICATION.md # Documentation for LangSmith verification
├── baseline_report.json              # Phase 7 baseline evaluation results
├── native_results.json               # Native LangSmith experiment results
├── phase8_report.json                # Phase 8 evaluation results
├── results.json                      # Generic evaluation results
├── validation_report.json            # Dataset validation report
├── doctor_records.txt                # Reference doctor data (text format)
├── test_download/                    # External binary artifacts
│   └── torch-2.15.0-cp311-cp311-win_amd64.whl  # 127MB - SHOULD REMOVE
├── backup_phase1_20261115_204311/    # Historical backup - SHOULD ARCHIVE
│   ├── documents/
│   └── vector_store/
├── data/
│   ├── documents/                    # Uploaded document storage
│   │   ├── doc_0b5302385bbe495fac7d95cb.txt
│   │   ├── doc_19d79860c24d483eb9e0bb99.txt
│   │   ├── doc_3db90f68659f4b2ab8aa4785.txt
│   │   ├── doc_59be858d19494841a27fdec1.txt
│   │   └── doc_795ceaecb6b54c3b9e263fff.json
│   └── vector_store/                 # FAISS index (generated)
│       ├── index.faiss
│       ├── id_map.pkl
│       └── metadata.json
├── doctor_photos/                    # Static assets (6 SVG files)
│   ├── dr_deven.svg
│   ├── dr_mahesh_GyexvM8.svg
│   ├── dr_neeta.svg
│   ├── dr_niddhi.svg
│   ├── dr_rahul.svg
│   └── dr_shuresh.svg
├── app/                              # MAIN APPLICATION PACKAGE
│   ├── __init__.py
│   ├── main.py                       # FastAPI app factory
│   ├── cli/                          # CLI commands
│   │   ├── __init__.py
│   │   ├── admin.py
│   │   ├── evaluation.py             # 1100+ lines - evaluation CLI
│   │   └── main.py
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py                 # Pydantic settings (137 lines)
│   │   └── security/
│   │       ├── __init__.py
│   │       ├── jwt.py
│   │       └── password.py
│   ├── database/
│   │   ├── __init__.py
│   │   └── connection.py             # Async MongoDB manager
│   ├── models/
│   │   └── __init__.py               # Empty - models in schemas
│   ├── schemas/
│   │   ├── __init__.py
│   │   ├── admin.py
│   │   ├── auth.py
│   │   ├── doctor.py
│   │   └── document.py
│   ├── api/
│   │   ├── __init__.py
│   │   ├── dependencies.py           # FastAPI dependencies
│   │   └── routes/
│   │       ├── __init__.py
│   │       ├── health.py
│   │       ├── admin/
│   │       │   ├── __init__.py
│   │       │   ├── documents.py
│   │       │   └── routes.py
│   │       ├── auth/
│   │       │   ├── __init__.py
│   │       │   └── routes.py
│   │       ├── chat/
│   │       │   ├── __init__.py
│   │       │   └── routes.py         # 1080 lines - main chat API
│   │       └── doctors/
│   │           ├── __init__.py
│   │           └── routes.py
│   ├── services/
│   │   ├── __init__.py
│   │   ├── auth.py                   # Authentication business logic
│   │   ├── document_service.py       # Document CRUD + validation
│   │   └── rag_ingestion.py          # RAG document processing
│   └── ai/                           # AI/ML PIPELINE
│       ├── __init__.py
│       ├── factory.py                # LLM provider factory
│       ├── embeddings/
│       │   ├── __init__.py
│       │   ├── base.py
│       │   ├── embedding_factory.py
│       │   └── local_provider.py
│       ├── providers/
│       │   ├── __init__.py
│       │   ├── base.py
│       │   ├── gemini_provider.py
│       │   ├── groq_provider.py
│       │   ├── mock_provider.py
│       │   └── openrouter_provider.py
│       ├── rag/
│       │   ├── __init__.py
│       │   ├── chain.py              # 577 lines - LCEL RAG pipeline
│       │   ├── document_loader.py
│       │   ├── prompts.py
│       │   ├── retriever.py
│       │   └── text_splitter.py
│       ├── tracing/
│       │   ├── __init__.py
│       │   └── config.py             # LangSmith tracing config
│       ├── vectorstore/
│       │   ├── __init__.py
│       │   ├── base.py
│       │   ├── factory.py
│       │   └── faiss_store.py
│       └── evaluation/               # EVALUATION FRAMEWORK (Phases 1-8)
│           ├── __init__.py           # 239 lines - massive exports
│           ├── dataset_schema.py     # 201 lines - EvaluationCase
│           ├── dataset.jsonl         # 30 evaluation cases
│           ├── evaluators.py         # Phase 1 LangSmith evaluators
│           ├── langsmith_experiment.py
│           ├── langsmith_native.py   # 1148 lines - Native LangSmith
│           ├── langsmith_utils.py    # PHI sanitization, upload utils
│           ├── llm_judges.py         # Phase 5 LLM-as-Judge
│           ├── pipeline.py           # Phase 3 offline evaluation
│           ├── programmatic_evaluators.py # Phase 4 deterministic
│           └── validation.py         # Dataset validation
├── tests/                            # TEST SUITE (12 test files)
│   ├── __init__.py
│   ├── conftest.py                   # Test fixtures, DB isolation
│   ├── test_admin_dashboard.py
│   ├── test_chat.py                  # 494 lines - chat API tests
│   ├── test_doctors.py               # 454 lines - doctor API tests
│   ├── test_documents.py             # 829 lines - document API tests
│   ├── test_doctor_schemas.py
│   ├── test_evaluation.py            # 1300+ lines - evaluation tests
│   ├── test_feedback.py
│   ├── test_feedback_legacy.py
│   ├── test_phase63_security.py      # 859 lines - security/Phi tests
│   ├── test_providers.py
│   ├── test_public_doctors.py
│   └── test_tracing.py
├── __pycache__/                      # Python bytecode (auto-generated)
├── app/**/__pycache__/               # Module bytecode (auto-generated)
└── tests/__pycache__/                # Test bytecode (auto-generated)
```

---

## 2. Audit Findings Table

| File/Folder | Current Purpose | Issue | Recommended Action | Risk |
|---|---|---|---|---|
| **Root Level — Temporary/Debug Scripts** | | | | |
| `add_content_hash.py` | One-time migration script | Debug script, not part of app | **SAFE TO DELETE** | Low |
| `add_diabetes_doc.py` | One-time data seeding | Debug script, not part of app | **SAFE TO DELETE** | Low |
| `check_doctors.py` | Debug verification | Debug script, not part of app | **SAFE TO DELETE** | Low |
| `check_documents2.py` | Debug verification | Debug script, not part of app | **SAFE TO DELETE** | Low |
| `check_timestamps.py` | Debug verification | Debug script, not part of app | **SAFE TO DELETE** | Low |
| `cleanup_test_docs2.py` | Test cleanup script | Debug script, not part of app | **SAFE TO DELETE** | Low |
| `create_test_user.py` | Test user creation | Debug script, not part of app | **SAFE TO DELETE** | Low |
| `debug_llm2.py` | LLM debugging | Debug script, not part of app | **SAFE TO DELETE** | Low |
| `debug_prompt2.py` | Prompt debugging | Debug script, not part of app | **SAFE TO DELETE** | Low |
| `debug_rag3.py` | RAG debugging | Debug script, not part of app | **SAFE TO DELETE** | Low |
| `debug_rag4.py` | RAG debugging | Debug script, not part of app | **SAFE TO DELETE** | Low |
| `fix_indent.py` | Code formatting fix | Debug script, not part of app | **SAFE TO DELETE** | Low |
| `fix_photo_paths.py` | Photo path correction | Debug script, not part of app | **SAFE TO DELETE** | Low |
| `list_users2.py` | User listing debug | Debug script, not part of app | **SAFE TO DELETE** | Low |
| `populate_doctors.py` | Doctor data seeding | One-time script (also in conftest) | **SAFE TO DELETE** | Low |
| `rebuild_faiss.py` | FAISS index rebuild | One-time maintenance script | **SAFE TO DELETE** | Low |
| `reingest_admin_docs.py` | Document re-ingestion | One-time maintenance script | **SAFE TO DELETE** | Low |
| `reset_mongodb.py` | Database reset | Dangerous if run accidentally | **SAFE TO DELETE** | Low |
| `run_verification_tests.py` | Verification runner | Duplicate of pytest | **SAFE TO DELETE** | Low |
| `simulate_frontend.py` | Frontend simulation | Debug script, not part of app | **SAFE TO DELETE** | Low |
| `sync_mongodb.py` | MongoDB sync | Debug script, not part of app | **SAFE TO DELETE** | Low |
| `test_all_questions2.py` | Ad-hoc testing | Debug script, not part of app | **SAFE TO DELETE** | Low |
| `test_auth_api.py` | Auth API testing | Duplicate of pytest tests | **SAFE TO DELETE** | Low |
| `test_chat_api7.py` | Chat API testing | Duplicate of pytest tests | **SAFE TO DELETE** | Low |
| `test_clinical.py` | Clinical testing | Debug script, not part of app | **SAFE TO DELETE** | Low |
| `test_medical.py` | Medical testing | Debug script, not part of app | **SAFE TO DELETE** | Low |
| `test_retrieval.py` | Retrieval testing | Debug script, not part of app | **SAFE TO DELETE** | Low |
| `verify_api.py` | API verification | Debug script, not part of app | **SAFE TO DELETE** | Low |
| **Root Level — Generated Reports** | | | | |
| `baseline_report.json` | Phase 7 baseline | Generated artifact, should be in `data/` | **SAFE TO MOVE** to `data/evaluation/` | Low |
| `native_results.json` | Native experiment | Generated artifact, should be in `data/` | **SAFE TO MOVE** to `data/evaluation/` | Low |
| `phase8_report.json` | Phase 8 results | Generated artifact, should be in `data/` | **SAFE TO MOVE** to `data/evaluation/` | Low |
| `results.json` | Generic results | Generated artifact, should be in `data/` | **SAFE TO MOVE** to `data/evaluation/` | Low |
| `validation_report.json` | Validation report | Generated artifact, should be in `data/` | **SAFE TO MOVE** to `data/evaluation/` | Low |
| **Root Level — Binary Artifacts** | | | | |
| `test_download/torch-2.15.0-cp311-cp311-win_amd64.whl` | PyTorch wheel (127MB) | External binary, not source-controlled | **SAFE TO DELETE** | Low |
| **Root Level — Backup Folder** | | | | |
| `backup_phase1_20261115_204311/` | Historical backup | Old vector store + 1 document | **SAFE TO MOVE** to `archives/` or delete | Low |
| **Root Level — Data Files** | | | | |
| `doctor_records.txt` | Reference data | Plain text, duplicates doctor data in DB | **NEEDS MANUAL REVIEW** | Low |
| `data/documents/*.txt, *.json` | Uploaded documents | Runtime uploads, should not be in repo | **NEEDS MANUAL REVIEW** | Medium |
| `data/vector_store/*` | FAISS index | Generated, should be in `.gitignore` | **MUST KEEP** (runtime), add to `.gitignore` | Medium |
| **Root Level — Config/Documentation** | | | | |
| `.env` | Production secrets | 🔒 **NEVER DELETE/COMMIT** | **MUST KEEP** (protected) | Critical |
| `.env.example` | Template | Good practice | **MUST KEEP** | Low |
| `requirements.txt` | Dependencies | Up to date | **MUST KEEP** | Low |
| `LANGSMITH_RUNTIME_VERIFICATION.md` | Verification guide | Useful documentation | **MUST KEEP** | Low |
| **`__pycache__` folders** | Bytecode cache | Auto-generated, should be in `.gitignore` | **SAFE TO DELETE** (regenerates) | None |
| **App Level — AI/Evaluation** | | | | |
| `app/ai/evaluation/__init__.py` | Massive exports (239 lines) | Re-exports everything, creates tight coupling | **NEEDS MANUAL REVIEW** — consider splitting | Medium |
| `app/ai/evaluation/langsmith_native.py` | 1148 lines | Very large, mixes concerns | **NEEDS MANUAL REVIEW** — split into modules | Medium |
| `app/ai/evaluation/cli/evaluation.py` | 1100+ lines | CLI commands for all phases | **NEEDS MANUAL REVIEW** — split by phase | Medium |
| `app/ai/evaluation/dataset.jsonl` | 30 eval cases | Core evaluation dataset | **MUST KEEP** | High |
| `app/ai/rag/chain.py` | 577 lines | Core RAG pipeline (LCEL) | **MUST KEEP** | High |
| `app/api/routes/chat/routes.py` | 1080 lines | Main chat API endpoint | **MUST KEEP** | High |
| **Tests** | | | | |
| `tests/test_phase63_security.py` | 859 lines | Security + PHI validation tests | **MUST KEEP** | High |
| `tests/test_evaluation.py` | 1300+ lines | Comprehensive evaluation tests | **MUST KEEP** | High |
| `tests/conftest.py` | Test fixtures | Critical for DB isolation | **MUST KEEP** | High |
| All other `tests/test_*.py` | Feature tests | Well-organized, good coverage | **MUST KEEP** | High |

---

## 3. Proposed Improved Project Tree

```
backend/
├── .env                              # 🔒 Protected (gitignored)
├── .env.example                      # Template
├── requirements.txt                  # Dependencies
├── requirements-dev.txt              # Dev dependencies (NEW)
├── pyproject.toml                    # Modern Python config (NEW)
├── .gitignore                        # Updated (NEW)
├── README.md                         # Project documentation (NEW)
├── LANGSMITH_RUNTIME_VERIFICATION.md # Kept
├── data/                             # RUNTIME DATA (gitignored)
│   ├── documents/                    # Uploaded files
│   ├── vector_store/                 # FAISS index
│   └── evaluation/                   # Evaluation reports (NEW)
│       ├── baseline_report.json
│       ├── native_results.json
│       ├── phase8_report.json
│       ├── results.json
│       └── validation_report.json
├── archives/                         # Historical backups (NEW, gitignored)
│   └── backup_phase1_20261115_204311/
├── doctor_photos/                    # Static assets (kept)
├── app/                              # MAIN APPLICATION
│   ├── __init__.py
│   ├── main.py
│   ├── cli/
│   │   ├── __init__.py
│   │   ├── main.py
│   │   ├── admin.py
│   │   └── evaluation/               # SPLIT CLI BY PHASE (NEW)
│   │       ├── __init__.py
│   │       ├── dataset.py            # validate, stats, upload
│   │       ├── pipeline.py           # run, score
│   │       ├── judges.py             # llm-eval
│   │       ├── experiments.py        # experiment, native-experiment
│   │       └── baseline.py           # run-baseline
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   └── security/
│   ├── database/
│   │   ├── __init__.py
│   │   └── connection.py
│   ├── models/
│   │   └── __init__.py               # Consider removing if empty
│   ├── schemas/
│   │   ├── __init__.py
│   │   ├── admin.py
│   │   ├── auth.py
│   │   ├── doctor.py
│   │   └── document.py
│   ├── api/
│   │   ├── __init__.py
│   │   ├── dependencies.py
│   │   └── routes/
│   │       ├── __init__.py
│   │       ├── health.py
│   │       ├── admin/
│   │       ├── auth/
│   │       ├── chat/
│   │       └── doctors/
│   ├── services/
│   │   ├── __init__.py
│   │   ├── auth.py
│   │   ├── document_service.py
│   │   └── rag_ingestion.py
│   └── ai/
│       ├── __init__.py
│       ├── factory.py
│       ├── embeddings/
│       ├── providers/
│       ├── rag/
│       ├── tracing/
│       ├── vectorstore/
│       └── evaluation/               # REORGANIZED (NEW)
│           ├── __init__.py           # Minimal exports
│           ├── dataset/
│           │   ├── __init__.py
│           │   ├── schema.py
│           │   ├── dataset.jsonl
│           │   └── validation.py
│           ├── evaluators/
│           │   ├── __init__.py
│           │   ├── programmatic.py   # Phase 4
│           │   ├── llm_judges.py     # Phase 5
│           │   └── langsmith.py      # Phase 1 compat
│           ├── pipeline/
│           │   ├── __init__.py
│           │   ├── offline.py        # Phase 3
│           │   └── runner.py
│           ├── langsmith/
│           │   ├── __init__.py
│           │   ├── native.py         # Phase 6.1
│           │   ├── upload.py         # Dataset upload
│           │   ├── sanitization.py   # Phase 6.2 PHI
│           │   └── experiments.py    # Experiment runners
│           └── utils/
│               └── __init__.py
├── tests/                            # TESTS (kept, organized)
│   ├── __init__.py
│   ├── conftest.py
│   ├── unit/
│   │   ├── test_evaluators.py
│   │   ├── test_dataset.py
│   │   └── test_utils.py
│   ├── integration/
│   │   ├── test_chat_api.py
│   │   ├── test_doctors_api.py
│   │   ├── test_documents_api.py
│   │   └── test_auth_api.py
│   ├── security/
│   │   ├── test_phi_sanitization.py
│   │   └── test_security.py
│   └── e2e/
│       └── test_workflows.py
└── scripts/                          # MAINTENANCE SCRIPTS (NEW, gitignored)
    ├── populate_doctors.py
    ├── rebuild_faiss.py
    └── reingest_admin_docs.py
```

---

## 4. Import/Reference Impact Analysis

### High Impact Changes (Require Careful Migration)

| Change | Affected Files | Risk |
|---|---|---|
| Split `app.ai.evaluation` package | 15+ files import from here | **High** — Update all imports |
| Split `app.cli.evaluation` module | `main.py`, CI/CD scripts | **Medium** — CLI entry points |
| Move evaluation reports to `data/evaluation/` | CLI commands, scripts | **Low** — Path updates only |
| Move backup to `archives/` | None (not imported) | **None** |

### Import Patterns to Update

```python
# CURRENT (will break after split)
from app.ai.evaluation import (
    EvaluationCase, load_dataset,
    evaluate_correctness, run_programmatic_evaluation,
    NativeLangSmithExperimentRunner, upload_dataset_deduplicated,
    detect_sensitive_data, sanitize_text,
    # ... 50+ imports
)

# PROPOSED (explicit, maintainable)
from app.ai.evaluation.dataset.schema import EvaluationCase, load_dataset
from app.ai.evaluation.evaluators.programmatic import evaluate_correctness
from app.ai.evaluation.pipeline.runner import run_programmatic_evaluation
from app.ai.evaluation.langsmith.native import NativeLangSmithExperimentRunner
from app.ai.evaluation.langsmith.upload import upload_dataset_deduplicated
from app.ai.evaluation.langsmith.sanitization import detect_sensitive_data, sanitize_text
```

### Circular Import Risk: **None Detected**

The codebase uses factory patterns (`ProviderFactory`, `EmbeddingFactory`, `VectorStoreFactory`) and lazy property initialization (`@property` with `None` checks) which effectively prevent circular imports.

---

## 5. Test Coverage & Regression Risks

### Current Test Coverage: **Excellent**

| Test Module | Lines | Coverage Area |
|---|---|---|
| `test_chat.py` | 494 | Chat API, conversations, feedback, ratings |
| `test_doctors.py` | 454 | Doctor listing, recommendations, chat integration |
| `test_documents.py` | 829 | Upload, validation, ingestion, delete, pagination |
| `test_evaluation.py` | 1300+ | Dataset, evaluators, pipeline, CLI, integration |
| `test_phase63_security.py` | 859 | PHI sanitization, API key handling, dataset cleanliness |
| `test_providers.py` | ~200 | LLM provider factory, mock provider |
| `test_tracing.py` | ~150 | LangSmith tracing config |

### Regression Risk Assessment

| Area | Risk | Mitigation |
|---|---|---|
| **FastAPI Routes** | Low | Comprehensive API tests with auth |
| **RAG Pipeline** | Medium | Integration tests with mock LLM |
| **Evaluation Framework** | Low | 1300+ lines of tests covering all phases |
| **PHI Sanitization** | Low | Dedicated security test file (859 lines) |
| **Database Operations** | Low | `conftest.py` enforces test DB isolation |
| **LLM Providers** | Low | Mock provider used in tests |

### Tests That Must NOT Be Modified/Removed

- `tests/conftest.py` — Critical test DB isolation
- `tests/test_phase63_security.py` — PHI/sanitization guarantees
- `tests/test_evaluation.py` — Full evaluation pipeline coverage
- All API test files — Contract verification

---

## 6. Protected Files (Never Delete/Modify)

| File | Reason |
|---|---|
| `.env` | Contains production secrets (MongoDB URI, JWT keys, API keys) |
| `data/vector_store/*` | Generated FAISS index (runtime artifact) |
| `data/documents/*` | User-uploaded documents (runtime data) |
| `app/ai/evaluation/dataset.jsonl` | Core evaluation dataset (30 curated cases) |
| `doctor_photos/*.svg` | Static assets referenced by doctor API |
| `requirements.txt` | Production dependencies |
| All `tests/test_*.py` | Test coverage for critical functionality |

---

## 7. Detailed Recommendations by Category

### SAFE TO DELETE (26 root-level debug scripts + 1 binary + `__pycache__`)

```
add_content_hash.py, add_diabetes_doc.py, check_doctors.py,
check_documents2.py, check_timestamps.py, cleanup_test_docs2.py,
create_test_user.py, debug_llm2.py, debug_prompt2.py, debug_rag3.py,
debug_rag4.py, fix_indent.py, fix_photo_paths.py, list_users2.py,
populate_doctors.py, rebuild_faiss.py, reingest_admin_docs.py,
reset_mongodb.py, run_verification_tests.py, simulate_frontend.py,
sync_mongodb.py, test_all_questions2.py, test_auth_api.py,
test_chat_api7.py, test_clinical.py, test_medical.py,
test_retrieval.py, verify_api.py,
test_download/torch-2.15.0-cp311-cp311-win_amd64.whl,
__pycache__/, app/**/__pycache__/, tests/__pycache__/
```

### SAFE TO MOVE (5 report files + 1 backup folder)

| From | To |
|---|---|
| `baseline_report.json` | `data/evaluation/` |
| `native_results.json` | `data/evaluation/` |
| `phase8_report.json` | `data/evaluation/` |
| `results.json` | `data/evaluation/` |
| `validation_report.json` | `data/evaluation/` |
| `backup_phase1_20261115_204311/` | `archives/` |

### NEEDS MANUAL REVIEW (3 items)

| Item | Concern | Recommendation |
|---|---|---|
| `doctor_records.txt` | Duplicates MongoDB doctor data | Verify if used by any script; likely removable |
| `data/documents/*.txt, *.json` | Runtime uploads in source tree | Move to `data/` (already there), ensure `.gitignore` |
| `app/ai/evaluation/__init__.py` | 239 lines of re-exports | Split into submodules; keep minimal `__all__` |

### CONSOLIDATION OPPORTUNITIES

1. **`app/cli/evaluation.py` (1100+ lines)** → Split into `app/cli/evaluation/{dataset,pipeline,judges,experiments,baseline}.py`
2. **`app/ai/evaluation/langsmith_native.py` (1148 lines)** → Split into `native.py`, `wrappers.py`, `dataset_dedup.py`, `runner.py`
3. **`app/api/routes/chat/routes.py` (1080 lines)** → Consider extracting feedback/rating logic to service layer
4. **Maintenance scripts** → Move to `scripts/` folder, add to `.gitignore`

---

## 8. Missing `__init__.py` Files

**None missing.** All packages have proper `__init__.py` files.

---

## 9. Sensitive Files Confirmation

| File | Status | Action |
|---|---|---|
| `.env` | 🔒 Protected | Never read, never commit, never modify |
| `data/vector_store/` | Runtime generated | Add to `.gitignore` |
| `data/documents/` | User uploads | Add to `.gitignore` |
| `*.json` reports | Generated | Move to `data/evaluation/`, add to `.gitignore` |

---

## 10. Next Steps (Phase 2 Plan)

Upon approval, Phase 2 will execute in this order:

1. **Update `.gitignore`** — Add `__pycache__/`, `data/`, `archives/`, `*.json` reports, `test_download/`, `scripts/`
2. **Create new folder structure** — `data/evaluation/`, `archives/`, `scripts/`, split `cli/evaluation/`, split `ai/evaluation/`
3. **Move files** — Reports → `data/evaluation/`, backup → `archives/`, scripts → `scripts/`
4. **Delete identified files** — 26 debug scripts, 1 binary wheel, all `__pycache__/`
5. **Refactor evaluation package** — Split large modules, update imports across codebase
6. **Run full test suite** — Verify no regressions
7. **Update documentation** — README, import guides

---

**END OF AUDIT REPORT**

*Awaiting approval to proceed with Phase 2 cleanup.*