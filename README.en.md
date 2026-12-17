# Nursing Department Query RAG System

[中文文档](README.md) | **English**

A Retrieval-Augmented Generation system built for the nursing department of a
tertiary hospital. The first release focuses on one thing: **precise policy
lookup with citations**, plus a human-reviewed summary that can be exported to
Word.

> This repository contains code and documentation only. Policy documents,
> patient data, API keys and account hashes are excluded by `.gitignore`.

---

## Architecture: two tracks

The core design decision is a **physical split of data**, not a prompt-level rule.

| Track | Data | Processing | Sent to cloud |
|---|---|---|---|
| A (local) | Individual patient records | Deterministic computation (pandas / SQL) | **Never** |
| B (cloud) | Policy documents + suppressed aggregate statistics | LLM generation | Yes |

`data/patient/` and `data/documents/` are separate directories. Retrieval
embeddings are computed locally with a small Chinese BGE model, so chunks never
leave the machine; only the summarisation step calls a cloud model.

---

## Status at a glance

| Item | Value |
|---|---|
| Policy documents indexed (local instance) | 13 / 212 chunks |
| Golden evaluation set | 69 questions |
| Automated tests | **516 passing** (offline, no API key, no cost) |
| Business API endpoints | 8 |
| Cloud model | `xing4.0-29b-a4b` (TeleAI, OpenAI-compatible endpoint) |
| Local embedding | `BAAI/bge-small-zh-v1.5` (512 dim, via fastembed / ONNX Runtime) |
| Local reranker | `BAAI/bge-reranker-v2-m3-int8` |
| Test command | `.venv/Scripts/python.exe -m unittest discover -s tests` |

The real ledger and the 13 policy files are **not** in this repository; see
[Quick start](#quick-start) for the two template copies needed on a fresh clone.

---

## Quick start

Requirements: Python 3.10+, Windows paths shown below (the code itself is
platform-neutral apart from `scripts/start.bat`).

```bash
# 1. Create the virtual environment and install dependencies
python -m venv .venv
.venv/Scripts/pip.exe install -r requirements.txt
```

Two template copies are required before the first run — this is the same
pattern as `.env.example` → `.env` in most projects:

```bash
# 2a. Secrets template; fill in DEEPSEEK_API_KEY / DEID_SALT / AUTH_SECRET
cp config/.env.example config/.env

# 2b. Ledger template; register your own policy documents (keep the header)
cp metadata/document_ledger.example.csv metadata/document_ledger.csv
```

`AUTH_SECRET` is mandatory: without it `/api/login` returns
`503 "认证服务未就绪"`. Authentication is deliberately **fail-closed** — it
never generates a temporary key or silently degrades.

```bash
# 3. Self-check and full test suite
.venv/Scripts/python.exe health_check.py
.venv/Scripts/python.exe -m unittest discover -s tests

# 4. Start in stub mode (zero cloud calls, zero cost)
scripts/start.bat
# Open http://127.0.0.1:8000/  (Swagger UI at /docs)
```

`scripts/start.bat --real` switches to the real cloud model and **does incur API
cost**. The service binds to `127.0.0.1` by default; `api.host` / `api.port` are
in `config/config.yaml`.

---

## Retrieval and answer pipeline

1. **Hybrid retrieval** — FAISS `IndexFlatIP` (cosine via normalised vectors)
   plus BM25 (`rank_bm25` + `jieba` tokenizer), fused with **RRF** (k = 60).
2. **Recall then rerank** — retrieve `recall_k = 10`, rerank, then cut to
   `top_k = 5`. Reranking happens before truncation so a relevant chunk at rank
   6–10 can still be promoted.
3. **Three-band refusal** — similarity `>= 0.59` passes directly; `< 0.35`
   refuses without even running BM25; the middle band requires BM25
   `min_score >= 7.0` **and** `min_hits >= 10`. A second refusal gate after
   reranking uses `min_score = -1.0`.
4. **Claim-level citation check** — every citation must reference a known
   `chunk_id`; ungrounded claims are removed rather than rewritten.
5. **Cloud call budget** — at most **3 model calls per question** (1 initial +
   2 retries), 120 s timeout each. On exhaustion the API returns
   `retry_exhausted` and the UI asks the user to retry or rephrase.
6. **Pre-upload gate** — query text and each chunk are scanned for forbidden
   patterns (patient path, ID-card / phone / inpatient-number shapes). A match
   raises before anything is sent.

A "no answer found" result is a normal business outcome: **HTTP 200 with
`refused: true`**, not an error.

---

## API endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/ask` | POST | One-shot policy Q&A (**no login required**) |
| `/api/health` | GET | Startup self-check; reports whether a key is set, never its value |
| `/api/meta` | GET | Version and config summary (model, thresholds, output contract) |
| `/api/export` | POST | Export the reviewed answer to Word; requires `confirmed=true` |
| `/api/source` | POST | Copy a whitelisted source file to `output/source_copies/` by `doc_id` |
| `/api/login` | POST | Verify credentials and issue an HMAC-signed token |
| `/api/me` | GET | Restore identity from token; no token returns `logged_in=false` |
| `/api/data/status` | GET | Data-track permission probe (director / secretary only) |

`GET /` serves the single-file web UI (`src/web/index.html`) from the same origin
and is not counted as a business endpoint.

**Error semantics**: missing cloud key → 503; gate failure → 422; pipeline
failure → 500 with only the exception type name, never a stack trace or an
absolute path.

---

## Security and compliance

- **Fail-closed role resolution**: the role is resolved on the server at
  startup; the request body has no `role` field, so a modified frontend cannot
  escalate privileges. An invalid or empty role refuses to start the service.
- **Authentication**: PBKDF2 salted password hashes, HMAC-SHA256 signed tokens
  with an 8-hour TTL, constant-time signature comparison, tokens held in
  `sessionStorage`. Roles are signed by the server, never chosen by the client.
- **Data-track gate**: only 护理部主任 (director) and 护理部干事 (secretary)
  can reach `/api/data/status`; head nurses and clinical nurses get 403.
- **Source file copies**: the frontend sends only a `doc_id`. The server
  validates the ledger whitelist, role visibility, directory containment
  (`relative_to`), and a `.docx` / `.pdf` format whitelist, then copies the file
  into `output/source_copies/`. **Absolute source paths are never returned.**
- **Audit logs are metadata-only**: no query text, no prompt, no chunk body, no
  key material.
- **Known limitation**: `/api/source` currently uses the server-wide fixed role
  and does not consume the login token. Policy Q&A and source copies are
  intentionally open without login; only the patient-data track is gated.

---

## What is excluded from version control

| Path | Reason |
|---|---|
| `config/.env` | API key, de-identification salt, token signing secret |
| `config/accounts.json` | Account names and password hashes |
| `metadata/document_ledger.csv` | Real ledger: internal policy titles, filenames, checksums |
| `data/documents/`, `data/patient/` | Policy originals and patient records |
| `data/index/`, `data/models/` | Rebuildable index and ~0.66 GB model cache |
| `output/` | Exported Word files and audit logs |
| `*.zip`, `.venv/` | Source packages and virtual environment |

---

## Current limitations

- **Phases 2–4 are not implemented**: importing de-identified patient Excel,
  conditional querying that produces tables, and wiring that track into the
  role gate. `/api/data/status` returns `available: false` to state this
  honestly. These require real (de-identified) patient data to proceed.
- Cloud generation is slow (roughly tens of seconds per question); mitigation
  is currently limited to the call budget, timeout classification and user
  feedback — no async polling yet.
- One known boundary negative example ("护士招聘面试流程") can slip through the
  refusal gate; thresholds were calibrated on two batches of real policy text
  and should be re-calibrated when new document families are added.

---

## Documentation (Chinese)

| File | Content |
|---|---|
| [`README.md`](README.md) | Full Chinese documentation: all 22 implementation steps, calibration data, operations |
| [`护理部RAG项目规划.md`](护理部RAG项目规划.md) | Requirements interview, dual-track design, knowledge-base inventory |
| [`护理部RAG项目任务清单.xlsx`](护理部RAG项目任务清单.xlsx) | 22-step task checklist |
| [`技术问答_面试照读版.html`](技术问答_面试照读版.html) | Ten technical interview Q&As plus follow-ups |
| [`面试速查卡_Agent岗.html`](面试速查卡_Agent岗.html) | Quick-reference interview cards |
| [`面试追加8条应答_照读版.html`](面试追加8条应答_照读版.html) | Eight additional interview answers |

---

## License

[MIT](LICENSE). The license covers code and documentation in this repository
only, not the excluded data, keys or account files. This is a technical
demonstration; its output is not medical advice and must not be used for
clinical decisions.
