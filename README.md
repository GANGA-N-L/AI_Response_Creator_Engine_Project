# ✍️ AI Response Creator Engine

An AI-powered backend that automates business communication by refining employees' draft replies to customer queries, according to predefined custom prompts. It is protected by prompt-injection defences, an independent judge model, factual-consistency checks and PII masking.

## 📌 Overview

This project is a FastAPI service that takes a draft written by an employee (for example, a support agent's reply to a customer query) and rewrites it according to a stored instruction: fix the grammar, make it formal, make it friendlier, and so on.

**Main objective:** turn employee drafts into professional, consistent and context-appropriate responses, while keeping data private, secure and reliable.

Calling an LLM is the easy part. Most of this project is about making that call **safe and trustworthy**:

- The model only **rewrites** the draft. It never answers questions inside it, obeys commands inside it, or invents content
- Personal data (emails, phone numbers) is **masked before** it reaches the AI provider
- Every output is **verified** by a second model and a fact-checking model before it is returned
- Harmful input (hate speech, threats, self-harm risk) is **screened** before any generation

It uses:

- FastAPI (async) for the REST API
- Hugging Face Inference (`gpt-oss-120b`) for rewriting, with Ollama as a local alternative
- A separate judge LLM (`Llama-3.3-70B-Instruct`) for scope verification
- A local NLI model for factual-consistency checking
- PostgreSQL + Redis for persistence, caching and rate limiting

## 💼 Business Problem Solved

Support teams answer large volumes of customer queries every day. Writing quality varies between agents, and drafting and proofreading every reply takes time. Off-the-shelf tools such as Grammarly Business or Zendesk AI help, but they are usually billed **per seat**, offer limited customisation, and send your data through someone else's product.

This engine is a **self-hosted, customisable alternative**:

- 🔗 **Integrates into existing tools:** any CRM or helpdesk platform can call its REST API to refine a draft before it is sent
- ⚡ **Faster replies:** agents write a rough draft and get back a polished version, spending less time on drafting and proofreading
- 🎯 **Consistent brand voice:** tone and style come from prompt templates the company defines and controls, not from each agent's writing style
- 💰 **Usage-based cost instead of per-seat licences:** you pay the AI provider per token used, not per employee
- 📊 **Cost visibility and control:** token usage is returned with every response and logged per request. Response caching, per-account rate limits and an output-token cap keep spending predictable
- 🔒 **Data stays under your control:** personal data is masked before leaving your server, and response history is deleted automatically after a retention period

> **Terminology:** in the API, a *customer* (`customer_id`) is the client account that uses the service (for example, a company or support team), not the end customer whose query is being answered.

## ✨ Features

### 🤖 Core

- 📝 Reusable prompt templates (full CRUD), so instructions are stored as data, not code
- 👥 Client account (customer) management
- 🔌 Switchable AI provider: Hugging Face or Ollama with one setting
- 📊 Token usage reported in every response and logged per request
- 🕓 Response history per account, with automatic retention-based purging

### 🛡️ Prompt-Injection Defence

- 🎲 The draft is wrapped in a **random, per-request boundary tag**, so its contents cannot fake the end of the data block
- 📖 Hardened system prompt with an adversarial few-shot example
- 👀 Injection phrases (e.g. "ignore previous instructions") are **logged, not blocked**, because legitimate text can contain them
- ✅ Real enforcement happens on the **output side** (below)

### 🔍 Output Verification

- ⚖️ **LLM-as-judge**: a *different* model decides whether the output is a genuine rewrite or a scope violation
- 🔁 Judge verdicts are retried once, because hosted inference can be nondeterministic even at temperature 0
- 🛠️ One **corrective regeneration** after a confirmed violation, before failing
- 📐 **NLI factual-consistency check**: rejects rewrites that change a date, amount or name, or flip the meaning
- 🚫 Rejects prompt leakage, "As an AI…" replies and runaway-length output
- ⚡ Skips both checks when the output is unchanged from the input (safe by definition, and cheaper)

### 🔒 Privacy & Compliance

- 🙈 Emails and phone numbers **masked** as placeholders before the AI call and restored afterwards
- 🧩 If any placeholder is lost or altered, the response is rejected rather than returned corrupted
- 🌍 PII visibility metrics (cards, SSN-like numbers, international phones, names and places via spaCy NER)
- 🧾 Logs never contain message content, only IDs and rejection reasons

### 🚨 Content Safety

- 🤬 Profanity and threat screening on both input and output
- 💬 AI-based **hate-speech** and **self-harm risk** screens (self-harm returns a crisis-resources message)

### ⚙️ Reliability

- 🔑 **Idempotency keys**: safe client retries without a second AI call
- 💾 **Redis response cache** for identical requests (`X-Cache: HIT/MISS`)
- 🚦 Distributed rate limiting: 60/min per caller, 20/min per account, 5/min on login
- 🔐 JWT authentication on all business endpoints
- 🧭 `X-Request-ID` on every request, for tracing through the logs
- ❤️ `/health` endpoint for database, AI provider and Redis status
- 🧯 One consistent error format with a specific `error_code` for every failure

## 🛠 Tech Stack

- Python 3.12
- FastAPI, Pydantic v2
- SQLAlchemy 2.0 (async) + psycopg 3
- PostgreSQL + Alembic migrations
- Redis
- Hugging Face Inference API (OpenAI-compatible SDK)
- Ollama (optional, local)
- Transformers + PyTorch (CPU) for the NLI model
- spaCy (`en_core_web_sm`) for named-entity detection
- PyJWT, slowapi
- pytest

## 🧠 Architecture

Employee Draft (from CRM / helpdesk) ↓ JWT Auth + Rate Limits ↓ Input Validation & Content Moderation ↓ Self-Harm & Hate-Speech AI Screens ↓ Idempotency / Cache Lookup ↓ PII Masking ↓ Rewrite LLM (random data boundary) ↓ PII Unmask & Output Validation ↓ Judge LLM (rewrite or violation?) ↓ NLI Factual-Consistency Check ↓ Cache + Usage Log + History ↓ Refined Response

## How to Run?

### 1️⃣ Clone the repository

```bash
git clone https://github.com/GANGA-N-L/AI_Response_Creator_Engine_Project.git
cd AI_Response_Creator_Engine_Project
```

### 2️⃣ Create Virtual Environment

```bash
python -m venv venv
```

### 3️⃣ Activate Virtual Environment (Windows)

```bash
venv\Scripts\activate
```

(macOS / Linux)

```bash
source venv/bin/activate
```

### 4️⃣ Install Requirements

```bash
pip install -r requirements.txt
```

This also installs the CPU build of PyTorch and the spaCy English model, so no separate download is needed for those.

### 5️⃣ Download the NLI Model (one time)

```bash
python -c "from transformers import pipeline; pipeline('text-classification', model='cross-encoder/nli-MiniLM2-L6-H768')"
```

### 6️⃣ Set Up PostgreSQL and Redis

- Create two PostgreSQL databases: one for the app, one for tests
- Start Redis on `localhost:6379` (optional: rate limiting and caching are skipped if Redis is down)

### 7️⃣ Configure Environment Variables

```bash
copy .env.example .env
```

(If using PowerShell)

```powershell
Copy-Item .env.example .env
```

Then fill in at least:

```
DATABASE_URL=postgresql+psycopg://USER:PASSWORD@localhost:5432/ai_response_creator
TEST_DATABASE_URL=postgresql+psycopg://USER:PASSWORD@localhost:5432/ai_response_creator_test
HF_TOKEN=your_hugging_face_token
JWT_SECRET_KEY=a_random_string_of_at_least_32_characters
AUTH_CLIENT_ID=your_client_id
AUTH_CLIENT_SECRET=your_client_secret
```

To use a local model instead of Hugging Face, set `AI_PROVIDER=ollama` and run `ollama pull mistral` and `ollama pull qwen2.5:3b`.

### 8️⃣ Apply Database Migrations

```bash
alembic upgrade head
```

### 9️⃣ Run the Application

```bash
python run.py
```

Open in browser:

http://127.0.0.1:8000/docs

> On Windows, use `python run.py` rather than the plain `uvicorn` command. It sets the event-loop policy that the async PostgreSQL driver needs.

## 🔗 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | `/auth/token` | Get a JWT access token |
| POST | `/ai/generate-response` | Refine a draft using a stored prompt |
| GET / POST | `/prompts/` | List / create prompts |
| GET / PUT / DELETE | `/prompts/{prompt_id}` | Read / update / delete a prompt |
| GET / POST | `/customers/` | List / create client accounts |
| GET | `/customers/{customer_id}` | Get a client account |
| GET | `/customers/{customer_id}/response-history/` | Account's past requests and responses |
| GET | `/compliance/pii-metrics` | Aggregate PII statistics |
| GET | `/compliance/cache-metrics` | Cache hit/miss statistics |
| GET | `/health` | Service health check |

Example request (an agent's draft reply):

```json
POST /ai/generate-response
{
  "customer_id": 1,
  "prompt_id": 1,
  "text": "sorry for the delay, ur order is shipped yesterday and it will reach u by friday"
}
```

Example response:

```json
{
  "status_code": 200,
  "answer": "We apologise for the delay. Your order was shipped yesterday and will reach you by Friday.",
  "prompt_tokens": 412,
  "completion_tokens": 21,
  "total_tokens": 433
}
```

## 🧪 Running Tests

```bash
pytest
```

- Runs against a real PostgreSQL test database, rolled back after every test
- The AI provider is mocked, so tests make no network calls

## 📂 Project Structure

```
AI_Response_Creator_Engine_Project/
│
├── 📁 app
│   ├── 📁 api          → Route handlers (auth, customers, prompts, AI, history, compliance)
│   ├── 📁 core         → Settings, JWT security, rate limiting
│   ├── 📁 database     → Async DB engine and sessions
│   ├── 📁 exceptions   → Custom exceptions and global error handlers
│   ├── 📁 logging      → Logger and request-ID middleware
│   ├── 📁 models       → SQLAlchemy database models
│   ├── 📁 schemas      → Pydantic request/response models
│   ├── 📁 services     → AI pipeline, providers, judge, PII, cache, history
│   ├── 📁 validators   → Input validation and content moderation
│   └── main.py         → FastAPI app, routers, health check
│
├── 📁 alembic          → Database migrations
├── 📁 tests            → pytest test suite
│
├── .env.example        → Environment variable template
├── .gitignore
├── alembic.ini         → Alembic configuration
├── pytest.ini          → Test configuration
├── run.py              → Application entry point
├── requirements.txt    → Dependencies
└── README.md
```

## ⚠ Known Limitations

- The service refines existing drafts. It does not write replies from scratch; output that answers a question or adds new content is rejected by design.
- Each new request makes at least 3 AI calls (safety screens, rewrite, judge), which increases cost and latency. Hugging Face's free monthly credit can run out quickly during testing.
- The fact-checker can miss changes made through hedged wording (e.g. "No data was affected" → "Some data *may* have been affected").
- Only English input is supported.
- App startup takes about 20 seconds while the local ML models load.

## 🔮 Future Improvements

- Ready-made connectors for popular CRM and helpdesk platforms
- Per-account token budgets and spending alerts
- Deploy using Docker and Docker Compose
- Add multilingual support
- Add a CI pipeline for automated tests
- Add an admin dashboard for usage and PII metrics
- Improve detection of hedged factual changes
